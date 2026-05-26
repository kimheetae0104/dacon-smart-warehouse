"""
Final Ensemble Analysis + Submission Generation
================================================
V9/V10/V11/V12 완료 후 최적 앙상블 탐색 및 제출 파일 생성
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, json
from pathlib import Path
from itertools import combinations

DATA_DIR = Path("./open (1)")

def main():
    # 훈련 데이터 로드
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df  = pd.read_csv(DATA_DIR / "test.csv")
    sample   = pd.read_csv(DATA_DIR / "sample_submission.csv")

    df = train_df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    y = df["avg_delay_minutes_next_30m"].values

    te_df = test_df.copy()
    te_df["__n__"] = te_df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    te_df = te_df.sort_values(["scenario_id","__n__"]).reset_index(drop=True)
    id_to_te_idx = {row["ID"]: idx for idx, row in te_df.iterrows()}

    # 모든 가용 모델 OOF 로드
    model_registry = {
        # 기존 (LB 검증된 모델)
        "V7_tree":  ("./submission_output_v7_tree/oof_v7.npy",
                     "./submission_output_v7_tree/test_v7.npy"),
        "LSTM":     ("./submission_output_lstm_zscore/oof_predictions.npy",
                     "./submission_output_lstm_zscore/test_predictions.npy"),
        "TV1":      ("./submission_output_transformer_v1/oof_predictions.npy",
                     "./submission_output_transformer_v1/test_predictions.npy"),
        "TV3":      ("./submission_output_transformer_v3_log/oof_predictions.npy",
                     "./submission_output_transformer_v3_log/test_predictions.npy"),
        # 신규 모델 (Pack Saturation 개선)
        "V8_tree":  ("./submission_output_v8_tree/oof_v8.npy",
                     "./submission_output_v8_tree/test_v8.npy"),
        "V9_tree":  ("./submission_output_v9_tree/oof_v9.npy",
                     "./submission_output_v9_tree/test_v9.npy"),
        "V10_tree": ("./submission_output_v10_tree/oof_v10.npy",
                     "./submission_output_v10_tree/test_v10.npy"),
        "V11_tree": ("./submission_output_v11_tree/oof_v11.npy",
                     "./submission_output_v11_tree/test_v11.npy"),
        "V12_mse":  ("./submission_output_v12_mse/oof_v12.npy",
                     "./submission_output_v12_mse/test_v12.npy"),
        # Transformer with sqrt transform
        "TV4_sqrt": ("./submission_output_transformer_v4_sqrt/oof_predictions.npy",
                     "./submission_output_transformer_v4_sqrt/test_predictions.npy"),
    }

    models = {}
    for name, (oof_p, test_p) in model_registry.items():
        if Path(oof_p).exists() and Path(test_p).exists():
            oof = np.load(oof_p)
            test = np.load(test_p)
            # 길이 검증
            if len(oof) == len(y) and len(test) == len(id_to_te_idx):
                cv = np.abs(oof - y).mean()
                models[name] = {"oof": oof, "test": test, "cv": cv}
                print(f"✓ {name:12s}: CV={cv:.4f}, max_oof={oof.max():.1f}")
            else:
                print(f"✗ {name:12s}: 크기 불일치 (oof={len(oof)}, test={len(test)})")
        else:
            print(f"- {name:12s}: 파일 없음")

    if len(models) < 2:
        print("모델 부족!"); return

    names = list(models.keys())
    print(f"\n사용 가능 모델: {names}")
    print(f"총 {len(names)}개")

    # === 개별 성능 요약 ===
    print("\n=== 개별 모델 CV ===")
    for name in sorted(names, key=lambda n: models[n]['cv']):
        cv = models[name]['cv']
        max_pred = models[name]['oof'].max()
        print(f"  {name:12s}: CV={cv:.4f}, max_pred={max_pred:.1f}")

    # === 편향 분석 (바이어스) ===
    print("\n=== 극단값 예측 분석 ===")
    bins = [0, 5, 15, 30, 60, 100, 200, 800]
    for name in names:
        oof = models[name]['oof']
        print(f"\n{name}:")
        for i in range(len(bins)-1):
            mask = (y >= bins[i]) & (y < bins[i+1])
            if mask.sum() == 0: continue
            pred_b = oof[mask]; true_b = y[mask]
            print(f"  [{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():5d}, "
                  f"bias={(pred_b-true_b).mean():+6.1f}, MAE={np.abs(pred_b-true_b).mean():6.2f}, "
                  f"max={pred_b.max():6.1f}")

    # === 쌍 상관관계 ===
    print("\n=== 모델 쌍 상관관계 ===")
    for i, n1 in enumerate(names):
        for j, n2 in enumerate(names):
            if i >= j: continue
            corr = np.corrcoef(models[n1]["oof"], models[n2]["oof"])[0,1]
            print(f"  {n1:12s} ↔ {n2:12s}: r={corr:.4f}")

    # === 브루트포스 앙상블 탐색 ===
    print("\n=== 최적 앙상블 탐색 ===")

    def search_blend(model_names, y, step=0.05):
        """N개 모델 그리드 탐색"""
        n = len(model_names)
        best_cv, best_w = 1e9, None

        if n == 2:
            for w1 in np.arange(0.1, 1.0, step):
                w2 = 1.0 - w1
                b = w1*models[model_names[0]]["oof"] + w2*models[model_names[1]]["oof"]
                cv = np.abs(b - y).mean()
                if cv < best_cv: best_cv, best_w = cv, dict(zip(model_names, [w1, w2]))
        elif n == 3:
            for w1 in np.arange(0.1, 0.8, step):
                for w2 in np.arange(0.1, 0.8-w1+step, step):
                    w3 = round(1.0 - w1 - w2, 3)
                    if w3 < 0.05: continue
                    b = w1*models[model_names[0]]["oof"] + w2*models[model_names[1]]["oof"] + w3*models[model_names[2]]["oof"]
                    cv = np.abs(b - y).mean()
                    if cv < best_cv: best_cv, best_w = cv, dict(zip(model_names, [w1, w2, w3]))
        elif n == 4:
            for w1 in np.arange(0.15, 0.65, step):
                for w2 in np.arange(0.10, 0.50, step):
                    for w3 in np.arange(0.05, 0.40, step):
                        w4 = round(1.0 - w1 - w2 - w3, 3)
                        if w4 < 0.05 or w4 > 0.50: continue
                        b = (w1*models[model_names[0]]["oof"] + w2*models[model_names[1]]["oof"] +
                             w3*models[model_names[2]]["oof"] + w4*models[model_names[3]]["oof"])
                        cv = np.abs(b - y).mean()
                        if cv < best_cv: best_cv, best_w = cv, dict(zip(model_names, [w1, w2, w3, w4]))
        elif n >= 5:
            # 5-7 모델: 랜덤 탐색 (충분히 조밀하게)
            rng = np.random.default_rng(42)
            for _ in range(50000):
                w = rng.dirichlet(np.ones(n))
                w = np.round(w, 2)
                if np.any(w < 0.03): continue
                b = sum(w[i]*models[model_names[i]]["oof"] for i in range(n))
                cv = np.abs(b - y).mean()
                if cv < best_cv: best_cv, best_w = cv, dict(zip(model_names, w))
        return best_cv, best_w

    # 1. 최고 성능 모델 3개 탐색
    top3 = sorted(names, key=lambda n: models[n]['cv'])[:3]
    cv3, w3 = search_blend(top3, y)
    print(f"Top-3 blend: {w3} → CV={cv3:.4f}")

    # 2. 전체 모델 탐색
    if len(names) <= 6:
        # 가능한 모든 4-6 모델 조합 탐색
        best_global_cv = 1e9
        best_global_combo = None
        best_global_w = None
        for size in range(min(4, len(names)), len(names)+1):
            for combo in combinations(names, size):
                cv, w = search_blend(list(combo), y)
                if cv < best_global_cv:
                    best_global_cv = cv
                    best_global_combo = combo
                    best_global_w = w
        print(f"\n최적 조합 ({len(best_global_combo)}모델): {best_global_combo}")
        print(f"최적 가중치: {best_global_w}")
        print(f"최적 CV: {best_global_cv:.4f}")
    else:
        # 모델이 많으면 전체 탐색
        cv_all, w_all = search_blend(names, y)
        best_global_cv = cv_all
        best_global_w = w_all
        best_global_combo = tuple(names)
        print(f"\n전체 {len(names)}모델 blend: CV={cv_all:.4f}")
        print(f"가중치: {w_all}")

    # === 최적 블렌드로 제출 파일 생성 ===
    print("\n=== 최적 블렌드 제출 파일 생성 ===")
    best_blend_oof = sum(best_global_w[n]*models[n]["oof"] for n in best_global_w)
    best_blend_test = sum(best_global_w[n]*models[n]["test"] for n in best_global_w)

    # 극단값 분석
    print(f"최종 CV: {np.abs(best_blend_oof - y).mean():.4f}")
    print(f"Test: mean={best_blend_test.mean():.2f}, max={best_blend_test.max():.2f}")
    for i in range(len(bins)-1):
        mask = (y >= bins[i]) & (y < bins[i+1])
        if mask.sum() == 0: continue
        pred_b = best_blend_oof[mask]; true_b = y[mask]
        print(f"  [{bins[i]:4d}-{bins[i+1]:4d}]: N={mask.sum():5d}, "
              f"bias={(pred_b-true_b).mean():+.1f}, MAE={np.abs(pred_b-true_b).mean():.2f}")

    pred_ordered = np.array([best_blend_test[id_to_te_idx[rid]] for rid in sample["ID"]])
    sub = sample.copy()
    sub["avg_delay_minutes_next_30m"] = pred_ordered.clip(0)
    outname = f"submission_best_ensemble_cv{best_global_cv:.4f}.csv"
    sub.to_csv(outname, index=False)
    print(f"\n제출 파일 저장: {outname}")

    # 요약 저장
    json.dump({
        "best_cv": float(best_global_cv),
        "model_combo": list(best_global_combo),
        "weights": {k: float(v) for k, v in best_global_w.items()},
        "test_mean": float(best_blend_test.mean()),
        "test_max": float(best_blend_test.max()),
        "individual_cvs": {n: float(models[n]['cv']) for n in names},
    }, open("ensemble_final_summary.json", "w"), indent=2)
    print("요약 저장: ensemble_final_summary.json")


if __name__ == "__main__":
    main()
