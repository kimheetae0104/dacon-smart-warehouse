"""
Phase 0 결과 검증:
1. 원시 피처 + 간단한 엔지니어링만으로 AUC 측정 (leakage 있는지)
2. Top 피처 단독 AUC (개별 피처가 AUC 1.0이면 data leak)
3. Top 10 피처 제거 후 AUC (진짜 분포 차이면 여전히 1.0)
4. train/test 결측치 비율 비교
5. Top 피처의 train/test overlap (값 영역 겹침)
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

BASE = Path(__file__).parent.parent
DATA_DIR = BASE / "open (1)"
OUT_DIR = Path(__file__).parent / "phase0_output"
IMP_PATH = OUT_DIR / "adversarial_importance.csv"


def run_adversarial(X, y, feat_names=None, n_est=300):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    aucs = []
    for tr_idx, va_idx in kf.split(X):
        m = lgb.LGBMClassifier(
            n_estimators=n_est, learning_rate=0.05,
            num_leaves=63, n_jobs=4, verbose=-1, random_state=42,
        )
        m.fit(X[tr_idx], y[tr_idx],
              eval_set=[(X[va_idx], y[va_idx])],
              callbacks=[lgb.early_stopping(30, verbose=False)])
        p = m.predict_proba(X[va_idx])[:, 1]
        aucs.append(roc_auc_score(y[va_idx], p))
    return float(np.mean(aucs))


def main():
    print("=" * 70)
    print("Phase 0 Verification")
    print("=" * 70)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test  = pd.read_csv(DATA_DIR / "test.csv")
    layout = pd.read_csv(DATA_DIR / "layout_info.csv")

    # 공통 컬럼만
    common = [c for c in train.columns if c in test.columns]
    raw_feats = [c for c in common if c not in
                 {"ID","scenario_id","layout_id"}
                 and pd.api.types.is_numeric_dtype(train[c])]

    print(f"\n[1] 원시 피처 {len(raw_feats)}개 (피처 엔지니어링 없이)")
    tr_raw = train[raw_feats].copy()
    te_raw = test[raw_feats].copy()

    # layout 피처 merge
    tr_raw = train[["layout_id"] + raw_feats].merge(layout, on="layout_id", how="left").drop(columns=["layout_id"])
    te_raw = test[["layout_id"] + raw_feats].merge(layout, on="layout_id", how="left").drop(columns=["layout_id"])

    num_cols = [c for c in tr_raw.columns if pd.api.types.is_numeric_dtype(tr_raw[c])]
    for c in num_cols:
        med = tr_raw[c].median()
        tr_raw[c] = tr_raw[c].fillna(med)
        te_raw[c] = te_raw[c].fillna(med) if c in te_raw.columns else med

    X_raw = np.vstack([tr_raw[num_cols].values, te_raw[num_cols].values]).astype(np.float32)
    y_raw = np.concatenate([np.zeros(len(tr_raw)), np.ones(len(te_raw))]).astype(np.int32)

    auc_raw = run_adversarial(X_raw, y_raw, n_est=300)
    print(f"  원시 피처만 AUC: {auc_raw:.4f}")
    if auc_raw > 0.99:
        print("  → 원시 피처만으로도 완전 구분 = 진짜 분포 차이 (엔지니어링 탓 아님)")
    else:
        print("  → 엔지니어링 과정에서 leakage 발생했을 수 있음")

    # ── 피처 엔지니어링 결과 로드 ──
    imp_df = pd.read_csv(IMP_PATH)
    top10 = imp_df.head(10)["feature"].tolist()
    print(f"\n[2] Top 10 피처 단독 AUC (개별 AUC 1.0이면 leak 의심)")
    # 간편하게, 원시 피처 기반으로는 어려우니, train_v4_log_tree 엔지니어링 결과 활용
    # → phase0_adversarial_importance.py의 피처 combined를 다시 만드는 건 비용↑
    #    대신 raw + layout 안에 있는 Top 피처만 개별 AUC 계산
    for f in top10:
        if f not in num_cols:
            print(f"  {f:40s}: (엔지니어링 피처, 단독 AUC 생략)")
            continue
        Xi = np.concatenate([tr_raw[f].values, te_raw[f].values]).reshape(-1, 1).astype(np.float32)
        auc_i = run_adversarial(Xi, y_raw, n_est=100)
        tag = " ⚠️ LEAK 의심" if auc_i > 0.95 else ""
        print(f"  {f:40s}: AUC {auc_i:.4f}{tag}")

    # ── Top 10 제거 후 AUC ──
    print(f"\n[3] Top 10 피처 제거 후 AUC (진짜 분포 차이면 여전히 높을 것)")
    kept = [c for c in num_cols if c not in top10]
    X_drop = np.vstack([tr_raw[kept].values, te_raw[kept].values]).astype(np.float32)
    auc_drop = run_adversarial(X_drop, y_raw, n_est=300)
    print(f"  Top 10 제거 후 AUC: {auc_drop:.4f}")
    if auc_drop > 0.99:
        print("  → Top 10 말고도 많은 피처가 갭 정보 보유. 몇 개 제거로 해결 불가.")

    # ── 결측치 비율 비교 ──
    print(f"\n[4] 결측치 비율 train vs test")
    null_tr = train[common].isnull().mean()
    null_te = test[common].isnull().mean()
    cmp = pd.DataFrame({"null_train": null_tr, "null_test": null_te})
    cmp["diff_abs"] = (cmp["null_train"] - cmp["null_test"]).abs()
    big = cmp.sort_values("diff_abs", ascending=False).head(10)
    print(big.round(4).to_string())
    max_diff = cmp["diff_abs"].max()
    if max_diff > 0.02:
        print(f"  ⚠️  결측치 비율 최대 차이 {max_diff:.4f} → leak 가능")
    else:
        print(f"  결측치 비율 차이 최대 {max_diff:.4f} → 결측 패턴 유사")

    # ── Top 피처 값 영역 overlap ──
    print(f"\n[5] Top 5 피처 값 영역 (train vs test min/max)")
    for f in imp_df.head(5)["feature"].tolist():
        if f in tr_raw.columns and f in te_raw.columns:
            tv, ev = tr_raw[f], te_raw[f]
            tr_range = (tv.min(), tv.max())
            te_range = (ev.min(), ev.max())
            overlap_low = max(tr_range[0], te_range[0])
            overlap_high = min(tr_range[1], te_range[1])
            if overlap_high < overlap_low:
                print(f"  {f:40s}: NO OVERLAP ⚠️  tr={tr_range} te={te_range}")
            else:
                print(f"  {f:40s}: tr=[{tr_range[0]:.2f},{tr_range[1]:.2f}]  te=[{te_range[0]:.2f},{te_range[1]:.2f}]")

    # ── 결론 ──
    print("\n" + "=" * 70)
    print("결론")
    print("=" * 70)
    if auc_raw > 0.99:
        print("✅ 원시 피처만으로도 AUC ≈ 1.0 → Phase 0 결과는 신뢰 가능 (진짜 분포 차이)")
    else:
        print(f"⚠️  원시 피처 AUC = {auc_raw:.4f}, 엔지니어링 후 1.0 → 엔지니어링 leak 의심")
    print(f"Top 10 제거 후 AUC: {auc_drop:.4f} → 갭 정보가 {'분산되어 있음' if auc_drop>0.99 else '집중되어 있음'}")


if __name__ == "__main__":
    main()
