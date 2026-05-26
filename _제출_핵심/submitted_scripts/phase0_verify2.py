"""
Phase 0 재검증 (다른 각도):
[A] scenario_id overlap (train/test 중복 체크 - 중복 시 치명적 leak)
[B] scenario-level adversarial AUC (row-level이 아닌 시나리오 단위)
[C] layout overlap / unseen layout이 갭을 주도하는지 (seen-only AUC)
[D] fillna leak 체크 (train-only median으로 fillna 시 AUC 변화)
[E] 기존 logs_adversarial.txt 숫자와 재현성 비교
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

BASE = Path(__file__).parent.parent
DATA_DIR = BASE / "open (1)"
OUT_DIR = Path(__file__).parent / "phase0_output"
IMP_PATH = OUT_DIR / "adversarial_importance.csv"


def quick_auc(X, y, groups=None, n_est=300):
    if groups is None:
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(kf.split(X))
    else:
        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(X, y, groups))
    aucs = []
    for tr_idx, va_idx in splits:
        m = lgb.LGBMClassifier(
            n_estimators=n_est, learning_rate=0.05,
            num_leaves=63, n_jobs=4, verbose=-1, random_state=42,
        )
        m.fit(X[tr_idx], y[tr_idx],
              eval_set=[(X[va_idx], y[va_idx])],
              callbacks=[lgb.early_stopping(30, verbose=False)])
        p = m.predict_proba(X[va_idx])[:, 1]
        if len(np.unique(y[va_idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[va_idx], p))
    return float(np.mean(aucs)) if aucs else float("nan")


def main():
    print("=" * 70)
    print("Phase 0 재검증 (2차)")
    print("=" * 70)

    train = pd.read_csv(DATA_DIR / "train.csv")
    test  = pd.read_csv(DATA_DIR / "test.csv")
    layout = pd.read_csv(DATA_DIR / "layout_info.csv")

    # ── [A] scenario_id overlap ──
    print("\n[A] scenario_id overlap 체크")
    tr_sc = set(train["scenario_id"].unique())
    te_sc = set(test["scenario_id"].unique())
    overlap_sc = tr_sc & te_sc
    print(f"  train 시나리오: {len(tr_sc)}")
    print(f"  test  시나리오: {len(te_sc)}")
    print(f"  overlap       : {len(overlap_sc)}")
    if overlap_sc:
        print(f"  ⚠️ scenario_id 중복 → 심각한 leak. 샘플: {list(overlap_sc)[:5]}")
    else:
        print(f"  ✅ 중복 없음 (train/test scenario_id 완전 분리)")

    # ── [B] scenario-level adversarial AUC ──
    print("\n[B] 시나리오 단위 adversarial AUC")
    # 각 시나리오의 주요 피처 평균을 한 행으로
    common = [c for c in train.columns if c in test.columns
              and c not in {"ID","scenario_id","layout_id"}
              and pd.api.types.is_numeric_dtype(train[c])]
    tr_sc_df = train.groupby("scenario_id")[common].mean().reset_index()
    te_sc_df = test.groupby("scenario_id")[common].mean().reset_index()
    tr_sc_df["__lbl"] = 0
    te_sc_df["__lbl"] = 1
    sc_all = pd.concat([tr_sc_df, te_sc_df], ignore_index=True)
    for c in common:
        sc_all[c] = sc_all[c].fillna(sc_all[c].median())
    X_sc = sc_all[common].values.astype(np.float32)
    y_sc = sc_all["__lbl"].values.astype(np.int32)
    auc_sc = quick_auc(X_sc, y_sc, n_est=300)
    print(f"  scenario-level AUC: {auc_sc:.4f}")
    if auc_sc > 0.99:
        print(f"  → 시나리오 단위에서도 완전 구분. row-level 결과 신뢰.")

    # ── [C] seen layout만으로 AUC ──
    print("\n[C] unseen layout이 갭 주도하는지 (seen layout만 AUC)")
    tr_layouts = set(train["layout_id"].unique())
    te_layouts = set(test["layout_id"].unique())
    seen = tr_layouts & te_layouts
    unseen = te_layouts - tr_layouts
    print(f"  train layout: {len(tr_layouts)}, test layout: {len(te_layouts)}")
    print(f"  seen (both) : {len(seen)}, unseen (test-only): {len(unseen)}")

    tr_seen = train[train["layout_id"].isin(seen)].copy()
    te_seen = test[test["layout_id"].isin(seen)].copy()
    tr_seen_m = tr_seen[["layout_id"] + common].merge(layout, on="layout_id", how="left").drop(columns=["layout_id"])
    te_seen_m = te_seen[["layout_id"] + common].merge(layout, on="layout_id", how="left").drop(columns=["layout_id"])
    num_cols = [c for c in tr_seen_m.columns if pd.api.types.is_numeric_dtype(tr_seen_m[c])]
    for c in num_cols:
        med = tr_seen_m[c].median()
        tr_seen_m[c] = tr_seen_m[c].fillna(med)
        te_seen_m[c] = te_seen_m[c].fillna(med)
    X_seen = np.vstack([tr_seen_m[num_cols].values, te_seen_m[num_cols].values]).astype(np.float32)
    y_seen = np.concatenate([np.zeros(len(tr_seen_m)), np.ones(len(te_seen_m))]).astype(np.int32)
    auc_seen = quick_auc(X_seen, y_seen, n_est=300)
    print(f"  seen-only AUC: {auc_seen:.4f}  (unseen layout 없이도 완전 구분 여부)")
    if auc_seen > 0.99:
        print(f"  → unseen layout이 원인 아님. 같은 layout에서도 train/test 다름.")
    else:
        print(f"  → unseen layout이 주요 원인일 가능성 ({auc_seen:.4f} < 1.0)")

    # ── [D] fillna 방식 leak 체크 ──
    print("\n[D] fillna leak 검사 (combined median vs train-only median)")
    # (1) combined median 사용 (phase0_adversarial_importance.py 실제 방식은 각 df의 자체 median)
    # phase0_adversarial_importance.py는 tr_df.median() / te_df.median() 각각 사용 → 이게 leak 원인 가능
    # 여기서는 train median만 사용해서 test에도 적용
    tr_raw = train[["layout_id"] + common].merge(layout, on="layout_id", how="left").drop(columns=["layout_id"])
    te_raw = test[["layout_id"] + common].merge(layout, on="layout_id", how="left").drop(columns=["layout_id"])
    num_cols2 = [c for c in tr_raw.columns if pd.api.types.is_numeric_dtype(tr_raw[c])]
    # 방식 1: train-only median으로 채우기
    tr_a, te_a = tr_raw.copy(), te_raw.copy()
    for c in num_cols2:
        med = tr_a[c].median()  # train only
        tr_a[c] = tr_a[c].fillna(med)
        te_a[c] = te_a[c].fillna(med)
    X_a = np.vstack([tr_a[num_cols2].values, te_a[num_cols2].values]).astype(np.float32)
    y_a = np.concatenate([np.zeros(len(tr_a)), np.ones(len(te_a))]).astype(np.int32)
    auc_a = quick_auc(X_a, y_a, n_est=300)

    # 방식 2: 각자 median (phase0 실제 방식 모방)
    tr_b, te_b = tr_raw.copy(), te_raw.copy()
    for c in num_cols2:
        tr_b[c] = tr_b[c].fillna(tr_b[c].median())
        te_b[c] = te_b[c].fillna(te_b[c].median())
    X_b = np.vstack([tr_b[num_cols2].values, te_b[num_cols2].values]).astype(np.float32)
    y_b = np.concatenate([np.zeros(len(tr_b)), np.ones(len(te_b))]).astype(np.int32)
    auc_b = quick_auc(X_b, y_b, n_est=300)

    print(f"  train-only median fillna AUC: {auc_a:.4f}")
    print(f"  각자 median fillna AUC      : {auc_b:.4f}")
    diff = abs(auc_a - auc_b)
    if diff > 0.01:
        print(f"  ⚠️ fillna 방식 차이 {diff:.4f} → phase0 결과에 fillna leak 영향 있음")
    else:
        print(f"  ✅ fillna 방식 차이 미미 ({diff:.4f}) → leak 아님")

    # ── [E] GroupKFold (scenario_id 기반) 로 AUC ──
    print("\n[E] GroupKFold (scenario 단위 분리) AUC — fold 간 leak 없는지 재확인")
    tr_ids = train[["scenario_id"]].copy(); tr_ids["__lbl"] = 0
    te_ids = test[["scenario_id"]].copy(); te_ids["__lbl"] = 1
    all_ids = pd.concat([tr_ids, te_ids], ignore_index=True)
    groups = all_ids["scenario_id"].values
    auc_gkf = quick_auc(X_a, y_a, groups=groups, n_est=300)
    print(f"  GroupKFold AUC: {auc_gkf:.4f}")
    print(f"  → 기존 KFold AUC {auc_a:.4f}와 비슷하면 fold 구성 leak 없음")

    # ── [F] Top 피처 train/test 분포 시각 요약 ──
    print("\n[F] Top 피처 요약 (1차 검증 보강)")
    imp_df = pd.read_csv(IMP_PATH)
    print("  피처                               tr_mean   te_mean  shift(σ)")
    for f in imp_df.head(10)["feature"].tolist():
        if f in tr_raw.columns and f in te_raw.columns:
            tv, ev = tr_raw[f].fillna(tr_raw[f].median()), te_raw[f].fillna(tr_raw[f].median())
            std = tv.std()
            shift = (ev.mean() - tv.mean()) / (std + 1e-9)
            print(f"  {f:35s} {tv.mean():8.3f} {ev.mean():8.3f} {shift:+7.3f}σ")

    # ── 결론 ──
    print("\n" + "=" * 70)
    print("2차 검증 결론")
    print("=" * 70)
    checks = [
        ("scenario_id 중복", len(overlap_sc) == 0),
        ("scenario-level AUC ≈ 1.0", auc_sc > 0.99),
        ("seen-only AUC ≈ 1.0 (unseen 없이도 갭)", auc_seen > 0.99),
        ("fillna leak 없음", abs(auc_a - auc_b) < 0.01),
        ("GroupKFold AUC 유지", abs(auc_gkf - auc_a) < 0.01),
    ]
    for name, ok in checks:
        print(f"  {'✅' if ok else '⚠️ '} {name}")
    all_ok = all(ok for _, ok in checks)
    print()
    if all_ok:
        print("✅ Phase 0 결과 완전 신뢰 가능. 진짜 분포 갭 맞음.")
        print("   → Top 피처 제거 불가. sample reweighting (Phase 2)이 유일한 해결책.")
    else:
        print("⚠️  일부 검증 실패. 실패 항목 확인 후 Phase 0 재실행 필요.")


if __name__ == "__main__":
    main()
