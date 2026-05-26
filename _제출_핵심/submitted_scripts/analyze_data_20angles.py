"""
데이터 분석 20개 각도
목표: stress_mae 개선 가능성 발굴
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path
import json

BASE      = Path(__file__).resolve().parent
DATA_DIR  = BASE / "open (1)"
STRESS_PATH = BASE / "internal_stress_scenario_ids.csv"
if not STRESS_PATH.exists():
    STRESS_PATH = BASE.parent / "stress_scenario_ids.csv"

train_df  = pd.read_csv(DATA_DIR / "train.csv")
test_df   = pd.read_csv(DATA_DIR / "test.csv")
layout_df = pd.read_csv(DATA_DIR / "layout_info.csv")
stress_ids = set(pd.read_csv(STRESS_PATH)["scenario_id"].unique()) if STRESS_PATH.exists() else set()

train_df = train_df.sort_values(["scenario_id","ID"]).reset_index(drop=True)
train_df["time_idx"] = train_df.groupby("scenario_id").cumcount()
train_df = train_df.merge(layout_df, on="layout_id", how="left")
test_df  = test_df.merge(layout_df, on="layout_id", how="left")

y = train_df["avg_delay_minutes_next_30m"].values
train_df["is_stress"] = train_df["scenario_id"].isin(stress_ids)
train_df["is_extreme"] = y > 100   # q99 이상

sep = "=" * 60

# ── 1. 타깃 분포 ────────────────────────────────────────────
print(sep)
print("[1] 타깃 분포")
print(f"  rows: {len(y)}")
print(f"  mean: {y.mean():.2f}  median: {np.median(y):.2f}  std: {y.std():.2f}")
print(f"  min: {y.min():.2f}  max: {y.max():.2f}")
for p in [50, 75, 90, 95, 99, 99.5, 99.9]:
    print(f"  p{p}: {np.percentile(y, p):.2f}")
print(f"  y=0 비율: {(y==0).mean()*100:.1f}%")
print(f"  y>10 비율: {(y>10).mean()*100:.1f}%")
print(f"  y>50 비율: {(y>50).mean()*100:.1f}%")
print(f"  y>100 비율: {(y>100).mean()*100:.2f}%")
print(f"  y>200 비율: {(y>200).mean()*100:.3f}%")
print(f"  y>500 비율: {(y>500).mean()*100:.3f}%")

# ── 2. Stress vs 비-Stress 시나리오 타깃 비교 ──────────────
print(sep)
print("[2] Stress vs 비-Stress 타깃 분포")
stress_mask = train_df["is_stress"].values
ys = y[stress_mask]; yn = y[~stress_mask]
print(f"  stress rows: {stress_mask.sum()}  (scenarios: {len(stress_ids)})")
print(f"  stress  mean={ys.mean():.2f}  median={np.median(ys):.2f}  max={ys.max():.2f}")
print(f"  normal  mean={yn.mean():.2f}  median={np.median(yn):.2f}  max={yn.max():.2f}")
print(f"  stress y>100: {(ys>100).mean()*100:.2f}%")
print(f"  normal y>100: {(yn>100).mean()*100:.3f}%")
print(f"  stress p99: {np.percentile(ys,99):.2f}")
print(f"  normal p99: {np.percentile(yn,99):.2f}")

# ── 3. 극단값(y>100) 행의 특성 ─────────────────────────────
print(sep)
print("[3] 극단값(y>100) 행 특성")
ext_mask = train_df["is_extreme"].values
ye = y[ext_mask]; no_ext = y[~ext_mask]
print(f"  극단 rows: {ext_mask.sum()}  ({ext_mask.mean()*100:.2f}%)")
print(f"  극단 중 stress 비율: {train_df.loc[ext_mask,'is_stress'].mean()*100:.1f}%")
num_cols = [c for c in ["order_inflow_15m","robot_active","congestion_score",
                         "pack_utilization","fault_count_15m","charge_queue_length",
                         "battery_mean","robot_charging","robot_idle"]
            if c in train_df.columns]
for col in num_cols:
    me = train_df.loc[ext_mask, col].mean()
    mn = train_df.loc[~ext_mask, col].mean()
    ratio = me/mn if mn != 0 else float('inf')
    print(f"  {col}: extreme={me:.2f}  normal={mn:.2f}  ratio={ratio:.2f}x")

# ── 4. 시간 스텝별 평균 타깃 ──────────────────────────────
print(sep)
print("[4] 시간 스텝(0~24)별 평균 y")
step_stats = train_df.groupby("time_idx")["avg_delay_minutes_next_30m"].agg(["mean","max","std"])
for idx, row in step_stats.iterrows():
    bar = "█" * int(row["mean"])
    print(f"  step {idx:2d}: mean={row['mean']:6.2f}  max={row['max']:7.1f}  std={row['std']:.2f}")

# ── 5. 극단값 행의 time_idx 분포 ──────────────────────────
print(sep)
print("[5] 극단값(y>100) 행의 time_idx 분포")
ext_df = train_df[train_df["is_extreme"]]
step_ext = ext_df["time_idx"].value_counts().sort_index()
total_per_step = train_df["time_idx"].value_counts().sort_index()
for step in sorted(step_ext.index):
    cnt = step_ext.get(step, 0)
    tot = total_per_step.get(step, 1)
    pct = cnt/tot*100
    print(f"  step {step:2d}: {cnt:4d} extreme rows ({pct:.2f}%)")

# ── 6. 시나리오 레벨 통계 ──────────────────────────────────
print(sep)
print("[6] 시나리오 레벨 통계")
sc_stats = train_df.groupby("scenario_id")["avg_delay_minutes_next_30m"].agg(["mean","max","std","sum"])
sc_stress = train_df.groupby("scenario_id")["is_stress"].first()
print(f"  전체 시나리오: {len(sc_stats)}")
print(f"  시나리오 max 분포:")
for thr in [10, 50, 100, 200, 500]:
    cnt = (sc_stats["max"] > thr).sum()
    print(f"    max>{thr}: {cnt} 시나리오 ({cnt/len(sc_stats)*100:.1f}%)")
print(f"  stress 시나리오 max>100: {(sc_stats.loc[sc_stress==True,'max']>100).sum()}")
print(f"  normal 시나리오 max>100: {(sc_stats.loc[sc_stress==False,'max']>100).sum()}")

# ── 7. 극단 시나리오의 cascade 패턴 ──────────────────────
print(sep)
print("[7] 극단 시나리오(max>100) 내 cascade 패턴")
extreme_sc = sc_stats[sc_stats["max"] > 100].index.tolist()
print(f"  극단 시나리오 수: {len(extreme_sc)}")
ext_sc_df = train_df[train_df["scenario_id"].isin(extreme_sc[:10])]
for sc_id in extreme_sc[:5]:
    sc = train_df[train_df["scenario_id"]==sc_id][["time_idx","avg_delay_minutes_next_30m",
                                                    "order_inflow_15m","congestion_score",
                                                    "fault_count_15m"]].set_index("time_idx")
    high_steps = sc[sc["avg_delay_minutes_next_30m"]>50]
    if len(high_steps):
        first_high = high_steps.index.min()
        print(f"  sc {sc_id}: first_high_step={first_high}  max_y={sc['avg_delay_minutes_next_30m'].max():.1f}")
        if first_high > 0:
            prev = sc.loc[max(0,first_high-2):first_high]
            print(f"    lead-up order_inflow: {prev['order_inflow_15m'].values}")
            print(f"    lead-up congestion:   {prev['congestion_score'].values}")

# ── 8. Train vs Test 핵심 피처 분포 비교 ──────────────────
print(sep)
print("[8] Train vs Test 핵심 피처 분포 비교")
compare_cols = ["order_inflow_15m","robot_active","congestion_score","pack_utilization",
                "fault_count_15m","charge_queue_length","battery_mean","robot_total"]
for col in compare_cols:
    if col not in train_df.columns or col not in test_df.columns: continue
    tr_m = train_df[col].mean(); te_m = test_df[col].mean()
    tr_p95 = np.nanpercentile(train_df[col].dropna(), 95)
    te_p95 = np.nanpercentile(test_df[col].dropna(), 95)
    ratio = te_m/tr_m if tr_m != 0 else float('inf')
    print(f"  {col}: train_mean={tr_m:.2f} test_mean={te_m:.2f} ratio={ratio:.3f}x  train_p95={tr_p95:.2f} test_p95={te_p95:.2f}")

# ── 9. 레이아웃별 타깃 분포 ────────────────────────────────
print(sep)
print("[9] 레이아웃별 타깃 통계")
lay_stats = train_df.groupby("layout_id")["avg_delay_minutes_next_30m"].agg(["mean","max","count"])
lay_stats = lay_stats.sort_values("mean", ascending=False)
print(f"  레이아웃 수(train): {train_df['layout_id'].nunique()}")
print(f"  레이아웃 수(test): {test_df['layout_id'].nunique()}")
train_layouts = set(train_df["layout_id"].unique())
test_layouts  = set(test_df["layout_id"].unique())
print(f"  test에만 있는 레이아웃(unseen): {len(test_layouts - train_layouts)}")
print(f"  공통 레이아웃: {len(train_layouts & test_layouts)}")
print("  상위 10 레이아웃(평균 y 높은 순):")
for lid, row in lay_stats.head(10).iterrows():
    print(f"    layout {lid}: mean={row['mean']:.2f}  max={row['max']:.1f}  n={row['count']:.0f}")

# ── 10. 레이아웃 물리 피처별 타깃 상관관계 ────────────────
print(sep)
print("[10] 레이아웃 물리 피처 vs 평균 타깃 상관관계")
layout_num = [c for c in layout_df.select_dtypes(include="number").columns if c != "layout_id"]
if layout_num:
    train_with_lay = train_df.copy()
    sc_mean_y = train_df.groupby("scenario_id")["avg_delay_minutes_next_30m"].mean()
    train_with_lay["sc_mean_y"] = train_with_lay["scenario_id"].map(sc_mean_y)
    for col in layout_num:
        if col in train_with_lay.columns:
            corr = train_with_lay[col].corr(train_with_lay["sc_mean_y"])
            print(f"  {col}: corr={corr:.4f}")

# ── 11. 극단 지연 직전 피처 패턴 분석 ────────────────────
print(sep)
print("[11] 극단 지연(y>50) 직전 스텝 피처 vs 일반 스텝")
high_mask = y > 50
low_mask  = y <= 10
print(f"  high rows (y>50): {high_mask.sum()}")
print(f"  low rows (y<=10): {low_mask.sum()}")
key_cols = ["order_inflow_15m","congestion_score","fault_count_15m",
            "charge_queue_length","battery_mean","robot_active","pack_utilization"]
for col in key_cols:
    if col not in train_df.columns: continue
    h = train_df.loc[high_mask, col].mean()
    l = train_df.loc[low_mask,  col].mean()
    ratio = h/l if l != 0 else float('inf')
    print(f"  {col}: high={h:.3f}  low={l:.3f}  ratio={ratio:.2f}x")

# ── 12. 시나리오 내 order_inflow 누적 패턴 ─────────────────
print(sep)
print("[12] 극단 시나리오 order_inflow 누적 vs 정상")
if "order_inflow_15m" in train_df.columns:
    normal_sc = sc_stats[sc_stats["max"] <= 10].index[:100]
    extreme_sc_100 = sc_stats[sc_stats["max"] > 100].index[:100]
    normal_cum = train_df[train_df["scenario_id"].isin(normal_sc)].groupby("time_idx")["order_inflow_15m"].mean()
    extreme_cum = train_df[train_df["scenario_id"].isin(extreme_sc_100)].groupby("time_idx")["order_inflow_15m"].mean()
    for step in range(0, 25, 4):
        n = normal_cum.get(step, 0); e = extreme_cum.get(step, 0)
        ratio = e/n if n != 0 else float('inf')
        print(f"  step {step:2d}: normal={n:.1f}  extreme={e:.1f}  ratio={ratio:.2f}x")

# ── 13. queue_est 피처 유효성 검증 ───────────────────────
print(sep)
print("[13] 대기열 누적(queue_est) vs y 상관")
if "order_inflow_15m" in train_df.columns and "robot_active" in train_df.columns:
    eff = train_df["robot_active"] * (1 - train_df["congestion_score"].clip(0,100)/100)
    cum_in  = train_df.groupby("scenario_id")["order_inflow_15m"].cumsum()
    cum_cap = eff.groupby(train_df["scenario_id"]).cumsum()
    queue_est = (cum_in - cum_cap).clip(lower=0)
    corr = queue_est.corr(pd.Series(y))
    print(f"  queue_est vs y corr: {corr:.4f}")
    print(f"  queue_est p95: {np.percentile(queue_est,95):.1f}  max: {queue_est.max():.1f}")
    high_q = queue_est[y > 100].mean()
    low_q  = queue_est[y <= 10].mean()
    print(f"  queue_est@y>100: {high_q:.1f}  queue_est@y<=10: {low_q:.1f}")

# ── 14. 결측치 패턴 ───────────────────────────────────────
print(sep)
print("[14] 결측치 패턴")
null_cols = [(c, train_df[c].isna().sum()) for c in train_df.columns if train_df[c].isna().any()]
null_cols.sort(key=lambda x: -x[1])
print(f"  결측 컬럼 수: {len(null_cols)}")
for col, cnt in null_cols[:10]:
    stress_null = train_df.loc[train_df["is_stress"], col].isna().mean()
    print(f"  {col}: {cnt} nulls ({cnt/len(train_df)*100:.1f}%)  stress null={stress_null*100:.1f}%")

# ── 15. y>100 행의 시나리오 내 위치 (첫 발생 스텝) ─────────
print(sep)
print("[15] 극단 지연 첫 발생 스텝 분포")
ext_df2 = train_df[train_df["avg_delay_minutes_next_30m"] > 100]
first_ext = ext_df2.groupby("scenario_id")["time_idx"].min()
print(f"  극단 지연 포함 시나리오: {len(first_ext)}")
for step in range(0, 25):
    cnt = (first_ext == step).sum()
    if cnt > 0:
        print(f"  step {step:2d}: {cnt} 시나리오에서 첫 극단 발생")

# ── 16. robot_total, charger_count 분포 비교 ──────────────
print(sep)
print("[16] 인프라 피처 train vs test 비교")
infra_cols = ["robot_total","charger_count","pack_station_count","floor_area_sqm"]
for col in infra_cols:
    if col not in train_df.columns or col not in test_df.columns: continue
    tr = train_df[col].dropna()
    te = test_df[col].dropna()
    print(f"  {col}: train mean={tr.mean():.1f} std={tr.std():.1f} | test mean={te.mean():.1f} std={te.std():.1f}")

# ── 17. 극단 시나리오 layout_type 분포 ───────────────────
print(sep)
print("[17] 극단 시나리오 layout_type 분포")
if "layout_type" in train_df.columns:
    ext_sc_ids = sc_stats[sc_stats["max"] > 100].index
    ext_types = train_df[train_df["scenario_id"].isin(ext_sc_ids)]["layout_type"].value_counts()
    all_types = train_df["layout_type"].value_counts()
    for lt, cnt in ext_types.items():
        all_cnt = all_types.get(lt, 0)
        pct = cnt / all_cnt * 100 if all_cnt > 0 else 0
        print(f"  {lt}: {cnt}/{all_cnt} ({pct:.1f}%)")

# ── 18. 연속 고부하 스텝 수 vs y ─────────────────────────
print(sep)
print("[18] 연속 고부하(order_inflow > p90) 스텝 수 vs y 상관")
if "order_inflow_15m" in train_df.columns:
    p90_oi = np.percentile(train_df["order_inflow_15m"].dropna(), 90)
    train_df["high_load"] = (train_df["order_inflow_15m"] > p90_oi).astype(int)
    run_len = train_df.groupby("scenario_id")["high_load"].transform(
        lambda x: x.groupby((x != x.shift()).cumsum()).transform("sum") * x
    )
    corr = run_len.corr(pd.Series(y))
    print(f"  p90 order_inflow = {p90_oi:.1f}")
    print(f"  연속 고부하 스텝 수 vs y corr: {corr:.4f}")
    print(f"  y>100 행의 연속 고부하 평균: {run_len[y>100].mean():.2f}")
    print(f"  y<=10 행의 연속 고부하 평균: {run_len[y<=10].mean():.2f}")

# ── 19. 현재 OOF 예측 오차 패턴 분석 ─────────────────────
print(sep)
print("[19] 현재 OOF 예측 오차 패턴 (v5_raw)")
oof_path = BASE / "submission_output_v5_raw_tree" / "oof_blend_for_validation.csv"
if oof_path.exists():
    oof_df = pd.read_csv(oof_path)
    err = np.abs(oof_df["pred_raw"] - oof_df["y_true_raw"])
    print(f"  overall MAE: {err.mean():.4f}")
    y_true = oof_df["y_true_raw"].values
    y_pred = oof_df["pred_raw"].values
    # 타깃 구간별 오차
    for lo, hi in [(0,10),(10,30),(30,50),(50,100),(100,200),(200,500),(500,1000)]:
        mask = (y_true >= lo) & (y_true < hi)
        if mask.sum() == 0: continue
        e = np.abs(y_true[mask] - y_pred[mask])
        bias = (y_pred[mask] - y_true[mask]).mean()
        print(f"  y=[{lo:4d},{hi:4d}): n={mask.sum():5d}  MAE={e.mean():7.2f}  bias={bias:+.2f}  pred_mean={y_pred[mask].mean():.2f}")
else:
    print("  oof_blend_for_validation.csv 없음")

# ── 20. 핵심 인사이트 요약 ────────────────────────────────
print(sep)
print("[20] 핵심 인사이트 요약")
print("  Q: 극단 지연(y>100)은 train 전체의 몇 %?")
print(f"     → {(y>100).mean()*100:.2f}% ({(y>100).sum()} rows)")
print("  Q: 극단 지연이 stress 시나리오에만 있나?")
ext_in_stress = train_df.loc[y>100, "is_stress"].mean()
print(f"     → stress 시나리오 비율: {ext_in_stress*100:.1f}%")
print("  Q: stress 시나리오 안에서도 극단 지연은 몇 %?")
ys_arr = y[stress_mask]
print(f"     → stress 내 y>100 비율: {(ys_arr>100).mean()*100:.2f}%")
print("  Q: 극단 지연이 특정 time_idx에 집중되나?")
ext_step = train_df.loc[y>100, "time_idx"].value_counts().head(3)
print(f"     → 최다 발생 step: {dict(ext_step)}")
if "layout_type" in train_df.columns:
    ext_type = train_df.loc[y>100, "layout_type"].value_counts()
    print(f"  Q: 극단 지연이 특정 layout_type에 집중?")
    print(f"     → {dict(ext_type)}")
print(sep)
