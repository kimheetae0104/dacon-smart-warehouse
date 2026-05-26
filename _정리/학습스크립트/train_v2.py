"""
DACON Smart Warehouse - Ensemble v2
핵심 수정:
1. Early stopping 적용 (과적합 방지)
2. CV best_iteration 기록 → 최종 모델에 재사용
3. 샘플 가중치 완화 (Q99 +50% → +30%)
4. 규제 강화 (num_leaves 감소, min_child 증가)
"""

import warnings
warnings.filterwarnings('ignore')

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

DATA_DIR = Path("./open (1)")
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
LAYOUT_CSV = DATA_DIR / "layout_info.csv"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"

OUTPUT_DIR = Path("./submission_output_v2")
OUTPUT_DIR.mkdir(exist_ok=True)

SEED = 42
np.random.seed(SEED)

# ============================================================================
# 1. DATA LOADING
# ============================================================================

print("=" * 80)
print("Loading data...")
print("=" * 80)

train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)
layout_df = pd.read_csv(LAYOUT_CSV)
sample_sub = pd.read_csv(SAMPLE_SUB)

print(f"Train: {train_df.shape}, Test: {test_df.shape}")

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

print("\nFeature Engineering...")

def create_features(df, layout_df):
    df = df.copy()
    df = df.merge(layout_df, on='layout_id', how='left')

    # Time-based features
    df['time_idx'] = df.groupby('scenario_id').cumcount()
    df['time_frac'] = df['time_idx'] / 24.0
    df['time_remaining'] = 24 - df['time_idx']
    df['is_early'] = (df['time_idx'] <= 5).astype(int)
    df['is_mid'] = ((df['time_idx'] >= 6) & (df['time_idx'] <= 15)).astype(int)
    df['is_late'] = (df['time_idx'] >= 16).astype(int)

    # Handle missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().sum() > 0:
            df[f'{col}_is_missing'] = df[col].isna().astype(int)
            df[col] = df[col].fillna(df[col].median())

    # Ratio features
    if 'pack_station_count' in df.columns and 'robot_total' in df.columns:
        df['pack_per_robot'] = df['pack_station_count'] / (df['robot_total'] + 1e-6)
        df['robot_per_pack'] = df['robot_total'] / (df['pack_station_count'] + 1e-6)

    if 'order_inflow_15m' in df.columns and 'pack_station_count' in df.columns:
        df['order_per_station'] = df['order_inflow_15m'] / (df['pack_station_count'] + 1e-6)

    if 'robot_charging' in df.columns and 'charger_count' in df.columns:
        robot_charging = df['robot_charging']
        charge_queue = df['charge_queue_length'] if 'charge_queue_length' in df.columns else 0
        df['charge_pressure'] = (robot_charging + charge_queue) / (df['charger_count'] + 1e-6)

    if 'congestion_score' in df.columns and 'low_battery_ratio' in df.columns:
        df['congestion_x_lowbat'] = df['congestion_score'] * df['low_battery_ratio']

    if 'charge_pressure' in df.columns and 'congestion_score' in df.columns:
        df['charge_pressure_x_congestion'] = df['charge_pressure'] * df['congestion_score']

    # Time-series features (within scenario only)
    seq_cols = [
        'order_inflow_15m', 'unique_sku_15m', 'robot_active', 'robot_idle',
        'robot_charging', 'battery_mean', 'battery_std', 'low_battery_ratio',
        'charge_queue_length', 'avg_charge_wait', 'congestion_score',
        'max_zone_density', 'blocked_path_15m', 'near_collision_15m',
        'fault_count_15m', 'avg_recovery_time', 'task_reassign_15m',
        'replenishment_overlap', 'pack_utilization', 'loading_dock_util',
        'staging_area_util', 'label_print_queue'
    ]

    for col in seq_cols:
        if col not in df.columns:
            continue
        grp = df.groupby('scenario_id')[col]
        df[f'{col}_lag1'] = grp.shift(1)
        df[f'{col}_lag2'] = grp.shift(2)
        df[f'{col}_diff1'] = df[col] - df[f'{col}_lag1']

        lag1 = grp.shift(1)
        df[f'{col}_rollmean3_prev'] = lag1.transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f'{col}_rollmax3_prev'] = lag1.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f'{col}_dev_rollmean3_prev'] = df[col] - df[f'{col}_rollmean3_prev']

    baseline_cols = [
        'order_inflow_15m', 'unique_sku_15m', 'avg_items_per_order', 'urgent_order_ratio',
        'heavy_item_ratio', 'cold_chain_ratio', 'sku_concentration', 'bulk_order_ratio',
        'avg_trip_distance', 'network_latency_ms', 'air_quality_idx',
        'barcode_read_success_rate', 'hvac_power_kw', 'ambient_noise_db'
    ]

    for col in baseline_cols:
        if col not in df.columns:
            continue
        prev = df.groupby('scenario_id')[col].shift(1)
        df[f'{col}_expmean_prev'] = (
            prev.groupby(df['scenario_id'])
            .expanding(min_periods=1).mean()
            .reset_index(level=0, drop=True)
        )
        df[f'{col}_delta_expmean_prev'] = df[col] - df[f'{col}_expmean_prev']

    # Threshold features
    if 'battery_mean' in df.columns:
        df['battery_below_44'] = np.maximum(44.0 - df['battery_mean'], 0)
    if 'charge_pressure' in df.columns:
        df['charge_pressure_above_1_36'] = np.maximum(df['charge_pressure'] - 1.36, 0)
    if 'pack_utilization' in df.columns:
        df['pack_util_sq'] = df['pack_utilization'] ** 2

    exclude_cols = {'ID', 'scenario_id', 'layout_id', 'avg_delay_minutes_next_30m', 'layout_type'}
    feature_cols = [
        col for col in df.columns
        if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col])
    ]

    for col in feature_cols:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    return df, feature_cols

train_df, feature_cols = create_features(train_df, layout_df)
test_df, _ = create_features(test_df, layout_df)

print(f"Total features: {len(feature_cols)}")

X_train = train_df[feature_cols].astype(np.float32)
y_train = train_df['avg_delay_minutes_next_30m'].astype(np.float32)
X_test = test_df[feature_cols].astype(np.float32)

# ============================================================================
# 3. SAMPLE WEIGHT (완화됨)
# ============================================================================

def create_sample_weight(y, time_idx=None):
    w = np.ones(len(y), dtype=np.float32)
    q90 = np.quantile(y, 0.90)
    q95 = np.quantile(y, 0.95)
    q99 = np.quantile(y, 0.99)

    # 이전: +0.15 / +0.25 / +0.50 → 완화: +0.10 / +0.15 / +0.30
    w += 0.10 * (y >= q90).astype(np.float32)
    w += 0.15 * (y >= q95).astype(np.float32)
    w += 0.30 * (y >= q99).astype(np.float32)

    if time_idx is not None:
        max_time = time_idx.max()
        w += 0.05 * (time_idx / max_time).astype(np.float32)

    return w

sample_weight = create_sample_weight(y_train, train_df['time_idx'])
print(f"Sample weight range: {sample_weight.min():.3f} - {sample_weight.max():.3f}")

# ============================================================================
# 4. CV SPLIT
# ============================================================================

def make_cv_folds(train_df, n_splits=5):
    folds = []
    unique_scenarios = train_df['scenario_id'].unique()
    np.random.seed(SEED)
    np.random.shuffle(unique_scenarios)

    for fold_id in range(n_splits):
        val_scenarios = set(unique_scenarios[fold_id::n_splits])
        val_mask = train_df['scenario_id'].isin(val_scenarios)
        train_idx = np.where(~val_mask)[0]
        val_idx = np.where(val_mask)[0]
        if len(val_idx) > 0:
            folds.append((train_idx, val_idx))

    return folds

cv_folds = make_cv_folds(train_df, n_splits=5)
print(f"Created {len(cv_folds)} CV folds")

# ============================================================================
# 5. MODEL CONFIGS (규제 강화)
# ============================================================================

def transform_target(y, mode):
    if mode == 'log1p':
        return np.log1p(np.clip(y, a_min=0, a_max=None))
    return y

def inverse_transform_target(y, mode):
    if mode == 'log1p':
        return np.expm1(y)
    return y

def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

models_config = [
    {
        'name': 'lgbm_raw',
        'family': 'lgbm',
        'target_transform': 'none',
        'weight': 0.30,
        'params': {
            'objective': 'mae',
            'num_leaves': 64,        # 96 → 64 (규제 강화)
            'learning_rate': 0.03,
            'n_estimators': 2000,    # early stopping이 결정
            'min_child_samples': 100, # 80 → 100 (규제 강화)
            'subsample': 0.85,
            'colsample_bytree': 0.80,
            'reg_lambda': 3.0,       # 1.5 → 3.0
            'reg_alpha': 0.3,        # 0.1 → 0.3
            'random_state': SEED, 'verbose': -1, 'n_jobs': -1
        }
    },
    {
        'name': 'lgbm_log',
        'family': 'lgbm',
        'target_transform': 'log1p',
        'weight': 0.25,
        'params': {
            'objective': 'huber',
            'alpha': 0.9,
            'num_leaves': 80,        # 128 → 80
            'learning_rate': 0.03,
            'n_estimators': 2000,
            'min_child_samples': 80, # 60 → 80
            'subsample': 0.85,
            'colsample_bytree': 0.80,
            'reg_lambda': 2.0,       # 1.0 → 2.0
            'reg_alpha': 0.2,        # 0.05 → 0.2
            'random_state': SEED, 'verbose': -1, 'n_jobs': -1
        }
    },
    {
        'name': 'xgb_raw',
        'family': 'xgb',
        'target_transform': 'none',
        'weight': 0.25,
        'params': {
            'objective': 'reg:absoluteerror',
            'max_depth': 6,
            'learning_rate': 0.03,
            'n_estimators': 2000,
            'min_child_weight': 10.0,
            'subsample': 0.85,
            'colsample_bytree': 0.80,
            'reg_lambda': 3.0,
            'reg_alpha': 0.2,
            'early_stopping_rounds': 50,  # 생성자에서 지정
            'random_state': SEED, 'verbosity': 0,
            'tree_method': 'hist', 'n_jobs': -1
        }
    },
    {
        'name': 'catboost_log',
        'family': 'catboost',
        'target_transform': 'log1p',
        'weight': 0.20,
        'params': {
            'loss_function': 'MAE',
            'iterations': 2000,
            'learning_rate': 0.03,
            'depth': 6,              # 8 → 6
            'l2_leaf_reg': 10.0,     # 5.0 → 10.0
            'bootstrap_type': 'Bernoulli',
            'subsample': 0.85,
            'random_state': SEED,
            'verbose': False,
            'allow_writing_files': False
        }
    },
]

# ============================================================================
# 6. CV TRAINING (Early Stopping 적용)
# ============================================================================

print("\n" + "=" * 80)
print("Cross-validation (with Early Stopping)...")
print("=" * 80)

EARLY_STOPPING_ROUNDS = 50

cv_results = {}
best_iterations = {}  # 모델별 fold best iteration 기록
oof_predictions = {cfg['name']: np.zeros(len(train_df)) for cfg in models_config}

for config in models_config:
    name = config['name']
    print(f"\n--- {name} ---")

    fold_scores = []
    fold_best_iters = []

    for fold_id, (tr_idx, val_idx) in enumerate(cv_folds):
        print(f"  Fold {fold_id+1}/{len(cv_folds)}...", end=' ', flush=True)

        X_tr = X_train.iloc[tr_idx]
        X_val = X_train.iloc[val_idx]
        y_tr = y_train.iloc[tr_idx]
        y_val = y_train.iloc[val_idx]

        y_tr_t = transform_target(y_tr, config['target_transform'])
        y_val_t = transform_target(y_val, config['target_transform'])
        sw = sample_weight[tr_idx]

        if config['family'] == 'lgbm':
            model = LGBMRegressor(**config['params'])
            model.fit(
                X_tr, y_tr_t,
                sample_weight=sw,
                eval_set=[(X_val, y_val_t)],
                eval_metric='mae',
                callbacks=[
                    early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                    log_evaluation(period=-1)
                ]
            )
            best_iter = model.best_iteration_

        elif config['family'] == 'xgb':
            model = XGBRegressor(**config['params'])
            model.fit(
                X_tr, y_tr_t,
                sample_weight=sw,
                eval_set=[(X_val, y_val_t)],
                verbose=False,
            )
            best_iter = model.best_iteration + 1  # 0-indexed → 1-indexed

        else:  # catboost
            model = CatBoostRegressor(**config['params'])
            model.fit(
                X_tr, y_tr_t,
                sample_weight=sw.astype(float),
                eval_set=(X_val, y_val_t),
                verbose=False,
                early_stopping_rounds=EARLY_STOPPING_ROUNDS
            )
            best_iter = model.best_iteration_

        fold_best_iters.append(best_iter)

        pred = model.predict(X_val)
        pred = inverse_transform_target(pred, config['target_transform'])
        pred = np.clip(pred, 0, None)
        oof_predictions[name][val_idx] = pred

        fold_mae = mae(y_val, pred)
        fold_scores.append(fold_mae)
        print(f"mae={fold_mae:.5f}, best_iter={best_iter}")

    mean_mae = np.mean(fold_scores)
    avg_best_iter = int(np.mean(fold_best_iters) * 1.1)  # 10% 버퍼 추가

    cv_results[name] = {
        'cv_mae': float(mean_mae),
        'fold_scores': [float(s) for s in fold_scores],
        'avg_best_iter': avg_best_iter,
        'fold_best_iters': fold_best_iters
    }
    best_iterations[name] = avg_best_iter

    print(f"  → CV MAE={mean_mae:.5f}, avg_best_iter={avg_best_iter}")

print("\n" + "=" * 80)
print("CV Results:")
print("=" * 80)
for name, scores in cv_results.items():
    print(f"{name}: cv_mae={scores['cv_mae']:.5f}, final_iters={scores['avg_best_iter']}")

# ============================================================================
# 7. AUTO WEIGHT ADJUSTMENT
# ============================================================================

print("\nAuto-adjusting weights...")
scores = [cv_results[cfg['name']]['cv_mae'] for cfg in models_config]
inv = [1.0 / max(s, 1e-6) for s in scores]
total = sum(inv)
auto_weights = [w / total for w in inv]

for cfg, w in zip(models_config, auto_weights):
    cfg['weight'] = w

print("Weights:", [f"{cfg['name']}={cfg['weight']:.3f}" for cfg in models_config])

# ============================================================================
# 8. FINAL TRAINING (best_iteration 사용)
# ============================================================================

print("\n" + "=" * 80)
print("Training final models (best iterations)...")
print("=" * 80)

final_models = []

for config in models_config:
    name = config['name']
    best_iter = best_iterations[name]
    print(f"\n{name} (n_estimators={best_iter})...", end=' ', flush=True)

    y_tr_t = transform_target(y_train, config['target_transform'])

    if config['family'] == 'lgbm':
        params = {**config['params'], 'n_estimators': best_iter}
        model = LGBMRegressor(**params)
        model.fit(X_train, y_tr_t, sample_weight=sample_weight)

    elif config['family'] == 'xgb':
        params = {**config['params'], 'n_estimators': best_iter}
        model = XGBRegressor(**params)
        model.fit(X_train, y_tr_t, sample_weight=sample_weight)

    else:  # catboost
        params = {**config['params'], 'iterations': best_iter}
        model = CatBoostRegressor(**params)
        model.fit(X_train, y_tr_t, sample_weight=sample_weight.astype(float), verbose=False)

    final_models.append(model)
    print("Done!")

# ============================================================================
# 9. PREDICTION
# ============================================================================

print("\nPredicting on test data...")
test_predictions = np.zeros(len(X_test))

for config, model in zip(models_config, final_models):
    pred = model.predict(X_test)
    pred = inverse_transform_target(pred, config['target_transform'])
    pred = np.clip(pred, 0, None)
    test_predictions += config['weight'] * pred
    print(f"  {config['name']} done (weight={config['weight']:.3f})")

print(f"\nPrediction range: {test_predictions.min():.2f} - {test_predictions.max():.2f}")
print(f"Prediction mean: {test_predictions.mean():.2f}")

# ============================================================================
# 10. SUBMISSION
# ============================================================================

submission = sample_sub.copy()
submission['avg_delay_minutes_next_30m'] = test_predictions
submission_path = OUTPUT_DIR / "submission.csv"
submission.to_csv(submission_path, index=False)

cv_results_path = OUTPUT_DIR / "cv_results.json"
with open(cv_results_path, 'w') as f:
    json.dump(cv_results, f, indent=2)

config_path = OUTPUT_DIR / "model_config.json"
with open(config_path, 'w') as f:
    json.dump({
        'models': [{'name': c['name'], 'weight': float(c['weight']), 'best_iter': best_iterations[c['name']]} for c in models_config],
        'seed': SEED,
        'feature_count': len(feature_cols),
        'early_stopping_rounds': EARLY_STOPPING_ROUNDS,
    }, f, indent=2)

print(f"\n✓ Submission saved: {submission_path}")
print(f"✓ CV results saved: {cv_results_path}")

print("\n" + "=" * 80)
print("✓ v2 Training complete!")
print("=" * 80)
print(f"\nSubmission: submission_output_v2/submission.csv")
