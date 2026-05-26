"""
[제출 이력]
  1차 제출: 이 모델 단독 → LB 10.3959

DACON Smart Warehouse Prediction - Ensemble Model
Target: Improve from 10.44088 to 9.70~9.80

Strategy:
1. 4-model ensemble (LGBM raw, LGBM log, XGB raw, CatBoost log)
2. Extended time-series features (lag1/2, rolling, expanding)
3. Seen/unseen layout CV
4. Sample weighting (high target + late time)
5. Auto weight adjustment
"""

import warnings
warnings.filterwarnings('ignore')

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
import joblib

# ============================================================================
# CONFIG
# ============================================================================

DATA_DIR = Path("./open (1)")
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
LAYOUT_CSV = DATA_DIR / "layout_info.csv"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"

OUTPUT_DIR = Path("./submission_output")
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

print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")
print(f"Layout shape: {layout_df.shape}")

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

print("\n" + "=" * 80)
print("Feature Engineering...")
print("=" * 80)

def create_features(df, layout_df, is_train=True):
    """Create all features including time-series features"""

    df = df.copy()

    # Merge layout info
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
            df[col].fillna(df[col].median(), inplace=True)

    # Ratio features
    if 'pack_station_count' in df.columns and 'robot_total' in df.columns:
        df['pack_per_robot'] = df['pack_station_count'] / (df['robot_total'] + 1e-6)
        df['robot_per_pack'] = df['robot_total'] / (df['pack_station_count'] + 1e-6)

    if 'order_inflow_15m' in df.columns and 'pack_station_count' in df.columns:
        df['order_per_station'] = df['order_inflow_15m'] / (df['pack_station_count'] + 1e-6)

    if 'robot_charging' in df.columns and 'charger_count' in df.columns:
        df['charge_pressure'] = (df['robot_charging'] + df.get('charge_queue_length', 0)) / (df['charger_count'] + 1e-6)

    # Interaction features
    if 'congestion_score' in df.columns and 'low_battery_ratio' in df.columns:
        df['congestion_x_lowbat'] = df['congestion_score'] * df['low_battery_ratio']

    if 'charge_pressure' in df.columns and 'congestion_score' in df.columns:
        df['charge_pressure_x_congestion'] = df['charge_pressure'] * df['congestion_score']

    # ===== TIME SERIES FEATURES =====
    # Sequence columns for lag/rolling features
    seq_cols = [
        'order_inflow_15m', 'unique_sku_15m', 'robot_active', 'robot_idle',
        'robot_charging', 'battery_mean', 'battery_std', 'low_battery_ratio',
        'charge_queue_length', 'avg_charge_wait', 'congestion_score',
        'max_zone_density', 'blocked_path_15m', 'near_collision_15m',
        'fault_count_15m', 'avg_recovery_time', 'task_reassign_15m',
        'replenishment_overlap', 'pack_utilization', 'loading_dock_util',
        'staging_area_util', 'label_print_queue'
    ]

    # Add lag1, lag2, diff1, rolling features
    for col in seq_cols:
        if col not in df.columns:
            continue

        grp = df.groupby('scenario_id')[col]

        # Lag features
        df[f'{col}_lag1'] = grp.shift(1)
        df[f'{col}_lag2'] = grp.shift(2)

        # Diff feature
        df[f'{col}_diff1'] = df[col] - df[f'{col}_lag1']

        # Rolling features on lag1
        lag1 = grp.shift(1)
        df[f'{col}_rollmean3_prev'] = lag1.transform(lambda x: x.rolling(3, min_periods=1).mean())
        df[f'{col}_rollmax3_prev'] = lag1.transform(lambda x: x.rolling(3, min_periods=1).max())
        df[f'{col}_dev_rollmean3_prev'] = df[col] - df[f'{col}_rollmean3_prev']

    # Expanding mean features for baseline cols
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
        df[f'{col}_expmean_prev'] = prev.groupby(df['scenario_id']).expanding(min_periods=1).mean().reset_index(level=0, drop=True)
        df[f'{col}_delta_expmean_prev'] = df[col] - df[f'{col}_expmean_prev']

    # Threshold features
    if 'battery_mean' in df.columns:
        df['battery_below_44'] = np.maximum(44.0 - df['battery_mean'], 0)

    if 'charge_pressure' in df.columns:
        df['charge_pressure_above_1_36'] = np.maximum(df['charge_pressure'] - 1.36, 0)

    if 'pack_utilization' in df.columns:
        df['pack_util_sq'] = df['pack_utilization'] ** 2

    # Select feature columns
    exclude_cols = {'ID', 'scenario_id', 'layout_id', 'avg_delay_minutes_next_30m', 'layout_type'}
    feature_cols = [col for col in df.columns if col not in exclude_cols and pd.api.types.is_numeric_dtype(df[col])]

    # Fill remaining NaNs
    for col in feature_cols:
        if df[col].isna().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)

    return df, feature_cols

print("Creating features for train data...")
train_df, feature_cols = create_features(train_df, layout_df, is_train=True)
print(f"Total features: {len(feature_cols)}")

print("Creating features for test data...")
test_df, _ = create_features(test_df, layout_df, is_train=False)

X_train = train_df[feature_cols].astype(np.float32)
y_train = train_df['avg_delay_minutes_next_30m'].astype(np.float32)

X_test = test_df[feature_cols].astype(np.float32)

# ============================================================================
# 3. SAMPLE WEIGHT
# ============================================================================

def create_sample_weight(y, time_idx=None):
    """Create sample weights for high-delay and late samples"""
    w = np.ones(len(y), dtype=np.float32)

    # Target-based bonus
    q90 = np.quantile(y, 0.90)
    q95 = np.quantile(y, 0.95)
    q99 = np.quantile(y, 0.99)

    w += 0.15 * (y >= q90).astype(np.float32)
    w += 0.25 * (y >= q95).astype(np.float32)
    w += 0.50 * (y >= q99).astype(np.float32)

    # Time-based bonus (late preference)
    if time_idx is not None:
        max_time = time_idx.max()
        w += 0.08 * (time_idx / max_time).astype(np.float32)

    return w

sample_weight = create_sample_weight(y_train, train_df['time_idx'])
print(f"Sample weight range: {sample_weight.min():.3f} - {sample_weight.max():.3f}")

# ============================================================================
# 4. CV SPLIT - Seen/Unseen Layout
# ============================================================================

def make_cv_folds(train_df, n_splits=5):
    """Create stable CV folds by scenario grouping"""
    folds = []
    unique_scenarios = train_df['scenario_id'].unique()
    np.random.seed(SEED)
    np.random.shuffle(unique_scenarios)

    for fold_id in range(n_splits):
        val_scenarios = set(unique_scenarios[fold_id::n_splits])
        val_mask = train_df['scenario_id'].isin(val_scenarios)
        train_idx = np.where(~val_mask)[0]
        val_idx = np.where(val_mask)[0]

        if len(val_idx) > 0:  # Safety check
            folds.append((train_idx, val_idx))

    return folds

cv_folds = make_cv_folds(train_df, n_splits=5)

print(f"Created {len(cv_folds)} CV folds")

# ============================================================================
# 5. MODEL TRAINING - CV
# ============================================================================

def transform_target(y, mode='log1p'):
    """Transform target"""
    if mode == 'log1p':
        return np.log1p(np.clip(y, a_min=0, a_max=None))
    return y

def inverse_transform_target(y, mode='log1p'):
    """Inverse transform"""
    if mode == 'log1p':
        return np.expm1(y)
    return y

def mae(y_true, y_pred):
    """MAE metric"""
    return np.mean(np.abs(y_true - y_pred))

print("\n" + "=" * 80)
print("Cross-validation Training...")
print("=" * 80)

models_config = [
    {'name': 'lgbm_raw', 'family': 'lgbm', 'target_transform': 'none', 'weight': 0.30,
     'params': {'objective': 'mae', 'num_leaves': 96, 'learning_rate': 0.03,
                'n_estimators': 600, 'min_child_samples': 80, 'subsample': 0.9,
                'colsample_bytree': 0.85, 'reg_lambda': 1.5, 'reg_alpha': 0.1,
                'random_state': SEED, 'verbose': -1, 'n_jobs': -1}},

    {'name': 'lgbm_log', 'family': 'lgbm', 'target_transform': 'log1p', 'weight': 0.25,
     'params': {'objective': 'huber', 'alpha': 0.9, 'num_leaves': 128, 'learning_rate': 0.03,
                'n_estimators': 600, 'min_child_samples': 60, 'subsample': 0.9,
                'colsample_bytree': 0.85, 'reg_lambda': 1.0, 'reg_alpha': 0.05,
                'random_state': SEED, 'verbose': -1, 'n_jobs': -1}},

    {'name': 'xgb_raw', 'family': 'xgb', 'target_transform': 'none', 'weight': 0.25,
     'params': {'objective': 'reg:absoluteerror', 'max_depth': 8, 'learning_rate': 0.03,
                'n_estimators': 600, 'min_child_weight': 6.0, 'subsample': 0.9,
                'colsample_bytree': 0.85, 'reg_lambda': 1.5, 'reg_alpha': 0.05,
                'random_state': SEED, 'verbosity': 0, 'tree_method': 'hist', 'n_jobs': -1}},

    {'name': 'catboost_log', 'family': 'catboost', 'target_transform': 'log1p', 'weight': 0.20,
     'params': {'loss_function': 'MAE', 'iterations': 700, 'learning_rate': 0.03,
                'depth': 8, 'l2_leaf_reg': 5.0, 'bootstrap_type': 'Bernoulli',
                'subsample': 0.9, 'random_state': SEED, 'verbose': False,
                'allow_writing_files': False}},
]

cv_results = {}
oof_predictions = {config['name']: np.zeros(len(train_df)) for config in models_config}

for config in models_config:
    print(f"\n--- Training {config['name']} ---")

    fold_scores = []

    for fold_id, (tr_idx, val_idx) in enumerate(cv_folds):
        print(f"  Fold {fold_id+1}/{len(cv_folds)}...", end=' ')

        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        # Transform target
        y_tr_t = transform_target(y_tr, config['target_transform'])
        y_val_t = transform_target(y_val, config['target_transform'])

        # Get sample weight for this fold
        sw = sample_weight[tr_idx]

        # Train model
        if config['family'] == 'lgbm':
            model = LGBMRegressor(**config['params'])
            model.fit(X_tr, y_tr_t, sample_weight=sw, eval_set=[(X_val, y_val_t)],
                     eval_metric='l1', callbacks=[])
        elif config['family'] == 'xgb':
            model = XGBRegressor(**config['params'])
            model.fit(X_tr, y_tr_t, sample_weight=sw, eval_set=[(X_val, y_val_t)], verbose=False)
        else:  # catboost
            model = CatBoostRegressor(**config['params'])
            model.fit(X_tr, y_tr_t, sample_weight=sw.astype(float), eval_set=(X_val, y_val_t), verbose=False)

        # Predict
        pred = model.predict(X_val)
        pred = inverse_transform_target(pred, config['target_transform'])
        pred = np.clip(pred, 0, None)

        # Store OOF and calculate MAE
        oof_predictions[config['name']][val_idx] = pred
        fold_mae = mae(y_val, pred)
        fold_scores.append(fold_mae)

        print(f"mae={fold_mae:.5f}")

    mean_mae = np.mean(fold_scores)

    cv_results[config['name']] = {
        'cv_mae': mean_mae,
        'fold_scores': fold_scores,
    }

    print(f"  → CV MAE={mean_mae:.5f}")

print("\n" + "=" * 80)
print("CV Results:")
print("=" * 80)
for name, scores in cv_results.items():
    print(f"{name}: cv_mae={scores['cv_mae']:.5f}")

# ============================================================================
# 6. AUTO WEIGHT ADJUSTMENT
# ============================================================================

print("\n" + "=" * 80)
print("Auto-adjusting weights based on CV results...")
print("=" * 80)

scores = [cv_results[config['name']]['cv_mae'] for config in models_config]
inverse_scores = [1.0 / max(s, 1e-6) for s in scores]
total = sum(inverse_scores)
auto_weights = [w / total for w in inverse_scores]

print("Original weights:", [f"{c['weight']:.3f}" for c in models_config])
print("Auto-adjusted weights:", [f"{w:.3f}" for w in auto_weights])

# Update config weights
for config, weight in zip(models_config, auto_weights):
    config['weight'] = weight

# ============================================================================
# 7. TRAIN FINAL MODELS
# ============================================================================

print("\n" + "=" * 80)
print("Training final models on full data...")
print("=" * 80)

final_models = []

for config in models_config:
    print(f"\nTraining final {config['name']}...", end=' ')

    y_tr_t = transform_target(y_train, config['target_transform'])

    if config['family'] == 'lgbm':
        model = LGBMRegressor(**config['params'])
        model.fit(X_train, y_tr_t, sample_weight=sample_weight)
    elif config['family'] == 'xgb':
        model = XGBRegressor(**config['params'])
        model.fit(X_train, y_tr_t, sample_weight=sample_weight)
    else:  # catboost
        model = CatBoostRegressor(**config['params'])
        model.fit(X_train, y_tr_t, sample_weight=sample_weight.astype(float), verbose=False)

    final_models.append(model)
    print("Done!")

# ============================================================================
# 8. PREDICTION
# ============================================================================

print("\n" + "=" * 80)
print("Making predictions on test data...")
print("=" * 80)

test_predictions = np.zeros(len(X_test))

for i, (config, model) in enumerate(zip(models_config, final_models)):
    print(f"Predicting with {config['name']}...", end=' ')

    pred = model.predict(X_test)
    pred = inverse_transform_target(pred, config['target_transform'])
    pred = np.clip(pred, 0, None)

    weight = config['weight']
    test_predictions += weight * pred

    print(f"Done! (weight={weight:.3f})")

print(f"\nFinal prediction range: {test_predictions.min():.2f} - {test_predictions.max():.2f}")
print(f"Final prediction mean: {test_predictions.mean():.2f}")

# ============================================================================
# 9. CREATE SUBMISSION
# ============================================================================

print("\n" + "=" * 80)
print("Creating submission file...")
print("=" * 80)

submission = sample_sub.copy()
submission['avg_delay_minutes_next_30m'] = test_predictions

submission_path = OUTPUT_DIR / "submission.csv"
submission.to_csv(submission_path, index=False)

print(f"✓ Submission saved to: {submission_path}")
print(f"  Shape: {submission.shape}")
print(f"  First 5 rows:")
print(submission.head())

# Save CV results
cv_results_path = OUTPUT_DIR / "cv_results.json"
with open(cv_results_path, 'w') as f:
    cv_to_save = {}
    for k, v in cv_results.items():
        cv_to_save[k] = {
            'cv_mae': float(v['cv_mae']),
            'fold_scores': [float(x) for x in v['fold_scores']]
        }
    json.dump(cv_to_save, f, indent=2)
print(f"\n✓ CV results saved to: {cv_results_path}")

# Save model config
config_path = OUTPUT_DIR / "model_config.json"
with open(config_path, 'w') as f:
    config_data = {
        'models': [{'name': c['name'], 'weight': float(c['weight'])} for c in models_config],
        'seed': SEED,
        'feature_count': len(feature_cols),
    }
    json.dump(config_data, f, indent=2)
print(f"✓ Model config saved to: {config_path}")

print("\n" + "=" * 80)
print("✓ Training complete!")
print("=" * 80)
