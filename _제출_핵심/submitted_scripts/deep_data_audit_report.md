# Deep Data Audit

## 1. Target Distribution
{
  "0.01": 0.0,
  "0.05": 1.1612777453136278,
  "0.1": 2.1556280123683353,
  "0.25": 4.278801442088757,
  "0.5": 9.032652172790963,
  "0.75": 25.791868603811338,
  "0.9": 45.24371075973489,
  "0.95": 60.792706054251425,
  "0.99": 120.8547210696752,
  "0.995": 166.2584927200935,
  "0.999": 301.390644575042,
  "mean": 18.962295720997325,
  "std": 27.35137362968404,
  "max": 715.8581189947475
}

## 2. Scenario Distribution
{
  "mean_q0.5": 9.554754278876336,
  "mean_q0.9": 45.957452449865904,
  "mean_q0.95": 60.711406169697256,
  "mean_q0.99": 99.91760244336507,
  "max_q0.5": 15.472540918313177,
  "max_q0.9": 68.03889888981006,
  "max_q0.95": 105.81997596286655,
  "max_q0.99": 268.37789783068354
}

## 3. Top Tail Feature Effects (y >= p95 vs y <= median)
- robot_idle: effect=-1.366, high_mean=11.443, low_mean=36.598
- order_inflow_15m: effect=1.300, high_mean=147.574, low_mean=61.486
- battery_mean: effect=-1.275, high_mean=44.280, low_mean=60.977
- low_battery_ratio: effect=1.269, high_mean=0.285, low_mean=0.005
- max_zone_density: effect=1.090, high_mean=0.122, low_mean=0.006
- sku_concentration: effect=1.071, high_mean=0.545, low_mean=0.357
- congestion_score: effect=1.050, high_mean=18.784, low_mean=0.825
- robot_charging: effect=1.044, high_mean=12.642, low_mean=0.556
- battery_std: effect=1.005, high_mean=21.179, low_mean=17.166
- urgent_order_ratio: effect=0.950, high_mean=0.175, low_mean=0.078
- near_collision_15m: effect=0.822, high_mean=0.742, low_mean=0.030
- robot_utilization: effect=0.801, high_mean=0.454, low_mean=0.259
- charge_queue_length: effect=0.800, high_mean=5.565, low_mean=0.073
- avg_charge_wait: effect=0.785, high_mean=4.987, low_mean=0.184
- loading_dock_util: effect=0.768, high_mean=0.517, low_mean=0.371
- unique_sku_15m: effect=0.754, high_mean=145.358, low_mean=71.923
- heavy_item_ratio: effect=0.748, high_mean=0.228, low_mean=0.150
- blocked_path_15m: effect=0.736, high_mean=0.876, low_mean=0.026
- fault_count_15m: effect=0.676, high_mean=0.585, low_mean=0.028
- cold_chain_ratio: effect=0.651, high_mean=0.130, low_mean=0.078

## 4. Top Train/Test Drift
- order_inflow_15m: mean_shift_sd=0.481, ks=0.198, train_mean=94.586, test_mean=131.676
- robot_active: mean_shift_sd=0.327, ks=0.109, train_mean=13.379, test_mean=17.122
- unique_sku_15m: mean_shift_sd=0.308, ks=0.109, train_mean=108.276, test_mean=140.776
- loading_dock_util: mean_shift_sd=0.304, ks=0.111, train_mean=0.420, test_mean=0.482
- staging_area_util: mean_shift_sd=0.278, ks=0.098, train_mean=0.429, test_mean=0.487
- forklift_active_count: mean_shift_sd=0.252, ks=0.083, train_mean=3.572, test_mean=4.071
- robot_charging: mean_shift_sd=0.251, ks=0.075, train_mean=6.129, test_mean=9.247
- prev_shift_volume: mean_shift_sd=0.241, ks=0.086, train_mean=2088.847, test_mean=2324.073
- daily_forecast_accuracy: mean_shift_sd=-0.208, ks=0.073, train_mean=0.788, test_mean=0.766
- low_battery_ratio: mean_shift_sd=0.197, ks=0.077, train_mean=0.136, test_mean=0.187
- charge_queue_length: mean_shift_sd=0.197, ks=0.053, train_mean=2.633, test_mean=4.026
- order_wave_count: mean_shift_sd=0.187, ks=0.058, train_mean=12.581, test_mean=13.696
- avg_charge_wait: mean_shift_sd=0.181, ks=0.055, train_mean=2.418, test_mean=3.557
- battery_mean: mean_shift_sd=-0.181, ks=0.071, train_mean=53.455, test_mean=50.673
- urgent_order_ratio: mean_shift_sd=0.169, ks=0.082, train_mean=0.112, test_mean=0.131
- blocked_path_15m: mean_shift_sd=0.158, ks=0.057, train_mean=0.463, test_mean=0.663
- robot_utilization: mean_shift_sd=0.156, ks=0.077, train_mean=0.326, test_mean=0.366
- near_collision_15m: mean_shift_sd=0.148, ks=0.056, train_mean=0.383, test_mean=0.522
- fault_count_15m: mean_shift_sd=0.141, ks=0.052, train_mean=0.337, test_mean=0.467
- congestion_score: mean_shift_sd=0.139, ks=0.081, train_mean=9.986, test_mean=12.697

## 5. Layout Coverage
{
  "train_layouts": 250,
  "test_layouts": 100,
  "test_seen_layouts": 50,
  "test_unseen_layouts": 50,
  "unseen_layout_ids_sample": [
    "WH_004",
    "WH_007",
    "WH_015",
    "WH_019",
    "WH_024",
    "WH_029",
    "WH_038",
    "WH_059",
    "WH_065",
    "WH_072",
    "WH_077",
    "WH_078",
    "WH_079",
    "WH_087",
    "WH_088",
    "WH_096",
    "WH_100",
    "WH_101",
    "WH_113",
    "WH_116"
  ]
}

## 6. Stress Sets
- parent_stress: {"n_scenarios": 500, "rows": 12500, "target_mae_if_zero": 22.549127942996865, "target_mean": 22.549127942996865, "target_p95": 69.57432877967736, "target_max": 507.5122707020652}
- internal_stress: {"n_scenarios": 500, "rows": 12500, "target_mae_if_zero": 26.429738580720773, "target_mean": 26.429738580720773, "target_p95": 77.55550683032959, "target_max": 410.77132889878897}

## 7. OOF Residual Breakdown
- V1_LSTM: stress=9.7772, overall=8.4883, q99=137.9646, bias_q99=-137.9646, pred_max=141.63
- AG_125: stress=9.8223, overall=8.4083, q99=141.7867, bias_q99=-141.7867, pred_max=130.06
- AG_base: stress=9.8274, overall=8.4153, q99=145.3079, bias_q99=-145.3079, pred_max=111.76
- V14: stress=10.0462, overall=8.5648, q99=152.6522, bias_q99=-152.6522, pred_max=104.72
- internal_v9: stress=10.2053, overall=8.7735, q99=151.2318, bias_q99=-151.2318, pred_max=151.43
- internal_v8: stress=10.2568, overall=8.8408, q99=150.4599, bias_q99=-150.4599, pred_max=99.35

## 8. Highest-Max Submission Files
- /Users/gimhuitae/공모전/스마트창고공모전DACON/submission_stress_opt_cv8.5103.csv: mean=inf, p99=nan, max=inf
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/sub_StressOpt_Scale2.28.csv: mean=78.08, p99=199.91, max=247.66
- /Users/gimhuitae/공모전/스마트창고공모전DACON/submission_optimal_ensemble_8.4485.csv: mean=76.77, p99=185.50, max=208.88
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/sub_LB_Aggressive_2.0x.csv: mean=63.46, p99=164.45, max=206.02
- /Users/gimhuitae/공모전/스마트창고공모전DACON/submission_v9_5model_cv8.4791.csv: mean=75.06, p99=181.97, max=205.14
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/sub_LBMachineOpt_scale2.28.csv: mean=63.32, p99=157.75, max=205.13
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/sub_LB_Aggressive_1.75x.csv: mean=63.39, p99=161.66, max=198.04
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/submission_LB8.0_Candidate.csv: mean=63.44, p99=158.88, max=190.06
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/sub_LB_Aggressive_1.25x.csv: mean=63.25, p99=156.09, max=182.08
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/submission_resid_cv8.4131.csv: mean=64.49, p99=157.25, max=179.56
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/submission_best_cv8.4153.csv: mean=63.18, p99=153.31, max=174.09
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/submission_phase4_cv8.4155.csv: mean=61.38, p99=148.97, max=170.62
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/submission_final_cv8.4157.csv: mean=60.89, p99=147.85, max=168.37
- /Users/gimhuitae/공모전/스마트창고공모전DACON/Antigravity스마트창고/sub_StressMetaStack_Extrap.csv: mean=26.15, p99=114.46, max=166.77
- /Users/gimhuitae/공모전/스마트창고공모전DACON/submission_v7tree_transformer_50_50.csv: mean=19.30, p99=54.47, max=129.13
- /Users/gimhuitae/공모전/스마트창고공모전DACON/submission_3model_optimal.csv: mean=19.29, p99=54.99, max=123.11
- /Users/gimhuitae/공모전/스마트창고공모전DACON/submission_v7tree_lstm_zscore_50_50.csv: mean=19.30, p99=54.09, max=120.94
- /Users/gimhuitae/공모전/스마트창고공모전DACON/submission_4model_v7tv3_blend.csv: mean=19.23, p99=54.32, max=119.02
- /Users/gimhuitae/공모전/스마트창고공모전DACON/submitted_scripts/submission_output_v5_log_tree/submission.csv: mean=19.15, p99=45.68, max=116.32
- /Users/gimhuitae/공모전/스마트창고공모전DACON/submitted_scripts/submission_output_v7_log_tree/submission.csv: mean=19.11, p99=45.81, max=116.29