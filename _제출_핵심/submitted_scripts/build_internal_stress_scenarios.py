#!/usr/bin/env python3
"""
Build internal_stress_scenario_ids.csv using only files inside submitted_scripts.

The stress set is the top 500 train scenarios by adversarial train-vs-test
probability, computed at scenario level from internal open (1) data.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "open (1)"
OUT_CSV = ROOT / "internal_stress_scenario_ids.csv"
OUT_SUMMARY = ROOT / "internal_stress_summary.json"


def scenario_features(df: pd.DataFrame, layout: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["__n__"] = df["ID"].str.extract(r"(\d+)", expand=False).fillna("0").astype(int)
    df = df.sort_values(["scenario_id", "__n__"])
    df = df.merge(layout, on="layout_id", how="left")

    drop = {"avg_delay_minutes_next_30m", "__n__"}
    numeric = [c for c in df.select_dtypes(include="number").columns if c not in drop]
    for c in numeric:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())

    aggs = df.groupby("scenario_id")[numeric].agg(["mean", "std", "min", "max"])
    aggs.columns = [f"{c}__{stat}" for c, stat in aggs.columns]
    aggs = aggs.fillna(0).reset_index()

    first_cols = ["scenario_id", "layout_id"]
    if "layout_type" in df.columns:
        first_cols.append("layout_type")
    first = df[first_cols].drop_duplicates("scenario_id")
    out = aggs.merge(first, on="scenario_id", how="left")
    if "layout_type" in out.columns:
        dummies = pd.get_dummies(out["layout_type"].astype(str), prefix="lt").astype(np.float32)
        out = pd.concat([out.drop(columns=["layout_type"]), dummies], axis=1)
    return out


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    layout = pd.read_csv(DATA_DIR / "layout_info.csv")

    tr = scenario_features(train, layout)
    te = scenario_features(test, layout)
    tr["__label"] = 0
    te["__label"] = 1

    all_df = pd.concat([tr, te], ignore_index=True, sort=False)
    feature_cols = [
        c for c in all_df.columns
        if c not in {"scenario_id", "layout_id", "__label"} and pd.api.types.is_numeric_dtype(all_df[c])
    ]
    for c in feature_cols:
        med = all_df.loc[all_df["__label"] == 0, c].median()
        all_df[c] = all_df[c].fillna(0 if pd.isna(med) else med)

    X = all_df[feature_cols].to_numpy(np.float32)
    y = all_df["__label"].to_numpy(np.int32)
    scenario_ids = all_df["scenario_id"].to_numpy()

    oof = np.zeros(len(all_df), dtype=np.float32)
    aucs = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for tr_idx, va_idx in kf.split(X):
        model = lgb.LGBMClassifier(
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=4,
            random_state=42,
            verbose=-1,
        )
        model.fit(
            X[tr_idx],
            y[tr_idx],
            eval_set=[(X[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        pred = model.predict_proba(X[va_idx])[:, 1]
        oof[va_idx] = pred
        aucs.append(float(roc_auc_score(y[va_idx], pred)))

    train_mask = y == 0
    train_scores = pd.DataFrame({
        "scenario_id": scenario_ids[train_mask],
        "test_like_prob": oof[train_mask],
    }).sort_values("test_like_prob", ascending=False)

    stress = train_scores.head(500)[["scenario_id", "test_like_prob"]]
    stress.to_csv(OUT_CSV, index=False)

    summary = {
        "method": "internal scenario-level adversarial top500",
        "auc_mean": float(np.mean(aucs)),
        "auc_per_fold": aucs,
        "n_features": len(feature_cols),
        "stress_scenarios": int(len(stress)),
        "score_min_top500": float(train_scores.head(500)["test_like_prob"].min()),
        "score_max": float(train_scores["test_like_prob"].max()),
        "elapsed_min": (time.time() - t0) / 60,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()
