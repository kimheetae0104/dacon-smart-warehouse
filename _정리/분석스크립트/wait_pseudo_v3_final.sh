#!/bin/bash
# Wait for pseudo_v3, then run final ensemble
cd /Users/gimhuitae/공모전/스마트창고공모전DACON

echo "[$(date)] Waiting for pseudo_v3 to complete..."
until ! ps aux | grep "train_lstm_pseudo_v3" | grep -v grep > /dev/null 2>&1; do
    CV=$(grep "best MAE:" logs_lstm_pseudo_v3.txt 2>/dev/null | tail -1)
    echo "[$(date)] pseudo_v3 still running... $CV"
    sleep 120
done

echo "[$(date)] pseudo_v3 DONE! Running FINAL ensemble..."
python3 make_ensemble_final.py | tee logs_ensemble_final3.txt
python3 analyze_ensembles.py | tee logs_ensemble_analysis3.txt

echo "[$(date)] === ALL DONE ==="
echo "[$(date)] Check submission_output_final_best/ for all combinations"
echo ""
tail -30 logs_ensemble_analysis3.txt
