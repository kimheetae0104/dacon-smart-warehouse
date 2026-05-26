#!/bin/bash
# Wait for pb102 and LSTM v6 to finish, then run ensemble + pseudo
cd /Users/gimhuitae/공모전/스마트창고공모전DACON

echo "[$(date)] Waiting for pb102 to complete..."

# Wait for pb102 specifically
until ! ps aux | grep "run_pb102" | grep -v grep > /dev/null 2>&1; do
    echo "[$(date)] pb102 still running..."
    sleep 60
done
echo "[$(date)] pb102 DONE! Starting pseudo-label LSTM v2..."
python3 -u train_lstm_pseudo_v2.py > logs_lstm_pseudo_v2.txt 2>&1 &
echo "[$(date)] Pseudo-label LSTM v2 started (PID=$!)"

echo "[$(date)] Waiting for LSTM v6 to complete..."
until ! ps aux | grep "train_lstm_v6" | grep -v grep > /dev/null 2>&1; do
    echo "[$(date)] LSTM v6 still running..."
    sleep 60
done
echo "[$(date)] LSTM v6 DONE!"

echo "[$(date)] Waiting for all remaining training to complete..."
until ! ps aux | grep -E "train_lstm_pseudo_v2" | grep -v grep > /dev/null 2>&1; do
    echo "[$(date)] Pseudo v2 still running..."
    sleep 120
done

echo "[$(date)] pseudo_v2 done! Running intermediate ensemble..."
python3 make_ensemble_final.py | tee logs_ensemble_final.txt
python3 analyze_ensembles.py | tee logs_ensemble_analysis.txt

echo "[$(date)] Starting pseudo-label v3 (ensemble pseudo + extreme weighting)..."
python3 -u train_lstm_pseudo_v3.py > logs_lstm_pseudo_v3.txt 2>&1 &
PV3_PID=$!
echo "[$(date)] pseudo_v3 started (PID=$PV3_PID)"

until ! ps aux | grep "train_lstm_pseudo_v3" | grep -v grep > /dev/null 2>&1; do
    echo "[$(date)] pseudo_v3 still running..."
    sleep 120
done

echo "[$(date)] pseudo_v3 done! Running FINAL ensemble..."
python3 make_ensemble_final.py | tee logs_ensemble_final2.txt
python3 analyze_ensembles.py | tee logs_ensemble_analysis2.txt

echo "[$(date)] ALL DONE. Best submissions in submission_output_final_best/"
