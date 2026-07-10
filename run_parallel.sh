#!/bin/bash
# run_parallel.sh
# Usage: bash run_parallel.sh
set -e
cd "$(dirname "$0")"
mkdir -p outputs

# ── 实验列表（要跑的全部实验）────────────────────
ALL_EXPS=(
    "Breakthrough_LGAN_DQN_512_4_24_mean"
    "Breakthrough_LGAN_A2C_512_4_24_mean"
    "Breakthrough_LGAN_DQN_512_2_24_mean"
    "Breakthrough_LGAN_DQN_512_1_24_mean"
    "Breakthrough_CNN_DQN"
    "Breakthrough_CNN_A2C"
    "Breakthrough_Masked_DQN"
    "Breakthrough_Unmasked_DQN"
)

SEEDS=(0 1 2)
MODE="default"
# ────────────────────────────────────────────────

EXPS_A=(); EXPS_B=()
for i in "${!ALL_EXPS[@]}"; do
    if (( i % 2 == 0 )); then
        EXPS_A+=("${ALL_EXPS[$i]}")
    else
        EXPS_B+=("${ALL_EXPS[$i]}")
    fi
done

echo "=== Parallel runner ==="
echo "Total experiments: ${#ALL_EXPS[@]}  |  Seeds: ${SEEDS[*]}  |  Mode: $MODE"
echo "Group A (${#EXPS_A[@]}): ${EXPS_A[*]}"
echo "Group B (${#EXPS_B[@]}): ${EXPS_B[*]}"
echo ""

python -u run_experiments.py --exps "${EXPS_A[@]}" --seeds "${SEEDS[@]}" --mode "$MODE" \
    >> outputs/run_a.log 2>&1 &
PID_A=$!

python -u run_experiments.py --exps "${EXPS_B[@]}" --seeds "${SEEDS[@]}" --mode "$MODE" \
    >> outputs/run_b.log 2>&1 &
PID_B=$!

echo "PID A: $PID_A  |  PID B: $PID_B"
echo "Logs: outputs/run_a.log  outputs/run_b.log"
echo "Waiting..."

wait $PID_A; RC_A=$?
wait $PID_B; RC_B=$?

echo ""
echo "=== Done ==="
echo "A exit: $RC_A  |  B exit: $RC_B"
echo ""
echo "--- A tail ---"
tail -15 outputs/run_a.log
echo ""
echo "--- B tail ---"
tail -15 outputs/run_b.log
