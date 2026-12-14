#!/usr/bin/env bash
# scripts/run_warmup_sensitivity.sh
# Warm-up sensitivity analysis (Reviewer Comment 5):
# Run the same 5-seed experiment at warmup = 15s, 30s, 60s, 120s.
#
# Usage:
#   scripts/sandbox.sh bash scripts/run_warmup_sensitivity.sh
#
# Seeds are drawn fresh for each warmup duration (5 per duration = 20 total).
# After all runs complete, evaluate each series:
#   python3 -m analysis.warmup_sensitivity results/warmup_*

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR"

RUNS=5
CYCLES=8
PURPOSE="final"
WARMUPS=(15 30 60 120)

# Generate 20 fresh random seeds (5 per warmup duration)
SEEDS=()
for i in $(seq 1 $(( RUNS * ${#WARMUPS[@]} ))); do
    SEEDS+=( $(python3 -c "import random; print(random.randrange(2**31))") )
done

echo "============================================"
echo "  Warm-up Sensitivity Analysis"
echo "  Durations: ${WARMUPS[*]}"
echo "  Runs per duration: $RUNS"
echo "============================================"
echo ""

idx=0
for W in "${WARMUPS[@]}"; do
    # Slice 5 seeds for this warmup duration
    RUN_SEEDS=""
    for j in $(seq 0 $(( RUNS - 1 ))); do
        [ -n "$RUN_SEEDS" ] && RUN_SEEDS="$RUN_SEEDS,"
        RUN_SEEDS="$RUN_SEEDS${SEEDS[$idx]}"
        idx=$(( idx + 1 ))
    done

    OUT="results/warmup_${W}s"
    echo ">>> warmup=${W}s  seeds=${RUN_SEEDS}  out=${OUT}"
    python3 -m experiments.paper_run \
        --out "$OUT" \
        --runs "$RUNS" \
        --cycles "$CYCLES" \
        --seeds "$RUN_SEEDS" \
        --purpose "$PURPOSE" \
        --warmup-s "$W"
    echo ">>> warmup=${W}s complete: ${OUT}"
    echo ""
done

echo "============================================"
echo "  All warmup runs complete."
echo "  Evaluate with:"
echo "    python3 -m analysis.warmup_sensitivity results/warmup_15s results/warmup_30s results/warmup_60s results/warmup_120s"
echo "============================================"
