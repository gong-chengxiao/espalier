#!/usr/bin/env bash
# Runs the main experiment programs end to end on a small synthetic history. Usage: bash tests/smoke.sh WORK [THREADS]
# BASELINES=tanns_comp,rewind also runs those existing indexes (after baselines/setup.sh).
set -euo pipefail
export ESPALIER_MIN_REP_S=0.01
cd "$(dirname "$0")/.."
w="${1:?usage: smoke.sh WORK [THREADS]}"; t="${2:-4}"; py="${PYTHON:-python3}"
mkdir -p "$w"; w="$(cd "$w" && pwd)"
$py tests/small_data.py "$w/data"
c=(--data-root "$w/data" --splits-dir "$w/splits" --graph-cache-dir "$w/cache" --threads "$t")
$py bench/run_layouts.py "${c[@]}" --out-dir "$w/layouts" --scope w1:tiny --budgets 1.20
$py bench/run_layouts_full_pool.py "${c[@]}" --ref "$w/layouts/r1_w1_tiny_d384.json" --out "$w/full_pool"
$py bench/run_partitioning.py "${c[@]}" --out-dir "$w/partitioning" --scope w1:tiny
ESPALIER_RECLAIM_DIR=src $py bench/run_lifecycle.py "${c[@]:0:4}" --threads "$t" --out-dir "$w/online" \
    --subpart online --online-policy delta --scope w1:tiny
mkdir -p "$w/curves"
$py bench/run_curves.py --data "$w/data" --cache "$w/cache" --splits "$w/splits" --work "$w/tmp" --refs "$w/layouts" \
    --out "$w/curves" --scope w1:tiny --design own
$py bench/run_visibility.py "$w/visibility.json.gz"
if [ -n "${BASELINES:-}" ]; then
    $py bench/run_baselines.py "${c[@]}" --out-dir "$w/baselines" --work-dir "$w/tmp" --scope w1:tiny --arms "$BASELINES"
fi
echo "smoke test passed"
