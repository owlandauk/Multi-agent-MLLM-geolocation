#!/bin/bash
# Keep the original reports intact. Write only in a NEW destination.
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo "Usage: bash reproduce.sh /absolute/path/replay.json.gz /absolute/path/extra_t0.gz /absolute/path/new-output" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")" && pwd)
for f in "$1" "$2"; do
  [[ "$f" = /* && -s "$f" ]] || { echo "Missing archive or non-absolute path $f" >&2; exit 2; }
done
mkdir "$3"
cd "$3"
cp "$root/freeze.json" "$root/freeze2.json" "$root/explore_plan.json" .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run_offline() {
  uv run --offline --no-project --python 3.10 --with scikit-learn==1.7.2,threadpoolctl,numpy==2.2.6,scipy==1.15.3,joblib python -B "$@"
}
run_offline "$root/test_mask.py" "$1"
run_offline "$root/replay.py" dev "$1"
run_offline "$root/combined.py" dev "$1"
run_offline "$root/replay.py" apply "$1"
run_offline "$root/combined.py" apply "$1"
run_offline "$root/robust.py" "$1"
run_offline "$root/explore.py" "$1"
run_offline "$root/supplement.py" "$1" "$2"
run_offline "$root/budget.py" "$1" "$2"
run_offline "$root/check_budget.py" "$1" "$2"
run_offline "$root/ablate.py" "$1" "$2"
run_offline "$root/lean.py" "$1" "$2"
run_offline "$root/export_results.py"
cmp all_results.csv "$root/all_results.csv"
echo "Matched all_results.csv"
