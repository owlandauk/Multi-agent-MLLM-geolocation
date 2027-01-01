#!/bin/bash
# Keep the original result tables intact by using a new sibling directory.
set -euo pipefail
cd "$(dirname "$0")"
target=${1:-probability_replay}
[[ "$target" =~ ^[[:alnum:]_-]+$ ]] || exit 2
mkdir "../$target"
cp ./*.py locked.json followup.json "../$target/"
cd "../$target"
export GEO_ARCHIVE="${GEO_ARCHIVE:-/private/tmp/geo_research_dec26}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/private/tmp/geo-review-uv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
experiment_python() {
    uv run --offline --no-project --python 3.10 --with scikit-learn==1.7.2,threadpoolctl,numpy==2.2.6,scipy==1.15.3,joblib,pillow python -B "$@"
}
for code in evidence.py fusion.py round3.py; do experiment_python "$code"; done
experiment_python evaluate_loop.py freeze
experiment_python evaluate_loop.py im2gps3k yfcc4k yfcc26k
for code in guarded.py validation.py sequential_controls.py tempered.py module_checks.py export_tables.py; do
    experiment_python "$code"
done
for f in all_methods.csv paired.csv early_stop.csv; do cmp "$f" ../probability_loop/"$f"; done

