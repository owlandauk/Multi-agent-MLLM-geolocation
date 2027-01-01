#!/bin/bash
# Keep existing tables untouched. Re-run in a parallel project tree of the same depth.
set -euo pipefail
cd "$(dirname "$0")"
source_dir=$PWD
stage=$(mktemp -d "${TMPDIR:-/tmp}/geo-audit.XXXXXXXX")
echo "Replay directory $stage"
mkdir -p "$stage/experiment_notes/2026-12-26/probability_loop/evidential_control"
target="$stage/experiment_notes/2026-12-26/probability_loop/evidential_control"
ln -s "$source_dir/../../../../cvhci" "$stage/cvhci"
cp ./*.py *_lock.json "$target/"
cp ../*.py ../locked.json ../*_dev.json ../*_audit.json ../*_guard.json ../*_hits.csv.gz "$target/../"
mkdir "$target/../routing_followup"
cp ../routing_followup/*.py ../routing_followup/*_staged.csv.gz "$target/../routing_followup/"
mkdir "$target/../../offline_v4"
cp ../../offline_v4/*.py ../../offline_v4/freeze.json ../../offline_v4/supplement.json "$target/../../offline_v4/"
cd "$target"
export GEO_ARCHIVE="${GEO_ARCHIVE:-/private/tmp/geo_research_dec26}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/private/tmp/geo-review-uv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
experiment_python() {
    uv run --offline --no-project --python 3.10 --with scikit-learn==1.7.2,threadpoolctl,numpy==2.2.6,scipy==1.15.3,joblib,pillow python -B "$@"
}
experiment_python replay_control.py all
for module in evaluate rescue nested stability robust matched budgets verify_results; do
    experiment_python "$module.py"
done
for file in *.csv robust.json; do cmp "$file" "$source_dir/$file"; done
echo "Replay verified"

