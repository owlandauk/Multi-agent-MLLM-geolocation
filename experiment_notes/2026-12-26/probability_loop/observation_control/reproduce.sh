#!/bin/bash
# Needs the adjacent evidential_control replay caches, code and local archives.
set -euo pipefail
cd "$(dirname "$0")"
source_dir=$PWD
stage=$(mktemp -d "${TMPDIR:-/tmp}/observation-check.XXXXXXXX")
ln -s "$source_dir/../evidential_control" "$stage/evidential_control"
mkdir "$stage/run"
stage="$stage/run"
echo "Replay directory $stage"
cp ./*.py dev_lock.json "$stage/"
cd "$stage"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/private/tmp/geo-review-uv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for module in bank experiment compare conflict factorial stages hybrid strength light validate; do
    uv run --offline --no-project --python 3.10 --with scikit-learn==1.7.2,threadpoolctl,numpy==2.2.6,scipy==1.15.3,joblib,pillow python -B "$module.py"
done
for file in *.csv *.json; do cmp "$file" "$source_dir/$file"; done
for file in *_calls.csv.gz; do
    cmp <(gzip -dc "$file") <(gzip -dc "$source_dir/$file")
done
echo "Replay verified"
