#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
target=${1:-routing_replay}
[[ "$target" =~ ^[[:alnum:]_-]+$ ]] || exit 2
mkdir "../$target"
cp ./*.py *_lock.json "../$target/"
cd "../$target"
export GEO_ARCHIVE="${GEO_ARCHIVE:-/private/tmp/geo_research_dec26}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/private/tmp/geo-review-uv}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for code in routing.py correlated.py two_branches.py lazy.py staged.py verify.py summarize.py; do
  uv run --offline --no-project --python 3.10 --with scikit-learn==1.7.2,threadpoolctl,numpy==2.2.6,scipy==1.15.3,joblib,pillow python -B "$code"
done
for f in hierarchy.csv correlated.csv joint.csv staged.csv summary.csv validation.json; do
  cmp "$f" ../routing_followup/"$f"
done

