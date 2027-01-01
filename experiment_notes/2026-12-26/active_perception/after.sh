#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>analysis.lock
flock -n 9 || exit 75
exec >>analysis.log 2>&1
trap 'rc=$?; echo "$rc" > analysis.exit.tmp; mv analysis.exit.tmp analysis.exit' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
PY=/srv/geo/vllm-env/bin/python
"$PY" -Bu -m unittest test_active
echo "Waiting on worker lock"
exec 8>launch.lock
flock 8
test -s cache/done.json
sha256sum -c offline.sha256
"$PY" -Bu analyze43.py
tar -czf output.tar.gz.partial cache analysis.json im2gps3k_policy.npz yfcc4k_policy.npz
mv output.tar.gz.partial output.tar.gz
sha256sum output.tar.gz
