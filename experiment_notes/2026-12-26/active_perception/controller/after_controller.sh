#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
exec 9>controller/eval.lock
flock -n 9 || exit 75
exec >>controller/eval.log 2>&1
trap 'rc=$?; echo "$rc" > controller/exit.tmp; mv controller/exit.tmp controller/exit' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
PY=/srv/geo/vllm-env/bin/python
sha256sum -c controller/code.sha256
"$PY" -Bu controller/test_controller.py
echo 'Awaiting sealed cache via file lock'
exec 8<analysis.lock
flock -s 8
test -s cache/done.json
sha256sum -c offline.sha256
"$PY" -Bu controller/evaluate.py --exclude-pilot
"$PY" -Bu controller/evaluate.py
tar -czf controller/archive.tgz.partial controller/*_1892.npz controller/*_2000.npz controller/result_1892.json controller/result_2000.json controller/code.sha256
mv controller/archive.tgz.partial controller/archive.tgz
sha256sum controller/archive.tgz
