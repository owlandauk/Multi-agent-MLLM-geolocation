#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>.cpu_lock
flock -n 9 || exit 75
exec >> evaluator.log 2>&1
trap 'rc=$?; echo "$rc" > evaluator.exit.tmp; mv evaluator.exit.tmp evaluator.exit' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
echo 'Waiting for the inference lock to be released'
exec 8<../yfcc26k_v4_20261226/.lock
flock -s 8
test "$(cat ../yfcc26k_v4_20261226/run.exit)" = 0
test -s ../yfcc26k_v4_20261226/results.json
echo 'Running the frozen mixed inference rules on CPU'
../../vllm-env/bin/python -Bu check_mixed.py
echo 'CPU evaluation complete'

