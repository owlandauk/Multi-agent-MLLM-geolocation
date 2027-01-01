#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>.lock
flock -n 9 || exit 75
exec >> run.log 2>&1
trap 'rc=$?; echo "$rc" > run.exit.tmp; mv run.exit.tmp run.exit' EXIT
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/../q3_t0_44_20261226/packages" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../../vllm-env/bin/python
if [[ ! -s complete.json ]]; then "$PY" -Bu infer.py; fi
unset CUDA_VISIBLE_DEVICES PYTHONPATH
"$PY" -Bu score.py

