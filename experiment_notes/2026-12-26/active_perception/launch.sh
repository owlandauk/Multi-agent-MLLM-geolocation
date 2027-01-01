#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec 8>launch.lock
flock -n 8 || exit 75
exec >>worker.log 2>&1
trap 'rc=$?; echo "$rc" > worker.exit.tmp; mv worker.exit.tmp worker.exit' EXIT
[[ ! -s cache/done.json ]] || exit 0
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PATH=/srv/geo/vllm-env/bin:$PATH
export VLLM_USE_V1=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
[[ "$(hostname -s)" == geo-gpu44 ]]
export CUDA_VISIBLE_DEVICES=0,1,2,3
while ! nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2+0>500||$3+0>10{exit 1}END{if(NR!=4)exit 1}'; do
    echo "$(date -u) waiting for free GPUs"; sleep 1800
done
python -Bu worker.py
