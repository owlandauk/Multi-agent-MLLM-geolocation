#!/bin/bash
set -euo pipefail
umask 077
cd /srv/geo/experiments/v37_live_ccc3822e
exec 8>launch.lock
flock -n 8 || exit 1
[[ "$(hostname -s)" == geo-gpu44 ]]
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=0,1,2,3
export PATH=/srv/geo/vllm-env/bin:$PATH
export VLLM_USE_V1=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2+0>500||$3+0>10{exit 1}END{if(NR!=4)exit 1}'
exec python -Bu worker37.py
