#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
exec 7>specialists/running.lock
flock -n 7 || exit 75
exec >>specialists/run.log 2>&1
trap 'rc=$?; echo "$rc" > specialists/exit.tmp; mv specialists/exit.tmp specialists/exit' EXIT
[[ "$(hostname -s)" == geo-gpu44 ]]
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PATH=/srv/geo/vllm-env/bin:$PATH
export VLLM_USE_V1=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
sha256sum -c offline.sha256
sha256sum -c specialists/gpu.sha256
python -B -c 'from specialists.worker_agents import sample;print(len(sample()))'
echo 'Waiting on original collection lock'
exec 8<launch.lock
flock -s 8
test -s cache/done.json
if [[ ! -s specialists/cache/done.json ]]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    while ! nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2+0>500||$3+0>10{exit 1}END{if(NR!=4)exit 1}'; do
        echo "$(date -u) waiting for free GPUs"; sleep 1800
    done
    python -Bu specialists/worker_agents.py
fi
tar -czf specialists/observations.tgz.tmp specialists/cache specialists/gpu.sha256
mv specialists/observations.tgz.tmp specialists/observations.tgz
sha256sum specialists/observations.tgz
