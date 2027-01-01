#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
exec 6>full_agents/running.lock
flock -n 6 || exit 75
exec >>full_agents/run.log 2>&1
trap 'rc=$?; echo "$rc" > full_agents/exit.tmp; mv full_agents/exit.tmp full_agents/exit' EXIT
[[ "$(hostname -s)" == geo-gpu44 ]]
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export PATH=/srv/geo/vllm-env/bin:$PATH
export VLLM_USE_V1=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
sha256sum -c offline.sha256
sha256sum -c specialists/gpu.sha256
sha256sum -c full_agents/gpu.sha256
python -B -c 'from full_agents.jobs import jobs; print(len(jobs())-216,"additional rows")'
echo 'Waiting for pilot via file lock'
exec 7<specialists/running.lock
flock -s 7
test -s specialists/cache/done.json
test -s cache/done.json
export CUDA_VISIBLE_DEVICES=0,1,2,3
if [[ ! -s full_agents/cache/done.json ]]; then
    while ! nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2+0>500||$3+0>10{exit 1}END{if(NR!=4)exit 1}'; do
        echo "$(date -u) waiting for free GPUs"; sleep 1800
    done
fi
python -Bu full_agents/jobs.py
tar -czf full_agents/observations.tgz.tmp specialists/cache full_agents/cache full_agents/sealed.json full_agents/gpu.sha256
mv full_agents/observations.tgz.tmp full_agents/observations.tgz
sha256sum full_agents/observations.tgz
