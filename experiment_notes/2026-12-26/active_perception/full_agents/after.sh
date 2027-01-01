#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
exec 5>full_agents/analysis.lock
flock -n 5 || exit 75
exec >>full_agents/eval.log 2>&1
trap 'rc=$?; echo "$rc" > full_agents/eval.tmp; mv full_agents/eval.tmp full_agents/eval.exit' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
PY=/srv/geo/vllm-env/bin/python
sha256sum -c offline.sha256
sha256sum -c controller/code.sha256
sha256sum -c specialists/gpu.sha256
sha256sum -c specialists/cpu.sha256
sha256sum -c full_agents/gpu.sha256
sha256sum -c full_agents/cpu.sha256
"$PY" -Bu full_agents/test_full.py
echo 'Awaiting sealed 4000-row cache via lock'
exec 6<full_agents/running.lock
flock -s 6
test -s full_agents/sealed.json
sha256sum -c full_agents/cpu.sha256
"$PY" -Bu full_agents/analysis.py
tar -czf full_agents/evaluation.tgz.tmp full_agents/*_2000.npz full_agents/*_1892.npz full_agents/results_*.json full_agents/cpu.sha256
mv full_agents/evaluation.tgz.tmp full_agents/evaluation.tgz
sha256sum full_agents/evaluation.tgz
