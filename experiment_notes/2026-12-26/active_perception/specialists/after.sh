#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
exec 6>specialists/analysis.lock
flock -n 6 || exit 75
exec >>specialists/eval.log 2>&1
trap 'rc=$?; echo "$rc" > specialists/eval.tmp; mv specialists/eval.tmp specialists/eval.exit' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
PY=/srv/geo/vllm-env/bin/python
sha256sum -c offline.sha256
sha256sum -c controller/code.sha256
sha256sum -c specialists/gpu.sha256
sha256sum -c specialists/cpu.sha256
"$PY" -Bu specialists/test_agents.py
"$PY" -Bu specialists/evaluate_agents.py
echo 'Awaiting specialist cache on lock'
exec 7<specialists/running.lock
flock -s 7
test -s specialists/cache/done.json
"$PY" -Bu specialists/evaluate_agents.py --gpu-cache
tar -czf specialists/evaluation.tgz.tmp specialists/*_gpu.npz specialists/gpu.json specialists/offline.json specialists/cpu.sha256
mv specialists/evaluation.tgz.tmp specialists/evaluation.tgz
sha256sum specialists/evaluation.tgz
