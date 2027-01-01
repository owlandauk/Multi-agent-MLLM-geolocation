#!/bin/bash
# Event-driven handoff via the controller's terminal status. Does not query GPU status.
set -euo pipefail
umask 077
cd /srv/geo/experiments/v37_live_ccc3822e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 8>scorer.lock
flock -n 8 || exit 1
until [[ -f stream/predictions.json ]]; do
    if ! kill -0 "$(cat controller.pid)" 2>/dev/null || grep -q '^Traceback (most recent call last):' gpu44.log; then
        echo 'Worker or controller error. See logs.'
        exit 1
    fi
    sleep 120
done
../../vllm-blackwell-env/bin/python -Bu score37.py
