#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
exec 8>pilot.lock
flock -n 8 || exit 0
[[ "$(hostname -s)" == geo-gpu48 ]] || exit 1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export PATH="/srv/geo/vllm-blackwell-env/bin:$PATH"
PY=/srv/geo/vllm-blackwell-env/bin/python
deadline=$(($(date +%s)+129600))
idle_gpu() {
    local id
    id=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
       awk -F, '$2+0<1000 && $3+0<5 {print $1; exit}')
    if [[ -n "$id" ]] && [[ -z "$(nvidia-smi -i "$id" --query-compute-apps=pid --format=csv,noheader)" ]]; then echo "$id"; fi
}
for size in 7b 32b; do
    [[ -f "$size.complete" ]] && continue
    echo "$(date -Is) waiting for $size"
    while true; do
        [[ $(date +%s) -lt $deadline ]] || { echo "expired"; exit 3; }
        [[ ! -f STOP ]] || exit 0
        id=$(idle_gpu)
        if [[ -n "$id" ]]; then
            sleep 15
            if [[ "$id" == "$(idle_gpu)" ]]; then
                echo "$(date -Is) $size GPU $id"
                nvidia-smi -i "$id" --query-gpu=name,driver_version,power.limit --format=csv
                CUDA_VISIBLE_DEVICES="$id" "$PY" -Bu measure.py "$size" > "$size.log" 2>&1 || { tail -25 "$size.log"; exit 2; }
                break
            fi
        fi
        sleep 900
    done
    sleep 45
done
"$PY" -B combine_cost.py
echo "$(date -Is) complete"

