#!/usr/bin/env bash
set -euo pipefail

root=/home/altf4/benchmarks/standard-action-roles-20261030
cache="$root/cache-full-600x240-cp200-v5-sidecar"
output="$root/ab-cache-full-600x240-cp200-v5-sidecar-strict"
log="$root/ab-cache-full-600x240-sidecar-strict.log"
if [[ -e "$output" || -e "$log" ]]; then
  echo 'Full exact-role cached fit output or log already exists; refusing to overwrite.' >&2
  exit 1
fi
if [[ ! -f "$cache/cache.json" ]]; then
  echo 'Complete exact-role target cache is required before fitting.' >&2
  exit 1
fi
touch "$log"
source /home/altf4/benchmarks/mtgo-cpu-gpu-20261024/env.sh
cd /home/altf4/benchmarks/standard-ppo-100000-compact-20261028/project-memory-v1

set +e
/usr/bin/time -f 'WALL_SECONDS=%e' /usr/bin/timeout 600s env \
  PYTHONPATH="$root:src:." CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 \
  /home/altf4/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python -u \
  "$root/scripts/run_train_cached_standard_role_ab.py" \
  --cache "$cache" --seed 5721 --target-batch-size 16 \
  --epochs 4 --learning-rate 0.0003 --device gpu --output "$output" 2>&1 | tee -a "$log"
status=${PIPESTATUS[0]}
echo "EXIT_CODE=$status" | tee -a "$log"
exit "$status"
