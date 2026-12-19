#!/usr/bin/env bash
set -euo pipefail

root=/home/altf4/benchmarks/standard-action-roles-20261030
output="$root/cache-throughput-20x10-cp200-v5"
log="$root/cache-throughput-20x10.log"
if [[ -e "$output" || -e "$log" ]]; then
  echo 'Cache pilot output or log already exists; refusing to overwrite.' >&2
  exit 1
fi
touch "$log"
source /home/altf4/benchmarks/mtgo-cpu-gpu-20261024/env.sh
cd /home/altf4/benchmarks/standard-ppo-100000-compact-20261028/project-memory-v1

set +e
/usr/bin/time -f 'WALL_SECONDS=%e' /usr/bin/timeout 1200s env \
  PYTHONPATH="$root:src:." CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 \
  /home/altf4/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python -u \
  "$root/scripts/run_cache_standard_target_roles.py" \
  --checkpoint /home/altf4/benchmarks/standard-ppo-100000-compact-20261028/run/checkpoints/round-0200 \
  --checkpoint-sha256 9dee6381b34c35a370038a1ea6281d0ae284e5019ea3983573ee8bdf7c9b43e2 \
  --datasets /home/altf4/benchmarks/standard-imitation-36000-20261027/datasets-shared-gpu/stage-1 \
             /home/altf4/benchmarks/standard-imitation-36000-20261027/datasets-shared-gpu/stage-2 \
  --train-games-per-stage 20 --validation-games-per-stage 10 \
  --sample-seed 73 --batch-size 16 --unroll 8 --device gpu --output "$output" 2>&1 | tee -a "$log"
status=${PIPESTATUS[0]}
echo "EXIT_CODE=$status" | tee -a "$log"
exit "$status"
