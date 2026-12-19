#!/usr/bin/env bash
set -euo pipefail

root=/home/altf4/benchmarks/standard-action-roles-20261030
output="$root/reports/ab-full-paired-mono-green-strict.json"
log="$root/ab-full-paired-mono-green-strict.log"
if [[ -e "$output" || -e "$log" ]]; then
  echo 'Paired analysis output or log already exists; refusing to overwrite.' >&2
  exit 1
fi
touch "$log"
cd /home/altf4/benchmarks/standard-ppo-100000-compact-20261028/project-memory-v1

set +e
/usr/bin/time -f 'WALL_SECONDS=%e' /usr/bin/timeout 300s env \
  PYTHONPATH="$root:src:." CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 \
  /home/altf4/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python -u \
  "$root/scripts/run_analyze_standard_role_ab.py" \
  --cache "$root/cache-full-600x240-cp200-v5-sidecar" \
  --experiment "$root/ab-cache-full-600x240-cp200-v5-sidecar-strict/experiment.json" \
  --bootstrap-samples 10000 --seed 5721 --output "$output" 2>&1 | tee -a "$log"
status=${PIPESTATUS[0]}
echo "EXIT_CODE=$status" | tee -a "$log"
exit "$status"
