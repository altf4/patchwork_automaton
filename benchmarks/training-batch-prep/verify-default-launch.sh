#!/usr/bin/env bash
set -euo pipefail
D=/home/altf4/benchmarks/numeric-reader-default-20261031
T=/home/altf4/benchmarks/training-batch-prep-20261031
V=/home/altf4/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python
source /home/altf4/benchmarks/mtgo-cpu-gpu-20261024/env.sh
cd "$D/source"
export PYTHONPATH="$T:src:." CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 PATCHWORK_ROLLOUT_STORAGE=pickle
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 TF_ENABLE_ONEDNN_OPTS=0 TF_CPP_MIN_LOG_LEVEL=3 KERAS_BACKEND=tensorflow
if [ "$1" = override ]; then export PATCHWORK_NUMERIC_READ_WORKERS=4; else unset PATCHWORK_NUMERIC_READ_WORKERS; fi
exec "$V" -u /home/altf4/benchmarks/standard-ppo-100000-compact-20261028/memory-fix/guarded-launch.py \
 --root "$D/$1-guard" --command "$D/verify-$1-command.json" --min-available-mib 1536 --memory-grace-seconds 5 --check-seconds 2
