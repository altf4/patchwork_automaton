#!/usr/bin/env bash
# Run one arm locally on the selected host. DATA_ROOT contains the pinned Nov 23 bundles.
set -euo pipefail
if (( $# < 3 )); then
    echo "Usage: $0 {control|archetype} DATA_ROOT RUN_DIRECTORY [trainer options]" >&2
    exit 2
fi
arm=$1
case "$arm" in control|archetype) ;; *) echo "Unknown arm: $arm" >&2; exit 2 ;; esac
data_root=$(realpath "$2")
run_directory=$(realpath -m "$3")
project_root=$(cd "$(dirname "$0")/.." && pwd)
shift 3
runtime="$data_root/direct-playback-schema227-20261123/runtime"
parent="$data_root/base-models/hartford-imitation-pr688-2026-11-23/policy.keras"
export PYTHONPATH="$project_root/src:$project_root"
export PATCHWORK_ROLLOUT_STORAGE=pickle
export KERAS_BACKEND=tensorflow
export TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
unset AUTOTAP_SCHEDULE_FILE
exec "${PYTHON:-python3}" "$project_root/examples/train_native_ppo.py" \
    --protocol staged-selfplay --intermediate-rewards "$arm" --playback direct \
    --rounds 50 --warmup-games 0 --temperature 0.5 --seed 42 --weight-seed 42 \
    --workers 48 --device gpu --input-mib 4096 \
    --rustmage-root "$runtime" --rustmage-library "$runtime/librustmage.so" \
    --encoder-library "$runtime/libpatchwork_replay_converter.so" \
    --parent "$parent" --parent-sha256 8eb60c734b9a9a743862d93b18e57053573f2402562ec301bb7238afae3f7971 \
    --output "$run_directory" "$@"
