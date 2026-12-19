#!/usr/bin/env bash
# Launch from the isolated, staged Raytracer release directory.
set -euo pipefail
umask 077
ulimit -c 0
ulimit -s 65536
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
archive="$HOME/benchmarks/belief-search-20261216"
runtime="$HOME/benchmarks/arena-ppo-weighted-families-admission-50k-20261124/direct-runtime-stackfix/runtime"
ctrl="$HOME/benchmarks/base-models/belief-search-150k-2026-12-17"
ram=/dev/shm/search-rl-100k-20261217
bin="$root/stage/dist/belief-search"
learner="$root/search-learner"
work="$root/run"
export RL_SCRATCH="$ram/production"
export TMPDIR="$ram/tmp"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_CPP_LOG_LEVEL=ERROR
export LD_LIBRARY_PATH="$root/stage/dist:$ram/torch/lib:$(find "$ram/nvidia" "$root/torch/lib/python3.12/site-packages/nvidia" -mindepth 2 -maxdepth 2 -name lib -type d | sort | paste -sd: -):${LD_LIBRARY_PATH:-}"

if [[ ${1:-} == */run ]]; then
    # Called by the supervisor after the final two panels close.
    [[ $1 == "$work" ]]
    exec bash scripts/search/rl-audit.sh "$work" "$bin" "$ctrl/family-decks.json" "$runtime" "$archive/metric-v7" "$archive/snapshots/grade-v2/analysis" 8
fi
[[ $# == 1 && ($1 == start || $1 == resume) ]] || { echo "Expected start or resume" >&2; exit 2; }
mkdir -p "$TMPDIR" "$RL_SCRATCH"
test -r "$ram/torch/lib/libtorch_cuda.so"
(cd "$ctrl" && sha256sum --check --quiet SHA256SUMS)
(cd "$root" && sha256sum --check --quiet run-files.sha256)
export RL_AUDIT="$root/scripts/search/rl-raytracer.sh"
workers=$(sed -nE 's/^[[:space:]]*"workers":[[:space:]]*(24|48),?$/\1/p' checks/throughput/selected.json)
[[ $workers == 24 || $workers == 48 ]]
test -s pilot/round-002/receipt.json
test -s recording-parity.json
# A single real command may continue after the terminal or SSH connection closes.
# Each completed round is verified before the next uses it.
printf '%s requested %s, %s workers\n' "$(date -Is)" "$1" "$workers"
exec "$bin" rl "$ctrl" "$archive/decision-v2/fit/best.npz" "$learner" "$work" "$workers" "$1"
