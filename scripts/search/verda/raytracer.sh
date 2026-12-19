#!/usr/bin/env bash
# Run in an isolated, hashed continuation directory. Never expose this side
# of the link, the initial reader or either optimizer to a Spot worker.
set -euo pipefail
umask 077
ulimit -c 0
ulimit -s 65536
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
archive="$HOME/benchmarks/belief-search-20261216"
runtime="$HOME/benchmarks/arena-ppo-weighted-families-admission-50k-20261124/direct-runtime-stackfix/runtime"
ctrl="$HOME/benchmarks/base-models/belief-search-150k-2026-12-17"
ram=/dev/shm/search-rl-100k-20261217
bin="$root/dist/belief-search"
learner="$root/search-learner"
work="$root/run"
case ${root##*/} in
    verda-v3) relay=verda ;;
    verda-v4) relay=verda-v4 ;;
    *) echo "Unknown Verda release" >&2; exit 2 ;;
esac
export RL_SCRATCH="$ram/$relay/production"
export RL_FLEET="$ram/$relay/exchange"
export TMPDIR="$ram/tmp"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_CPP_LOG_LEVEL=ERROR
export LD_LIBRARY_PATH="$root/dist:$ram/torch/lib:$(find "$ram/nvidia" "$root/torch/lib/python3.12/site-packages/nvidia" -mindepth 2 -maxdepth 2 -name lib -type d | sort | paste -sd: -):${LD_LIBRARY_PATH:-}"
mkdir -p "$TMPDIR" "$RL_SCRATCH" "$RL_FLEET"
case "${1:-}" in
    link)
        exec "$bin" fleet-link "${2:-240}"
        ;;
    probe)
        exec "$bin" fleet-probe "$root/../precision-v2/run/slot-0/live" "$ctrl" "$root/check/reference51.json" "$root/check/${2:-probe}"
        ;;
    probe-panel)
        exec "$bin" run "$root/../precision-v2/run/slot-0/live/assets" "$ctrl/family-decks.json" \
            "$root/../precision-v2/run/slot-0/live/outcome-v1" "$root/check/panel.json" "$root/check/${2:-panel}"
        ;;
    "$work")
        # The training exchange never accepts private replay audits.
        unset RL_FLEET RL_VERIFIED_TAPES RL_DISTRIBUTED_AUDIT
        exec bash scripts/search/rl-audit.sh "$work" "$bin" "$ctrl/family-decks.json" "$runtime" "$archive/metric-v7" "$archive/snapshots/grade-v2/analysis" 8
        ;;
    resume|start) ;;
    *) echo "Expected probe, probe-panel, link, resume or start" >&2; exit 2 ;;
esac
test -r "$ram/torch/lib/libtorch_cuda.so"
(cd "$ctrl" && sha256sum --check --quiet SHA256SUMS)
sha256sum --check --quiet run-files.sha256
if [[ $1 == resume ]]; then
    sha256sum --check --quiet continuation.sha256
else
    # Initialize the protocol only. A verified continuation supplies all
    # historical receipts and both rotating snapshots before any resume.
    [[ -f "$work/PAUSE" && ! -f "$work/protocol.json" ]]
fi
workers=$(sed -nE 's/^[[:space:]]*"workers":[[:space:]]*(24|48),?$/\1/p' checks/throughput/selected.json)
[[ $workers == 24 || $workers == 48 ]]
test -s pilot/round-002/receipt.json
test -s recording-parity.json
export RL_AUDIT="$root/scripts/search/verda/raytracer.sh"
if [[ ${RL_DISTRIBUTED_AUDIT:-0} == 1 ]]; then
    (cd "$root/offline" && sha256sum --check --quiet offline.sha256)
    test -x "$root/offline/scripts/search/verda/offline.sh"
    export RL_AUDIT="$root/offline/scripts/search/verda/offline.sh"
fi
printf '%s requested %s with Verda CPU rollouts\n' "$(date -Is)" "$1"
exec "$bin" rl "$ctrl" "$archive/decision-v2/fit/best.npz" "$learner" "$work" "$workers" "$1"
