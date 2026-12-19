#!/usr/bin/env bash
# Separate offline verifier. The trusted training executable and mailbox
# cannot be substituted for these. Never called on a Spot machine.
set -euo pipefail
umask 077
ulimit -c 0
ulimit -s 65536
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
main=$(dirname "$root")
archive="$HOME/benchmarks/belief-search-20261216"
runtime="$HOME/benchmarks/arena-ppo-weighted-families-admission-50k-20261124/direct-runtime-stackfix/runtime"
ctrl="$HOME/benchmarks/base-models/belief-search-150k-2026-12-17"
ram=/dev/shm/search-rl-100k-20261217
bin="$root/dist/belief-search"
case ${main##*/} in
    verda-v3) relay=verda ;;
    verda-v4) relay=verda-v4 ;;
    *) echo "Unknown Verda release" >&2; exit 2 ;;
esac
export RL_SCRATCH="$ram/$relay/verification"
export RL_FLEET="$ram/$relay/offline"
export RL_DISTRIBUTED_AUDIT=1
export CHECKS="$main/docs/benchmarks/belief-search-2026-12-16/checks/v25"
export LD_LIBRARY_PATH="$root/dist:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset RL_VERIFIED_TAPES
mkdir -p "$RL_SCRATCH" "$RL_FLEET"
sha256sum --check --quiet offline.sha256
case "${1:-}" in
    link)
        exec "$bin" fleet-link "${2:-240}"
        ;;
    check)
        # Only the tiny R50 fixture. The comparison uses the previous
        # release kept at its original path through the transition.
        p="$main/../precision-v2/run/slot-0/live"
        cd check
        sha256sum -c --quiet historical.sha256
        args=("$p/assets" "$ctrl/family-decks.json" "$p/outcome-v1" "$PWD/historical")
        "$bin" fleet-tapes "${args[@]}" "$PWD/distributed-replay"
        "$bin" attack-audit "${args[@]}" "$PWD/distributed-attack"
        RL_VERIFIED_TAPES="$PWD/distributed-replay" "$bin" export-tapes "${args[@]}" "$PWD/distributed-tapes" 4
        diff -qr orig-tapes/tapes distributed-tapes/tapes
        cmp <(LC_ALL=C sort orig-tapes/verified.jsonl) <(LC_ALL=C sort distributed-tapes/verified.jsonl)
        cmp orig-attack/pairs.jsonl distributed-attack/pairs.jsonl
        [[ $(wc -l <distributed-tapes/verified.jsonl) == 8 && $(wc -l <distributed-attack/pairs.jsonl) == 2 ]]
        sha256sum -c --quiet historical.sha256
        echo 'Verified all eight original tapes and two paired attack interventions.'
        ;;
    "$main/run")
        (cd "$main" && sha256sum --check --quiet run-files.sha256 continuation.sha256)
        (cd "$ctrl" && sha256sum --check --quiet SHA256SUMS)
        exec bash scripts/search/rl-audit.sh "$main/run" "$bin" "$ctrl/family-decks.json" "$runtime" \
            "$archive/metric-v7" "$archive/snapshots/grade-v2/analysis" 8
        ;;
    *) echo "Expected verifier link, check or the exact final training directory" >&2; exit 2 ;;
esac
