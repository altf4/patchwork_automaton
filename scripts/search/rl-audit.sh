#!/usr/bin/env bash
# Offline only. Reuse the original RustMage v7 bridge and its immutable
# Python observer. Rerun with the same arguments to resume completed blocks.
set -euo pipefail
umask 077
if (( $# < 6 || $# > 7 )); then
    echo "Usage: $0 WORK BIN CATALOG DIRECT_RUNTIME METRIC_ROOT GRADE_EXE [WORKERS]" >&2
    exit 2
fi
work=$(realpath -e "$1")
bin=$(realpath -e "$2")
catalog=$(realpath -e "$3")
runtime=$(realpath -e "$4")
metric=$(realpath -e "$5")
grade=$(realpath -e "$6")
workers=${7:-4}
if [[ ! $workers =~ ^[1-9][0-9]?$ ]] || (( workers > 96 )); then
    echo "Expected 1 to 96 workers" >&2
    exit 2
fi
project=$(cd "$(dirname "$0")/../.." && pwd)
checks=${CHECKS:-"$project/docs/benchmarks/belief-search-2026-12-16/checks/v25"}
checks=$(realpath -e "$checks")
final="$work/round-125"
panel="$final/control"
args=("$final/live/assets" "$catalog" "$final/live/outcome-v1" "$panel")
[[ -x $bin && -x $grade && -s $panel/result.json ]]
for key in selection opponent_selection; do
    grep -Eq "\"$key\"[[:space:]]*:[[:space:]]*\"search\"" "$panel/protocol.json"
done
grep -Eq '"deals"[[:space:]]*:[[:space:]]*2500[[:space:]]*[,}]' "$panel/protocol.json"
(cd "$runtime" && sha256sum --check --strict --status "$checks/runtime.sha256")
(cd "$metric" && sha256sum --check --strict --status "$checks/metric.sha256")
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$metric/src:$runtime/python"
export RUSTMAGE_LIBRARY="$runtime/librustmage.so"
export LD_LIBRARY_PATH="$(dirname "$bin"):$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

out="$final/audit-v7"
mkdir -p "$out"
exec 9>"$out/audit.lock"
flock -n 9 || { echo "An audit is already active" >&2; exit 1; }
stage=$(mktemp -d "$out/.work-XXXXXXXX")
# Never splice old evidence into a changed panel.
sha256sum "$bin" "$grade" "$catalog" "$panel"/{protocol.json,games.jsonl,schedule.json} \
    "$final/live/assets/manifest.json" "$final/live/outcome-v1/sampled.json" \
    "$checks"/{metric,runtime}.sha256 > "$stage/inputs.sha256"
if [[ -f "$out/inputs.sha256" ]]; then
    cmp "$stage/inputs.sha256" "$out/inputs.sha256"
else
    mv "$stage/inputs.sha256" "$out/inputs.sha256"
fi

# A separate offline fleet can reconstruct the natural games and test
# changed attacks. The original observer and the ten contiguous scoring
# blocks still run here. Store completed blocks across restarts.
unset RL_VERIFIED_TAPES
if [[ ${RL_DISTRIBUTED_AUDIT:-0} == 1 ]]; then
    : "${RL_FLEET:?separate offline mailbox required}"
    if [[ ! -d "$out/blunders" ]]; then
        replays="$out/replays"
        if [[ ! -s "$replays/checked.sha256" ]]; then
            "$bin" fleet-tapes "${args[@]}" "$replays"
            (cd "$replays" && sha256sum verified-source.json fleet.json >checked.sha256.tmp && mv checked.sha256.tmp checked.sha256)
        fi
        (cd "$replays" && sha256sum -c --quiet checked.sha256)
        export RL_VERIFIED_TAPES="$replays"
    fi
    # Complete this second rollout request before local scoring. No
    # temporary instance remains allocated while the observer is working.
    if [[ ! -d "$out/attacks" ]]; then
        "$bin" attack-audit "${args[@]}" "$stage/attacks"
        mv -T "$stage/attacks" "$out/attacks"
    fi
elif [[ -n ${RL_FLEET:-} ]]; then
    echo 'A fleet audit requires a dedicated verifier and a private mailbox' >&2
    exit 2
fi

# Recompute exactly the 10,000 starts in the final panel. Only games with
# natural outcomes enter v7. Each 250-deal block is atomic and resumable.
blocks=()
for ((first=0; first<2500; first+=250)); do
    part="deals-$first"
    blocks+=("$out/$part")
    if [[ ! -d "$out/$part" ]]; then
        # Limit private replay data to a single in-memory block. The v7
        # aggregator reads only the verification receipts and scores.
        cache=$(mktemp -d "${RL_SCRATCH:-$stage}/v7-XXXXXXXX")
        tapes="$cache/$part"
        "$bin" export-tapes "${args[@]}" "$tapes" "$workers" "$first" "$((first+250))"
        mkdir "$tapes/score"
        seq 0 "$((workers-1))" | xargs -P "$workers" -I% \
            "$grade" score "$tapes" "$tapes/score/part-%.jsonl" "$workers" %
        mkdir "$stage/$part"
        cp -a "$tapes"/{verified.jsonl,result.json,score} "$stage/$part/"
        mv -T "$stage/$part" "$out/$part"
        # Only remove the temporary directory we just created.
        rm -rf -- "$cache"
    fi
done
if [[ ! -d "$out/blunders" ]]; then
    "$grade" summarize "$stage/blunders" "${blocks[@]}"
    mv -T "$stage/blunders" "$out/blunders"
fi
if [[ ! -d "$out/attacks" ]]; then
    "$bin" attack-audit "${args[@]}" "$stage/attacks"
    mv -T "$stage/attacks" "$out/attacks"
fi
if [[ ${RL_DISTRIBUTED_AUDIT:-0} == 1 && -s "$out/attacks/result.json" && -s "$out/blunders/result.json" ]]; then
    # Keep hashes and measurement receipts. Delete only the disposable
    # inputs of the two verified jobs, including private action sequences.
    for d in "$out/replays" "$out/attacks"; do
        [[ -f "$d/verified-source.json" && -f "$d/fleet.json" && ! -L "$d" && ! -L "$d/frames" ]]
        if [[ -d "$d/frames" ]]; then
            find "$d/frames" -mindepth 1 -maxdepth 1 -type f -name '*.frame' -delete
            rmdir "$d/frames"
        fi
        rm -f -- "$d/reference.jsonl"
    done
fi
printf 'V7 flags and policy action counts for both seats are in %s\n' "$out/blunders/result.json"
printf 'Open-board attack interventions are in %s\n' "$out/attacks/result.json"
printf 'Override attribution and attack interventions cover the learner only.\n'
