#!/usr/bin/env bash
# Uses a user-selected, already provisioned Linux machine. No provider API.
set -euo pipefail
umask 077
if [[ $# != 3 ]]; then
    echo "Usage: $0 smoke|start48|start96|compare|status|fetch USER@HOST RUN_NAME" >&2
    exit 2
fi
action=$1 host=$2 name=$3
[[ $host =~ ^([a-zA-Z0-9_][a-zA-Z0-9._-]*@)?[a-zA-Z0-9][a-zA-Z0-9._-]*$ &&
   $name =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo "Use a hostname or SSH alias and a simple run name" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
out="${OUT:-$here/../../../../outputs/verda-control-rl-100k-20261218}"
archive=control-2500.tar.gz
dir="control-benchmark-$name"
local_dir="$out/runs/$name"
connection=(-o ForwardAgent=no -o ServerAliveInterval=30)
if [[ $action == status || $action == fetch ]]; then
    [[ -f "$local_dir/host" && $(cat "$local_dir/host") == "$host" ]] ||
        { echo "No matching local launch for that run and host" >&2; exit 1; }
fi
case "$action" in
    compare|start48|start96|smoke)
        case "$action" in
            compare) options="--workers 48 96" ;;
            smoke) options="--smoke" ;;
            start48|start96) options="--workers ${action#start}" ;;
        esac
        mkdir -p "$out/runs"
        mkdir "$local_dir"
        printf '%s\n' "$host" > "$local_dir/host"
        date -u +%FT%TZ > "$local_dir/upload-started"
        cd "$out"
        sha256sum --check "$archive.sha256"
        hash=$(sha256sum "$archive" | cut -d' ' -f1)
        ssh "${connection[@]}" "$host" "
            set -eu
            umask 077
            mkdir $dir
            cd $dir
            cat > $archive
            echo '$hash  $archive' | sha256sum --check -
            tar -xzf $archive
            nohup sh -c 'python3 -Bu control-2500/run.py results $options; echo \$? > exit-code' \
                </dev/null >run.log 2>&1 &
            echo \"Started $dir with PID \$!\"
        " < "$archive"
        ;;
    status)
        ssh "${connection[@]}" "$host" "cd $dir && { tail -12 run.log; if test -f exit-code; then echo Exit code \$(cat exit-code); fi; }"
        ;;
    fetch)
        # Only fetch fully validated passes. A dropped VM must not produce a partial score.
        passes=$(ssh "${connection[@]}" "$host" "cd $dir/results && for f in w*/complete; do if test -f \"\$f\"; then echo \"\${f%/complete}\"; fi; done")
        [[ -n "$passes" ]] || { echo "No completed passes yet" >&2; exit 1; }
        folders=()
        args=()
        for pass in $passes; do
            case $pass in
                w24|w48|w96) ;;
                w[1-4]) args=(--deals 1) ;;
                *) echo "Unexpected pass $pass" >&2; exit 1 ;;
            esac
            if [[ ! -d "$local_dir/$pass" ]]; then
                tmp=$(mktemp -d "$local_dir/.fetch.XXXXXXXX")
                files=()
                for file in protocol.json result.json schedule.json telemetry.json games.jsonl.gz; do
                    files+=("$host:$dir/results/$pass/$file")
                done
                scp "${connection[@]}" "${files[@]}" "$tmp/"
                python3 -B "$here/report.py" "${args[@]}" "$tmp" >/dev/null
                mv -T "$tmp" "$local_dir/$pass"
                date -u +%FT%TZ > "$local_dir/$pass/download-finished"
            fi
            folders+=("$local_dir/$pass")
        done
        python3 -B "$here/report.py" "${args[@]}" "${folders[@]}"
        python3 -B "$here/report.py" --json "${args[@]}" "${folders[@]}" > "$local_dir/report.json"
        echo "Saved results in $local_dir"
        ;;
    *) echo "Unknown action $action" >&2; exit 2 ;;
esac
