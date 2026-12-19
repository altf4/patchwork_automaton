#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/altf4/benchmarks/rustmage-forced-choices-20261109
LAUNCH="$ROOT/project/benchmarks/forced-choices/run-raytracer.sh"
bash "$LAUNCH" --output "$ROOT/results/single-cpu-v3" --workers 1 --cpu 2 --games 20 --pairs 3 --fixed-panel > "$ROOT/logs/single-cpu-v3.stdout" 2> "$ROOT/logs/single-cpu-v3.stderr"
bash "$LAUNCH" --output "$ROOT/results/parallel-v3" --workers 48 --runners 2 --games 200 --pairs 3 --fixed-panel > "$ROOT/logs/parallel-v3.stdout" 2> "$ROOT/logs/parallel-v3.stderr"
