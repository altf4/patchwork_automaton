#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/altf4/benchmarks/rustmage-forced-choices-20261109
PROJECT="$ROOT/project"
cd "$PROJECT"
export PYTHONPATH="$PROJECT/src:$PROJECT/tests:$PROJECT"
export DIRECT_STANDARD_LIBRARY="$PROJECT/.local/direct-standard/target-4f64940e46e0-capped256/release/libpatchwork_direct_standard.so"
export RUSTMAGE_ROOT="$PROJECT/.local/direct-standard/rustmage-4f64940e46e0"
PYTHON=/home/altf4/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python
CHECKPOINT=/home/altf4/benchmarks/hartford-identity-ppo-20261102/run-v1/checkpoints/round-0100/policy.keras
exec "$PYTHON" -u benchmarks/forced-choices/benchmark.py --checkpoint "$CHECKPOINT" "$@"
