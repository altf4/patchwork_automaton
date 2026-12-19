#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/altf4/benchmarks/rustmage-forced-choices-20261109
PROJECT="$ROOT/project"
cd "$PROJECT"
export PATH=/home/altf4/benchmarks/hartford-compact-ppo-20261101/rust-toolchain-1.98.0/bin:/home/altf4/benchmarks/engine-expansion-20261109/native/bin:/usr/bin:/bin
export CC=/home/altf4/benchmarks/engine-expansion-20261109/native/bin/cc
export CARGO_TARGET_DIR="$PROJECT/.local/direct-standard/target-4f64940e46e0-capped256"
export RUSTMAGE_ROOT="$PROJECT/.local/direct-standard/rustmage-4f64940e46e0"
export DIRECT_STANDARD_LIBRARY="$CARGO_TARGET_DIR/release/libpatchwork_direct_standard.so"
export PYTHONPATH="$PROJECT/src:$PROJECT/tests:$PROJECT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
PYTHON=/home/altf4/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python
LABEL="${1:?validation label required}"
mkdir -p "$ROOT/artifacts/$LABEL-before"
cp "$DIRECT_STANDARD_LIBRARY" "$ROOT/artifacts/$LABEL-before/"
"$PYTHON" scripts/build-direct-standard.py > "$ROOT/logs/build-$LABEL.stdout" 2> "$ROOT/logs/build-$LABEL.stderr"
"$PYTHON" "$RUSTMAGE_ROOT/scripts/resource_guard.py" -- cargo test --release --offline --locked --manifest-path native/direct-standard/Cargo.toml > "$ROOT/logs/rust-tests-$LABEL.stdout" 2> "$ROOT/logs/rust-tests-$LABEL.stderr"
"$PYTHON" -m unittest test_forced_choices -v > "$ROOT/logs/python-tests-$LABEL.stdout" 2> "$ROOT/logs/python-tests-$LABEL.stderr"
printf 'build-and-tests-complete\n' > "$ROOT/results/build-status-$LABEL.txt"
