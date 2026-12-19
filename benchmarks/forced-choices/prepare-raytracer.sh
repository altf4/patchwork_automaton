#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/altf4/benchmarks/rustmage-forced-choices-20261109
REFERENCE=/home/altf4/benchmarks/hartford-identity-ppo-20261102/project-trigger-v2
PROJECT="$ROOT/project"
export PATH=/home/altf4/benchmarks/hartford-compact-ppo-20261101/rust-toolchain-1.98.0/bin:/home/altf4/benchmarks/engine-expansion-20261109/native/bin:/usr/bin:/bin
export CC=/home/altf4/benchmarks/engine-expansion-20261109/native/bin/cc
export CARGO_BUILD_JOBS=1
export CARGO_TARGET_DIR="$PROJECT/.local/direct-standard/target-4f64940e46e0-capped256"
PYTHON=/home/altf4/benchmarks/mtgo-cpu-gpu-20261024/venv/bin/python
mkdir -p "$PROJECT/.local/direct-standard" "$ROOT/results" "$ROOT/logs"
if [ ! -d "$PROJECT/.local/direct-standard/rustmage-4f64940e46e0" ]; then
    cp -a --reflink=auto "$REFERENCE/.local/direct-standard/rustmage-4f64940e46e0" "$PROJECT/.local/direct-standard/"
fi
if [ ! -d "$CARGO_TARGET_DIR" ]; then
    cp -a --reflink=auto "$REFERENCE/.local/direct-standard/target-4f64940e46e0-capped256" "$PROJECT/.local/direct-standard/"
fi
chmod -R u+w "$PROJECT"
cp "$REFERENCE/native/direct-standard/Cargo.toml" "$PROJECT/native/direct-standard/Cargo.toml"
cp "$REFERENCE/native/direct-standard/Cargo.lock" "$PROJECT/native/direct-standard/Cargo.lock"
cp "$REFERENCE/src/patchwork_automaton/data/runtime-engine.json" "$PROJECT/src/patchwork_automaton/data/runtime-engine.json"
cd "$PROJECT"
"$PYTHON" scripts/patch-forced-engine.py .local/direct-standard/rustmage-4f64940e46e0 > "$ROOT/results/engine-extension.json"
export RUSTMAGE_ROOT="$PROJECT/.local/direct-standard/rustmage-4f64940e46e0"
"$PYTHON" scripts/build-direct-standard.py > "$ROOT/logs/build.stdout" 2> "$ROOT/logs/build.stderr"
export DIRECT_STANDARD_LIBRARY="$CARGO_TARGET_DIR/release/libpatchwork_direct_standard.so"
export PYTHONPATH="$PROJECT/src:$PROJECT/tests:$PROJECT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1
"$PYTHON" "$RUSTMAGE_ROOT/scripts/resource_guard.py" -- cargo test --release --offline --locked --manifest-path native/direct-standard/Cargo.toml > "$ROOT/logs/rust-tests.stdout" 2> "$ROOT/logs/rust-tests.stderr"
"$PYTHON" -m unittest test_forced_choices -v > "$ROOT/logs/python-tests.stdout" 2> "$ROOT/logs/python-tests.stderr"
printf 'build-and-tests-complete\n' > "$ROOT/results/build-status.txt"
