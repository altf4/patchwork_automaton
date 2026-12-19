#!/usr/bin/env bash
set -euo pipefail
[[ "$(hostname | tr '[:upper:]' '[:lower:]')" == raytracer* ]] || { echo 'Builds must run on raytracer' >&2; exit 1; }
root=/home/altf4/benchmarks/engine-expansion-20261109
export PATH="$root/native/bin:$root/toolchain/bin:$PATH"
export ENGINE_SOURCE_ROOT="$root/sources" ENGINE_BUILD_ROOT="$root/build"
export CARGO_BUILD_JOBS=2 RUSTFLAGS='-C target-cpu=x86-64-v3' CC=cc CXX=c++
for engine in "$@"; do
    python3 "$root/harness/prepare_expansion.py" "$engine"
    cargo build --release --manifest-path "$root/build/$engine/Cargo.toml" > "$root/build/$engine/build.log" 2>&1
    cp "$root/build/$engine/target/release/bench-$engine" "$root/harness/"
done
