#!/usr/bin/env bash
# Build once on Linux. Only explicit inference dependencies go into the tarball.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
work="$PWD/.local/verda-control-20261218"
out="${OUT:-$PWD/../outputs/verda-control-rl-100k-20261218}"
runtime=$(realpath -e "${RUNTIME:-.local/search-20261216/runtime}")
release=$(realpath -e "${CONTROL:-../replays/numpy/base-models/control}")
mkdir -p "$work" "$out"
out=$(realpath "$out")
export CARGO_TARGET_DIR="$work/target" XDG_CACHE_HOME="$work/cache"
bin="$CARGO_TARGET_DIR/release/belief-search"

# Stage the usual locked graph, patches and source manifest. Use the same
# AVX2 baseline on Intel and AMD instead of inheriting the builder's ISA.
native/belief-search/build.sh "$work/engine" "$runtime" "${RUSTMAGE_GIT:-../../rustmage}" --prepare
export CARGO_ENCODED_RUSTFLAGS="-C"$'\x1f'"target-cpu=x86-64-v3"$'\x1f'"-L"$'\x1f'"native=$runtime"
(
    cd "$work/engine"
    python3 scripts/resource_guard.py -- cargo build --manifest-path belief-search/Cargo.toml \
        --release --locked --offline --bin belief-search
)

# A fresh directory prevents an old package or a local credential being included.
stage=$(mktemp -d "$work/stage.XXXXXXXX")
bundle="$stage/control-2500"
mkdir -p "$bundle"/{bin,control/assets,control/outcome-v1}
install -m 755 "$bin" "$bundle/bin"
install -m 644 "$runtime/libpatchwork_replay_converter.so" "$bundle/bin"
install -m 644 "$work/engine/.belief-search-hashes" "$bundle/bin/sources.sha256"
install -m 644 "$here"/{run,report}.py "$bundle"
(
    cd "$release"
    sha256sum --check --quiet SHA256SUMS
    install -m 644 control.json evaluation-protocol.json family-decks.json "$bundle/control"
    install -m 644 assets/{bank,encoder,manifest,semantics,tables}.json assets/weights.f32 "$bundle/control/assets"
    if [[ -f assets/leaf-identity.f32 ]]; then
        install -m 644 assets/leaf-identity.f32 "$bundle/control/assets"
    fi
    install -m 644 outcome-v1/{board,protocol,sampled,visible}.json "$bundle/control/outcome-v1"
)
(
    cd "$bundle"
    printf '%s\n' "$(cd "$work/engine" && rustc --version)" 'target-cpu=x86-64-v3' > build.txt
    python3 -B run.py --plan configs
    find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
    python3 -B run.py --check
)
archive=control-2500.tar.gz
tar -C "$stage" --owner=0 --group=0 --numeric-owner --sort=name --mtime=@0 -czf "$stage/$archive" control-2500
install -m 600 "$stage/$archive" "$out/$archive"
(cd "$out" && sha256sum "$archive" | tee "$archive.sha256")
printf 'Bundle: %s\nArchive: %s\n' "$bundle" "$out/$archive"
