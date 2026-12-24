#!/usr/bin/env bash
# Stage a private, reproducible RustMage checkout. No changes to another
# project's worktree or any pinned runtime. The game's build runner owns
# Cargo serialization and the resource limit, including incremental builds.
set -euo pipefail
export LC_ALL=C
source_dir=$(cd "$(dirname "$0")" && pwd)
revision=91a7111f4d2557fb9a7f92c8d194b979c158ba67
if [[ $# != 3 && $# != 4 ]]; then
    echo "Usage: $0 NEW_BUILD_DIR PINNED_RUNTIME RUSTMAGE_GIT [--prepare|--test|--attack-audit]" >&2
    exit 2
fi
case ${4:-} in
    ''|--prepare|--test|--attack-audit) ;;
    *) echo "Expected --prepare, --test or --attack-audit" >&2; exit 2 ;;
esac
runtime=$(realpath -e "$2")
git_repo=$(realpath -e "$3")
work=$(realpath -m "$1")
(
    cd "$runtime"
    sha256sum --check --status <<'PINS'
9f9dd28dd2cc64ad0f91e51e7268b2b51a444ee500a5a20cfeab88c4b696e99f  rustmage-source.patch
98380aaa10b31e7ef24043363c5ef9e4f621fdf82e5fa8e12c2903ee8f13c44e  libpatchwork_replay_converter.so
PINS
) || { echo "Runtime or codec differs from the archived v6 build" >&2; exit 1; }

overlay=$(sha256sum "$source_dir/engine.patch" | cut -d' ' -f1)
if [[ ! -e "$work" ]]; then
    mkdir -p "$work"
    git -C "$git_repo" archive "$revision" | tar -x -C "$work"
    (
        cd "$work"
        patch -s -p1 --fuzz=0 --forward < "$runtime/rustmage-source.patch"
        patch -s -p1 --fuzz=0 --forward < "$source_dir/engine.patch"
        printf '%s %s\n' "$revision" "$overlay" > .belief-search-build
    )
elif [[ ! -f "$work/.belief-search-build" || $(cat "$work/.belief-search-build") != "$revision $overlay" ]]; then
    echo "Choose a fresh path for this revision of the overlay" >&2
    exit 1
fi

cd "$work"
dest=belief-search/src
mkdir -p "$dest" belief-search/examples belief-search/configs
install_if_changed() {
    cmp -s "$1" "$2" || install -m 0644 "$1" "$2"
}
install_if_changed "$source_dir/Cargo.toml.in" belief-search/Cargo.toml
install_if_changed "$source_dir/Cargo.lock" belief-search/Cargo.lock
for name in low normal high max; do
    install_if_changed "$source_dir/configs/$name.json" "belief-search/configs/$name.json"
done
(cd belief-search/configs && sha256sum --strict --quiet -c "$source_dir/configs/effort-presets.sha256")
install_if_changed "$source_dir/examples/play_game.rs" belief-search/examples/play_game.rs
install_if_changed "$source_dir/examples/attack_audit.rs" belief-search/examples/attack_audit.rs
install_if_changed "$source_dir/examples/attack_report.rs" belief-search/examples/attack_report.rs
for file in "$source_dir"/src/*.rs; do install_if_changed "$file" "$dest/${file##*/}"; done
install_if_changed "$source_dir/engine_search_exile.rs" crates/engine/src/engine_search_exile.rs
install_if_changed "$source_dir/engine_hypothesis.rs" crates/engine/src/engine_hypothesis.rs
install_if_changed "$source_dir/ffi_search.rs" src/ffi_search.rs
(
    cd "$source_dir"
    sha256sum Cargo.toml.in Cargo.lock engine.patch engine_hypothesis.rs engine_search_exile.rs ffi_search.rs src/*.rs examples/*.rs configs/{low,normal,high,max}.json
    cd "$runtime"
    sha256sum rustmage-source.patch libpatchwork_replay_converter.so
) > .belief-search-hashes
install_if_changed .belief-search-hashes "$dest/sources.sha256"
if [[ ${4:-} == --prepare ]]; then
    echo "Prepared $work"
    exit 0
fi
# Keep the pinned dependency graph and the search crate in one guarded
# invocation. Unit separators preserve spaces in the runtime path.
export CARGO_ENCODED_RUSTFLAGS="-C"$'\x1f'"target-cpu=native"$'\x1f'"-L"$'\x1f'"native=$runtime"
if [[ ${4:-} == --attack-audit ]]; then
    export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export RUST_MIN_STACK=12582912
    audit_args=(--manifest-path belief-search/Cargo.toml --release --locked --offline --features attack-audit)
    python3 scripts/resource_guard.py -- cargo test "${audit_args[@]}" --lib --example attack_report -- --test-threads=1
    python3 scripts/resource_guard.py -- cargo build "${audit_args[@]}" --example attack_audit --example attack_report
    target=$(cd scripts && python3 -c 'from build_platform import cargo_environment; print(cargo_environment()["CARGO_TARGET_DIR"])')
    mkdir -p audit-dist
    install -m 0755 "$target/release/examples/attack_audit" "$target/release/examples/attack_report" audit-dist/
    install -m 0755 "$runtime/libpatchwork_replay_converter.so" audit-dist/
    cp "$dest/sources.sha256" audit-dist/
    (cd audit-dist && sha256sum attack_audit attack_report libpatchwork_replay_converter.so sources.sha256 > SHA256SUMS)
    exit 0
fi
if [[ ${4:-} == --test ]]; then
    export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export RUST_MIN_STACK=12582912
    exec python3 scripts/resource_guard.py -- cargo test --manifest-path belief-search/Cargo.toml \
        --release --locked --offline --lib -- --test-threads=1
fi
python3 scripts/resource_guard.py -- cargo build --manifest-path belief-search/Cargo.toml \
    --release --locked --offline --lib --bins --example play_game
target=$(cd scripts && python3 -c 'from build_platform import cargo_environment; print(cargo_environment()["CARGO_TARGET_DIR"])')
mkdir -p dist
install -m 0755 "$target/release/belief-search" dist/
install -m 0755 "$target/release/examples/play_game" dist/example-match
install -m 0755 "$runtime/libpatchwork_replay_converter.so" dist/
cp "$dest/sources.sha256" dist/
(cd dist && sha256sum belief-search example-match libpatchwork_replay_converter.so sources.sha256 > SHA256SUMS)
printf 'Run with LD_LIBRARY_PATH=%q %q help\n' "$work/dist" "$work/dist/belief-search"
