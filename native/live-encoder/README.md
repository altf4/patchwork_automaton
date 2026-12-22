# Hartford live encoder

This library builds sparse Hartford v4 model inputs for one live RustMage
decision. The Python controller passes the player's observation, legal actions
and normalized action features. The library returns owned numerical buffers
through the version 1 C ABI. Each model vocabulary has a separate context.

Build from the project root with `python3 scripts/build-live-encoder.py`.
The build uses RustMage's resource guard and an offline Cargo cache.
Set `RUSTMAGE_ROOT` if the engine checkout is outside `.local/rustmage`.

Game workers load the library from `.local/live-encoder-target/release`.
Set `PATCHWORK_NATIVE_ENCODER_LIBRARY` to use an explicit library path.
Use `PATCHWORK_NATIVE_ENCODER=verify` to check each decision against the Python
encoder or `PATCHWORK_NATIVE_ENCODER=python` to run the reference encoder alone.
