"""Immutable inputs shared by admission and independent result verification."""

import hashlib
import json
from pathlib import Path


PLAN = Path(__file__).resolve().parent
FULL = PLAN.parent
RUN = FULL.parent
EXPANDED = RUN.parent / "expanded-pool"
ORIGINAL = EXPANDED / "games-32"
ENGINE = FULL / "match-v6"
SOURCE = ENGINE / ".match-source.json"
PROBE = FULL / "mixed/probe.py"
BASELINE = Path.home() / "benchmarks/base-models/hartford-imitation-pr688-2026-11-23/policy.keras"
BASELINE_SHA = "8eb60c734b9a9a743862d93b18e57053573f2402562ec301bb7238afae3f7971"
REFERENCE_PROTOCOL = "23b931b47f625308420f6aa847b806f2b04c6b3047a191118812327a944ba925"
REFERENCE_SCHEDULE = "b4958a0d420a3c2c97346493bc5ed9d19b89d9f446d38e922e4e6baef273a28b"
REFERENCE_SUMMARY = "42b10fa559d4b402edb3fb363e1f73546f7b36e8857c609fa8ce76c87b276166"
OLD_FP = "39fa9c6a597eba1c7fd862056541305ad64e4258790d1dc106b457fef3e73499"
NEW_FP = "e045ce35ae41651784e1b104fdcdafd42b880d94a6d204e9a804f5a3edf464de"
OLD_CONFIG = RUN.parent / "converter/encoder.json"
NEW_CONFIG = FULL / "input/encoder.json"
OLD_CONFIG_SHA = "2c719a0545adca85788d72795ecf1ab3fc5e2a414e24650e21e6dce8680fcf55"
NEW_CONFIG_SHA = "ac9b338f7db9576f11283f6c7eb60bb7b376e6a2618754e6e7495b8b5008269c"
PINS = {
    SOURCE: "dedcce978dcff1094df21c1c329aad3aa725561fe9616073e59093c42372f8ca",
    PROBE: "992f604702bac32c746039df7679d78709177bc94a2ba008c35f4c975e810c29",
    OLD_CONFIG: OLD_CONFIG_SHA,
    NEW_CONFIG: NEW_CONFIG_SHA,
    FULL / "rustmage-card-traits.json": "d1afeb3931d07f247231ca2a035a99c0119c8908f003c94393b25a86a1b8c5b1",
    RUN / "coverage.json": "62591a31d9403ec6897091e6f6f2b5cf7bdbefe7be95f845df3f93900294f722",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def hashed(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def check_inputs(previous, source):
    """Only the pinned routing adapter can differ from the earlier match project."""
    for path, expected in PINS.items():
        require(sha(path) == expected, f"Mixed-encoder input changed at {path}")
    require(source == read(SOURCE), "Match source differs from the admitted adapter")
    diff = {k: digest for k, digest in source.items() if previous["source"].get(k) != digest}
    expected_changes = {
        "src/patchwork_automaton/neural/card_traits.py",
        "src/patchwork_automaton/neural/compact_identity.py",
        "src/patchwork_automaton/neural/identity_features.py",
        "src/patchwork_automaton/neural/rustmage_features.py",
        "src/patchwork_automaton/replay/converter_config.py",
        "src/patchwork_automaton/replay/hartford_native_features.py",
        "src/patchwork_automaton/replay/mixed_traits.py",
    }
    require(previous["source"].keys() <= source.keys() and diff.keys() == expected_changes,
            "Unexpected match-source layout")
    return dict(changes=diff, source_sha256=PINS[SOURCE], probe_sha256=PINS[PROBE],
                baseline_config_sha256=OLD_CONFIG_SHA, candidate_config_sha256=NEW_CONFIG_SHA,
                eval_script_sha256={name: sha(PLAN / name)
                                    for name in ("evaluate.py", "panel_contract.py", "verify.py", "run.sh")})


def check_manifests(candidate):
    """The weights and live Rust context must agree on the whole feature specification."""
    old, new = read(OLD_CONFIG)["encoder"], read(NEW_CONFIG)["encoder"]
    for path, manifest, fingerprint in ((BASELINE, old, OLD_FP), (candidate, new, NEW_FP)):
        if path is not None:
            require(read(path.with_suffix(".manifest.json")) == manifest,
                    f"Saved model manifest differs from the pinned encoder for {path}")
        require(manifest["fingerprint"] == fingerprint, "Encoder fingerprint changed")
    a, b = [x["base"]["card_traits"] for x in (old, new)]
    require(a["trait_width"] == b["trait_width"] == 252 and
            a["feature_names_sha256"] == b["feature_names_sha256"] and
            a["traits_sha256"] != b["traits_sha256"], "Expected two distinct trait snapshots")
    first, second = old["cards"], new["cards"]
    require(len(first) == 17976 and len(second) == len(set(second)) == 18263 and
            second == first + read(RUN / "coverage.json")["additions"], "Card identities or order changed")
    return old, new, dict(baseline=OLD_FP, candidate=NEW_FP, baseline_cards=len(first),
                          candidate_cards=len(second), shared_prefix=len(first),
                          new_identities=len(second)-len(first), baseline_traits=a, candidate_traits=b)


def check_probe(live, runtime):
    require(live["baseline"] == OLD_FP and live["candidate"] == NEW_FP
            and live["baseline_config_sha256"] == OLD_CONFIG_SHA
            and live["candidate_config_sha256"] == NEW_CONFIG_SHA
            and live["encoder_library_sha256"] == runtime["encoder_library_sha256"]
            and live["baseline_cards"] == 17976 and live["candidate_cards"] == 18263
            and live["visible_names"] == 5084 and live["verified_names_per_model"] >= 18263
            and live["hidden_per_model"] > 0 and live["distinct_contexts"]
            and live["encodings_match"] and live["direct"],
            "Missing evidence of distinct frozen and refreshed live features")
