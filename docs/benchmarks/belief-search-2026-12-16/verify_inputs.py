"""Read-only compatibility check for the proposed search. Requires NumPy and the frozen artifacts."""

import argparse
import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    actual = digest(path)
    if expected != actual:
        raise ValueError(f"Unexpected SHA-256 for {path} ({actual})")
    return actual


def check_inputs(runtime, belief, actor):
    """Check the original artifacts before loading a binding or building simulated games."""
    pin = json.loads((runtime / "runtime-pin.json").read_text())
    if (pin["revision"], pin["schema"]) != ("91a7111f4d2557fb9a7f92c8d194b979c158ba67", 227):
        raise ValueError("Expected schema 227 and the frozen gameplay revision")
    files = {
        "rustmage-source.patch": "9f9dd28dd2cc64ad0f91e51e7268b2b51a444ee500a5a20cfeab88c4b696e99f",
        "librustmage.so": "0821a3d90128ed02dacc456106da57bab60758075dcbe0fbb451416df3573f07",
        "libpatchwork_replay_converter.so": "98380aaa10b31e7ef24043363c5ef9e4f621fdf82e5fa8e12c2903ee8f13c44e",
        "python/rustmage.py": "b9fdb2ad4515ca74734d05f1ba697ad9ebaf7ffea7ff277bee9fe898976a2178",
        "data/observation-schema.txt": "b56797986dcb891ef0072c12ebc457b38e63b1e6d61be1547b04b88431df9465",
        "data/catalogue-identities.json": "7e1feba52a8579f039ae1f129c3f8b590d8d922a989b3c44b19ad7aeae671a05",
    }
    for name, expected in files.items():
        verify(runtime / name, expected)
    manifest = actor.with_suffix(".manifest.json")
    files["actor"] = verify(
        actor, "5bcd7f66ae653503da4b3f890c79ebdb4c527d91dee9f6d0c99d1800f449fede"
    )
    files["actor_manifest"] = verify(
        manifest, "74ba1b24e9e61ffaea1c13b6792a2e299d6d489284a01499a36e0d7e1cc1b999"
    )
    files["vocab"] = verify(
        belief / "vocab.json", "0060f6957abbd9016184f72be20c6f8cc0744f06b28f8d562240462e4709420e"
    )
    files["bank"] = verify(
        belief / "lists/bank.npz",
        "caf62db294fcd1e634f3e3a3fbb95cfb432075509a9c3299fdf3637201e2d159",
    )
    files["bundle"] = verify(
        belief / "joint-belief.tar.gz",
        "d1cb783acd30600a50a670da63990490e60dd148fbcf201cfa07c0a343f73457",
    )
    # The live probe imports the extracted model and code from the retained projects.
    checked = 0
    with tarfile.open(belief / "joint-belief.tar.gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = Path(member.name).relative_to("joint-belief")
            if name.parts[0] in {
                "src",
                "fit",
                "lists",
                "vocab.json",
                "traits.npy",
                "calibration.json",
            }:
                verify(
                    belief / name, hashlib.sha256(archive.extractfile(member).read()).hexdigest()
                )
                checked += 1
    project = actor.resolve().parents[2]
    protocol = project / "head-to-head/protocol.json"
    files["playback_protocol"] = verify(
        protocol, "fdda314b9134459f42a3bb3580b74c12b4191ee8e638049bc6087e731a16921d"
    )
    modules = 0
    for name, expected in json.loads(protocol.read_text())["source"].items():
        if name.endswith(".py"):
            verify(project / "match-v6" / name, expected)
            modules += 1
    return dict(
        belief_files_verified=checked,
        playback_modules_verified=modules,
        engine=pin["revision"],
        schema=pin["schema"],
        sha256=files,
        encoder=json.loads(manifest.read_text())["fingerprint"],
    )


def check_decks(runtime, belief):
    spec = importlib.util.spec_from_file_location("rustmage", runtime / "python/rustmage.py")
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    names = json.loads((belief / "vocab.json").read_text())["names"]
    with np.load(belief / "lists/bank.npz", allow_pickle=False) as bank:
        decks = bank["decks"]
    lengths = decks[:, :, 1].sum(axis=1)
    used = set(decks[:, :, 0][decks[:, :, 1] > 0].tolist())
    if min(used) < 4 or max(used) >= len(names):
        raise ValueError("Unresolved card ID in catalogue")
    # Pass whole mains to RustMage, so copy limits, card support and format legality are tested.
    # No play or hidden-state import happens here.
    for offset in range(0, len(decks), 2):
        pair = [
            [names[i] for i, n in row if n for _ in range(n)]
            for row in decks[offset : offset + 2].tolist()
        ]
        if len(pair) == 1:
            pair.append(["Plains"] * 60)
        try:
            with rm.Game(
                pair,
                seed=42,
                deck_rules="Standard",
                proposal_affordability=True,
                library=str(runtime / "librustmage.so"),
            ):
                pass
        except rm.EngineError as exc:
            raise ValueError(f"Rejected catalogue pair at row {offset}") from exc
    return dict(
        accepted=len(decks),
        unique_card_names=len({names[i] for i in used}),
        min_size=int(lengths.min()),
        max_size=int(lengths.max()),
        over_60=int((lengths > 60).sum()),
        seed=42,
        deck_rules="Standard",
        proposal_affordability=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runtime", type=Path, required=True)
    cli.add_argument("--belief", type=Path, required=True)
    cli.add_argument("--actor", type=Path, required=True)
    args = cli.parse_args()
    result = check_inputs(args.runtime, args.belief, args.actor)
    result["catalogue"] = check_decks(args.runtime, args.belief)
    print(json.dumps(result, sort_keys=True, indent=2))
