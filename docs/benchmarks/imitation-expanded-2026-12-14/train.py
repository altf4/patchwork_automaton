"""Train the repacked 150,047 captures using the archived seed-42 imitation recipe.

Start or resume with bash train.sh. The November trainer loads the encoder from
the verified dataset manifest and initializes the enlarged embedding tables.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import tempfile
import shutil


BENCH = Path("/home/altf4/benchmarks")
REFERENCE = BENCH / "arena-imitation-pr688-fresh-20261123"
ROOT = Path(__file__).resolve().parent
SEED_DIR = ROOT / "seeds/42"
VOCAB = ROOT.parent
PREVIOUS = VOCAB.parent
ENCODER_SHA = "ac9b338f7db9576f11283f6c7eb60bb7b376e6a2618754e6e7495b8b5008269c"
FINGERPRINT = "e045ce35ae41651784e1b104fdcdafd42b880d94a6d204e9a804f5a3edf464de"
PRIOR_PROTOCOL_SHA = "2bd0919bf47e4d6acb966d734d6ce63653208fe8c307de62933ddbe494208bbd"
BASELINE_SHA = "8eb60c734b9a9a743862d93b18e57053573f2402562ec301bb7238afae3f7971"
PROJECT_INDEX_SHA = "f329e12fb1898cc72be21f5e975d3cdc96e521e43a7478ff7ccb25c635b04597"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write(name, value):
    target = ROOT / name
    temporary = target.with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(target)


PATCH_SHA = "0c06d51ec2089ef5bb1f825190995bc544a6cec6513744c23de017cb4140e5b3"
MAP_SHA = "ff72c645747b199fa147d5f3b7288f84ff703de0585a78dc5cd1222fecc8db73"
TRAITS_SHA = "d1afeb3931d07f247231ca2a035a99c0119c8908f003c94393b25a86a1b8c5b1"
CORRECTED_SHA = "a6ded27e1c0e9a4085daa8ac69783c96a10c0a66407d6e20b441c525cae3883f"

def check_project():
    original = REFERENCE / "project"
    project = ROOT / ("train-v6-" + PATCH_SHA[:10])
    index = REFERENCE / "project-files.json"
    check(digest(index) == PROJECT_INDEX_SHA, "Reference source index changed")
    check(digest(ROOT / "v6.patch") == PATCH_SHA, "Feature patch changed")
    files = read(index)
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        scratch = Path(temp)
        for name, checksum in files.items():
            check(digest(original / name) == checksum, f"Reference source changed: {name}")
            (scratch / name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(original / name, scratch / name)
        subprocess.run(["patch","--batch","--fuzz=0","-s","-p1","-i",str(ROOT / "v6.patch")],
                       cwd=scratch,check=True)
        for name in files:
            check(digest(project / name) == digest(scratch / name), f"Unexpected trainer change: {name}")
        extras = [f for f in project.rglob("*.py") if str(f.relative_to(project)) not in files]
        check(not extras, f"Extra modules: {extras}")
    return project

def train(dataset_path, expected_captures):
    project = check_project()
    reference = read(REFERENCE / "protocol.json")
    old = read(REFERENCE / "seeds/42/result.json")
    baseline = REFERENCE / "seeds/42/best.keras"
    check(digest(baseline) == old["best_checkpoint_sha256"] == BASELINE_SHA, "Baseline mismatch")
    dataset_sha = digest(dataset_path)
    readiness_path = dataset_path.with_name("training-readiness.json")
    readiness = read(readiness_path)
    coverage = readiness["coverage"]
    previous_path = PREVIOUS / "training-protocol.json"
    check(digest(previous_path) == PRIOR_PROTOCOL_SHA, "Prior expanded training recipe changed")
    previous = read(previous_path)
    audit = read(ROOT / "repack-audit.json")
    corrected = VOCAB / "full/training-protocol.json"
    check(digest(corrected) == CORRECTED_SHA, "Earlier vocabulary refresh protocol changed")
    prior = read(corrected)
    check(coverage == prior["coverage"] and coverage["captures"] == expected_captures
          and audit["success"] and audit["dataset_sha256"] == dataset_sha
          and readiness["evidence_sha256"]["dataset_audit"] == digest(ROOT/"audit/evidence/full-corpus-audit.json"),
          "Coverage or full audit evidence mismatch")
    data = read(dataset_path)
    proof = read(VOCAB / "coverage.json")
    cfg = ROOT / "input/encoder.json"
    refreshed = read(ROOT / "refreshed.json")
    check(digest(cfg) == ENCODER_SHA == refreshed["config_sha256"] == data["producer"]["encoder_config_sha256"]
          and digest(ROOT / "rustmage-card-traits.json") == TRAITS_SHA
          and refreshed["traits"] == data["encoder"]["base"]["card_traits"]
          and refreshed["traits"]["rustmage_revision"] == proof["rustmage_source"]
          and refreshed["original_fingerprint"] == prior["encoder_fingerprint"]
          and refreshed["checked_names"] == 5084, "Refreshed feature inputs changed")
    expected = read(cfg)["encoder"]
    base = read(PREVIOUS / "seeds/42/best.manifest.json")
    check(reference["encoder_fingerprint"] == base["fingerprint"] == proof["old_fingerprint"]
          and expected["cards"] == base["cards"] + proof["additions"]
          and len(expected["cards"]) == len(set(expected["cards"])) == proof["new_size"] == 18263,
          "Encoder changed the existing identity table or lost additions")
    check(readiness["success"] and readiness["dataset_sha256"] == dataset_sha
          and readiness["encoder_fingerprint"] == expected["fingerprint"] == refreshed["fingerprint"] == FINGERPRINT
          and data["encoder"] == expected and readiness["runtime"] == reference["offline_feature_runtime"]
          and readiness["converter_sha256"] == data["producer"]["binary_sha256"]
          and data["source_card_map_sha256"] == digest(ROOT / "input/native/arena-card-map.json.gz") == MAP_SHA,
          "Training receipt or repacked feature contract mismatch")
    del data
    runtime = Path(reference["live_runtime_path"])
    encoder = Path(read(BENCH / "native-optional-rollback-guard-20261123/protocol.json")["encoder"])
    check(digest(encoder) == reference["encoder_library_sha256"], "Reference encoder changed")
    env = dict(os.environ, PYTHONPATH=f"{project}/src:{project}", PYTHONDONTWRITEBYTECODE="1",
               KERAS_BACKEND="tensorflow", CUDA_VISIBLE_DEVICES="0", TF_CPP_MIN_LOG_LEVEL="3",
               TF_ENABLE_ONEDNN_OPTS="0", TF_NUM_INTEROP_THREADS="2", TF_NUM_INTRAOP_THREADS="2",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1",
               RUSTMAGE_ROOT=str(runtime), RUSTMAGE_LIBRARY=str(runtime / "librustmage.so"),
               PATCHWORK_RUSTMAGE_RUNTIME_REVISION=reference["live_runtime"]["revision"],
               PATCHWORK_NATIVE_ENCODER_LIBRARY=str(encoder), PATCHWORK_NATIVE_ENCODER="rust",
               PATCHWORK_OBSERVATION_PIPELINE="python", PATCHWORK_STANDARD_PLAYBACK="python",
               PATCHWORK_ARENA_POLL_INFERENCE="1", PATCHWORK_ROLLOUT_STORAGE="pickle",
               PATCHWORK_PAYMENT_MENU_ARM="native", AUTOTAP_ARM="on")
    env["PATCHWORK_CARD_TRAITS"] = str(ROOT / "rustmage-card-traits.json")
    env.pop("AUTOTAP_SCHEDULE_FILE", None)
    command = [str(BENCH / "mtgo-cpu-gpu-20261024/venv/bin/python"), "-u", "-m",
               "patchwork_automaton.replay.train_hartford_native", str(dataset_path), str(SEED_DIR),
               "--seed", "42", "--epochs", "10", "--patience", "3", "--batch-size", "256",
               "--learning-rate", "0.0003", "--device", "gpu", "--reserve-gib", "100"]
    check(previous["command"][:4] == command[:4] and previous["command"][6:] == command[6:]
          and previous["training"] == {**old["protocol"], "dataset_sha256": previous["dataset_sha256"]}
          and old["protocol"]["initialization"] == "fresh_random", "Imitation recipe differs")
    protocol = dict(previous_protocol_sha256=PRIOR_PROTOCOL_SHA, pre_refresh_protocol_sha256=CORRECTED_SHA,
                    feature_patch_sha256=PATCH_SHA, traits_sha256=TRAITS_SHA, traits=refreshed["traits"],
                    repack_audit_sha256=digest(ROOT / "repack-audit.json"), rustmage_catalogue=proof["rustmage_source"],
                    card_identities=proof["new_size"], added_identities=proof["added_names"],
                    previous_encoder_fingerprint=proof["old_fingerprint"], encoder_config_sha256=ENCODER_SHA,
                    arena_map_sha256=MAP_SHA, converter_sha256=readiness["converter_sha256"],
                    dataset=str(dataset_path), dataset_sha256=dataset_sha, coverage=coverage,
                    readiness_sha256=digest(readiness_path), encoder_fingerprint=readiness["encoder_fingerprint"],
                    baseline=str(baseline), baseline_sha256=BASELINE_SHA, reference_project=str(project),
                    project_index_sha256=PROJECT_INDEX_SHA, command=command,
                    training={**old["protocol"], "dataset_sha256": dataset_sha})
    path = ROOT / "training-protocol.json"
    if path.exists():
        check(read(path) == protocol, "Run directory contains a different experiment")
    else:
        write(path.name, protocol)
    with (ROOT / "training.log").open("a") as log:
        subprocess.run(command, cwd=project, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)

    result_path = SEED_DIR / "result.json"
    result = read(result_path)
    best = SEED_DIR / "best.keras"
    best_sha = digest(best)
    check(result["protocol"] == protocol["training"], "Trainer settings differ from the matched recipe")
    check(result["initial_checkpoint_sha256"] == digest(SEED_DIR / "initial.keras") and
          result["best_checkpoint_sha256"] == best_sha and result["critic_unchanged"] and
          result["best_actor_sha256"] != result["actor_initial"], "Trained checkpoint verification failed")
    check(read(best.with_suffix(".manifest.json")) == expected,
          "Trained policy has a different feature contract")
    epochs = result["epochs"]
    check(all(e["samples"] == coverage["training"] and e["validation"]["samples"] == coverage["validation"]
              for e in epochs), "Epoch coverage differs from dataset")
    selected = next(e for e in epochs if e["epoch"] == result["best_epoch"])
    check(selected["validation"]["cross_entropy"] == result["best_validation_cross_entropy"] ==
          min(e["validation"]["cross_entropy"] for e in epochs), "Selected epoch differs from validation results")
    summary = dict(success=True, encoder_fingerprint=FINGERPRINT, card_identities=proof["new_size"],
                   parameters=result["parameters"], initialization=protocol["training"]["initialization"],
                   coverage=coverage, dataset_sha256=dataset_sha, baseline_sha256=BASELINE_SHA,
                   best_checkpoint=str(best), best_checkpoint_sha256=best_sha, best_epoch=selected["epoch"],
                   epochs_completed=len(epochs), stop_reason=result["stop_reason"],
                   best_validation={k: v for k, v in selected["validation"].items() if k != "by_response_family"},
                   initial_actor_matches_baseline=result["actor_initial"] == old["actor_initial"],
                   initial_critic_matches_baseline=result["critic_initial"] == old["critic_initial"],
                   training_seconds=result["seconds"], training_result_sha256=digest(result_path),
                   training_protocol_sha256=digest(path), finished=time.time())
    write("training-completion.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--expected-captures", type=int, default=150047)
    args = parser.parse_args()
    with (ROOT / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.dataset.resolve(), args.expected_captures)
