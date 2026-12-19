"""Train the Hartford identity actor from packed Arena decisions."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..neural.compact_identity import IdentityEncoder, VERSION
from .convert_arena import file_hash


def read_dataset(path, encoder):
    raw = path.read_bytes()
    dataset = json.loads(raw)
    if dataset.get("schema") != 1 or dataset.get("representation") != VERSION:
        raise ValueError("Expected an Arena dataset with the Hartford identity representation")
    expected = json.loads(json.dumps(encoder.manifest()))
    if dataset.get("encoder") != expected:
        raise ValueError("Dataset encoder does not match the learner")

    partitions = {"training": [], "validation": []}
    match_ids = {"training": set(), "validation": set()}
    root = path.parent.resolve()
    seen_paths = set()
    for row in dataset["shards"]:
        partition, samples, matches = row["partition"], row["samples"], row["match_ids"]
        directory = (root / row["path"]).resolve()
        if (partition not in partitions or type(samples) is not int or samples < 1
                or not isinstance(matches, list) or not matches
                or any(not isinstance(match, str) or not match for match in matches)
                or len(set(matches)) != len(matches)):
            raise ValueError(f"Invalid shard metadata for {directory}")
        if not directory.is_relative_to(root) or directory in seen_paths or not directory.is_dir():
            raise ValueError(f"Invalid or duplicate shard directory {directory}")
        seen_paths.add(directory)
        for name, info in row.get("files", {}).items():
            if Path(name).name != name or file_hash(directory / name) != info["sha256"]:
                raise ValueError(f"Packed shard checksum differs for {directory / name}")
        partitions[partition].append((directory, samples))
        match_ids[partition].update(matches)
    if not all(partitions.values()):
        raise ValueError("Training and validation each require at least one shard")
    if match_ids["training"] & match_ids["validation"]:
        raise ValueError("A match appears in both training and validation")
    return partitions, {key: len(value) for key, value in match_ids.items()}, sha256(raw).hexdigest()


def load_shard(directory, samples, example):
    paths = {path.stem: path for path in directory.glob("*.npy")}
    if paths.keys() != example.keys():
        raise ValueError(f"Packed array names do not match the Hartford schema in {directory}")
    arrays = {key: np.load(path, mmap_mode="r", allow_pickle=False) for key, path in paths.items()}
    for key, array in arrays.items():
        template = example[key]
        if (array.dtype != template.dtype or array.ndim != template.ndim
                or array.shape[1:] != template.shape[1:]):
            raise ValueError(f"Invalid shape or dtype for {key} in {directory}")

    split_ends = {
        "node": len(arrays["board"]), "action": len(arrays["roles"]),
        "edge": len(arrays["edges"]), "ref": len(arrays["refs"]),
        "identity": len(arrays["identity_ids"]),
        **{name: len(arrays[name + "_indices"]) for name in ("nodes", "local", "context")},
    }
    for name, end in split_ends.items():
        splits = arrays[name + "_splits"]
        if not len(splits) or splits[0] != 0 or splits[-1] != end or np.any(splits[1:] < splits[:-1]):
            raise ValueError(f"Invalid {name} offsets in {directory}")
    lengths = np.diff(arrays["action_splits"])
    labels = arrays["action"]
    if (len(lengths) != samples or len(labels) != samples
            or np.any(lengths < 2) or np.any(labels < 0) or np.any(labels >= lengths)
            or any(len(arrays[name + "_splits"]) != samples + 1
                   for name in ("node", "edge", "ref", "identity"))
            or any(len(arrays[key]) != samples for key in ("kind", "deck", "identity_context"))):
        raise ValueError(f"Invalid decision count or candidate labels in {directory}")
    return arrays


def fit(dataset_path, output, *, epochs, batch_size, learning_rate, seed, device):
    from ..neural.devices import assert_model_device, configure_runtime, device_scope

    if output.exists():
        raise FileExistsError(output)
    if (epochs < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0
            or not 0 <= seed < 2**32):
        raise ValueError("Expected positive epochs, batch size and learning rate, and a uint32 seed")
    encoder = IdentityEncoder()
    partitions, matches, dataset_sha256 = read_dataset(dataset_path, encoder)
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    configure_runtime(device, hide_gpu=device == "cpu")
    import keras
    import tensorflow as tf

    from ..neural.compact_identity_model import CompactIdentityActorCritic, TensorStore, example_store
    from ..neural.compact_standard_model import objective
    from ..neural.inference_processes import weights_digest
    from ..neural.standard_policy import StandardPolicy

    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    with device_scope(device):
        model = CompactIdentityActorCritic()
        model(model.example_inputs())
        assert_model_device(model, device)
        actor_before = weights_digest(model.actor.get_weights())
        critic_before = weights_digest(model.critic.get_weights())
        initial_weights = model.get_weights()
        optimizer = keras.optimizers.Adam(learning_rate)
        optimizer.build(model.actor.trainable_variables)
        example = example_store()
        batch_signature = [
            {key: tf.TensorSpec((None, *value.shape[1:]), tf.as_dtype(value.dtype))
             for key, value in example.items()},
            tf.TensorSpec((None,), tf.int32),
        ]

        @tf.function(input_signature=batch_signature)
        def evaluate(arrays, ids):
            batch = TensorStore.batch_data(arrays, ids)
            logits = tf.debugging.check_numerics(model.actor(batch, training=False), "Invalid logits")
            losses, hits, _ = objective(logits, batch)
            losses = tf.debugging.check_numerics(losses, "Invalid imitation loss")
            return losses, hits, tf.gather(arrays["kind"], ids)

        @tf.function(input_signature=batch_signature)
        def step(arrays, ids):
            batch = TensorStore.batch_data(arrays, ids)
            with tf.GradientTape() as tape:
                losses, _, _ = objective(model.actor(batch, training=True), batch)
                loss = tf.debugging.check_numerics(tf.reduce_mean(losses), "Invalid imitation loss")
            variables = model.actor.trainable_variables
            gradients = tape.gradient(loss, variables)
            if any(gradient is None for gradient in gradients):
                raise ValueError("An actor variable has no imitation gradient")
            norm = tf.debugging.check_numerics(tf.linalg.global_norm(gradients), "Invalid gradient norm")
            clipped, _ = tf.clip_by_global_norm(gradients, 1., use_norm=norm)
            optimizer.apply_gradients(zip(clipped, variables))
            return loss, norm

        def batches(shards, *, shuffle=False):
            order = rng.permutation(len(shards)) if shuffle else range(len(shards))
            for index in order:
                directory, samples = shards[index]
                store = TensorStore(load_shard(directory, samples, example))
                ids = rng.permutation(samples).astype(np.int32) if shuffle else np.arange(samples, dtype=np.int32)
                for start in range(0, samples, batch_size):
                    yield store.data, ids[start:start + batch_size]
                del store

        def measure(shards):
            samples, losses, hits = 0, 0., 0.
            by_kind = {}
            for arrays, ids in batches(shards):
                loss, correct, kinds = (value.numpy() for value in evaluate(arrays, ids))
                losses += float(loss.sum())
                hits += float(correct.sum())
                samples += len(ids)
                for kind in np.unique(kinds):
                    selected = kinds == kind
                    totals = by_kind.setdefault(encoder.actions[int(kind)], [0, 0., 0.])
                    totals[0] += int(selected.sum())
                    totals[1] += float(loss[selected].sum())
                    totals[2] += float(correct[selected].sum())
            return {"samples": samples, "cross_entropy": losses / samples, "top1_accuracy": hits / samples,
                    "by_action_kind": {kind: dict(samples=n, cross_entropy=loss/n, top1_accuracy=correct/n)
                                       for kind, (n, loss, correct) in sorted(by_kind.items())}}

        initial = {name: measure(shards) for name, shards in partitions.items()}
        print(json.dumps({"phase": "initial", "metrics": initial, "device": device}), flush=True)
        history = []
        gradient_max = 0.
        for epoch in range(1, epochs + 1):
            total_loss, total_samples, norm_sum, steps = 0., 0, 0., 0
            for arrays, ids in batches(partitions["training"], shuffle=True):
                loss, norm = step(arrays, ids)
                size = len(ids)
                total_loss += float(loss) * size
                total_samples += size
                norm_sum += float(norm)
                gradient_max = max(gradient_max, float(norm))
                steps += 1
            history.append({
                "epoch": epoch, "optimizer_steps": int(optimizer.iterations),
                "training_cross_entropy": total_loss / total_samples,
                "mean_gradient_norm": norm_sum / steps,
                "validation": measure(partitions["validation"]),
            })
            print(json.dumps({"phase": "epoch", **history[-1]}), flush=True)
        final = {"training": measure(partitions["training"]), "validation": history[-1]["validation"]}
        actor_after = weights_digest(model.actor.get_weights())
        critic_after = weights_digest(model.critic.get_weights())
        if actor_after == actor_before or gradient_max <= 0 or critic_after != critic_before:
            raise ValueError("The fit did not update exactly the actor")
        for variable in model.weights:
            tf.debugging.assert_all_finite(variable, "Invalid trained weight")

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".arena-imitation-") as directory:
            stage = Path(directory) / output.name
            stage.mkdir()
            target = stage / "policy.keras"
            StandardPolicy(model, encoder).save(target)
            restored = StandardPolicy.load(target, encoder=encoder)
            if (weights_digest(restored.model.actor.get_weights()) != actor_after
                    or weights_digest(restored.model.critic.get_weights()) != critic_after):
                raise ValueError("Reloaded policy weights differ from the fitted model")
            initial_target = stage / "initial.keras"
            model.set_weights(initial_weights)
            StandardPolicy(model, encoder).save(initial_target)
            if weights_digest(model.actor.get_weights()) != actor_before:
                raise ValueError("Initial policy snapshot changed")
            report = {
                "schema": 1, "dataset_sha256": dataset_sha256, "representation": VERSION,
                "encoder_fingerprint": encoder.manifest()["fingerprint"],
                "device": device, "seed": seed, "learning_rate": learning_rate, "batch_size": batch_size,
                "matches": matches, "initial": initial, "epochs": history, "final": final,
                "actor_before": actor_before, "actor_after": actor_after,
                "critic_before": critic_before, "critic_after": critic_after,
                "policy": target.name, "policy_sha256": sha256(target.read_bytes()).hexdigest(),
                "initial_policy": initial_target.name,
                "initial_policy_sha256": sha256(initial_target.read_bytes()).hexdigest(),
                "checkpoint_reload_verified": True,
            }
            (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Converter dataset.json")
    parser.add_argument("output", type=Path, help="New directory for the fitted policy and report")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    report = fit(
        args.dataset, args.output, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, seed=args.seed, device=args.device,
    )
    print(json.dumps({"output": str(args.output), "final": report["final"]}, indent=2))


if __name__ == "__main__":
    main()
