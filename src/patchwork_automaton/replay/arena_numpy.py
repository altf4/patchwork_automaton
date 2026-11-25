"""Lossless, memory-mapped NumPy storage for native Arena decision trees.

JSON lexical tokens are dictionary encoded, not parsed into simulator features.
All array dimensions are ragged and independent of model widths/layer counts.
Token 0 is padding, 1 is a section separator, 2 BOS and 3 EOS. Other tokens are
complete JSON lexical units. Decoding preserves every stored JSON value.
"""

from array import array
import gzip
import json
from pathlib import Path
import re

import numpy as np


VERSION = "arena-native-numpy-v1"
RESERVED = ("<pad>", "<sep>", "<bos>", "<eos>")
TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null|[{}\[\]:,]')
STREAMS = ("observations", "prompts", "responses")
FLAGS = {"state_complete": 1, "recording_seat_known": 2, "state_id_matches": 4,
         "prompt_present": 8, "has_response": 16, "administrative": 32,
         "server_rejected": 64, "server_rewound": 128}
ROW_DTYPE = np.dtype([
    ("capture", "<u4"), ("index", "<u4"), ("block", "<u4"),
    ("observation", "<u4"), ("prompt", "<i8"), ("previous", "<i8"),
    ("game", "<i4"), ("seat", "i1"), ("state", "<i8"),
    ("partition", "u1"), ("flags", "<u2"), ("kind", "<u4"),
])


class Vocabulary:
    def __init__(self, values=RESERVED):
        self.values = list(values)
        self.lookup = {value: index for index, value in enumerate(self.values)}
        if tuple(self.values[:4]) != RESERVED or len(self.values) != len(self.lookup):
            raise ValueError("Invalid native Arena vocabulary")

    def intern(self, token):
        index = self.lookup.get(token)
        if index is None:
            index = len(self.values)
            self.lookup[token] = index
            self.values.append(token)
        return index

    def encode(self, value):
        serialized = json.dumps(value, ensure_ascii=True, separators=(",", ":"),
                                sort_keys=True, allow_nan=False)
        tokens = TOKEN.findall(serialized)
        if sum(map(len, tokens)) != len(serialized):
            raise ValueError("JSON tokenizer did not consume the complete value")
        return np.fromiter((self.intern(token) for token in tokens), dtype=np.uint32, count=len(tokens))

    def decode(self, tokens):
        return json.loads("".join(self.values[int(token)] for token in tokens))


def encode_capture(document, split_for):
    vocabulary = Vocabulary()
    arrays = {}
    for name in STREAMS:
        values = document[name] if name != "responses" else [r["response"] for r in document[name]]
        tokens, offsets = array("I"), [0]
        for value in values:
            tokens.extend(vocabulary.encode(value))
            offsets.append(len(tokens))
        arrays[name] = np.asarray(tokens, dtype=np.uint32)
        arrays[name + "_offsets"] = np.asarray(offsets, dtype=np.uint64)
    rows = np.zeros(len(document["responses"]), dtype=ROW_DTYPE)
    for index, row in enumerate(document["responses"]):
        flags = sum(bit for name, bit in FLAGS.items() if row.get(name, row["quality"].get(name, False)))
        rows[index] = (0, row["index"], row["block_index"], row["observation"],
                       -1 if row["prompt"] is None else row["prompt"],
                       -1 if row["previous"] is None else row["previous"],
                       -1 if row["game_number"] is None else row["game_number"],
                       0 if row["seat"] is None else row["seat"],
                       -1 if row["game_state_id"] is None else row["game_state_id"],
                       split_for(row["match_id"]), flags,
                       vocabulary.intern(json.dumps(row["response_type"])))
    arrays["rows"] = rows
    return vocabulary.values, arrays


def concatenate(parts):
    """Concatenate complete captures, preserving within-capture causal pointers."""
    output = {}
    for name in STREAMS:
        output[name] = np.concatenate([part[name] for part in parts])
        offsets, base = [0], 0
        for part in parts:
            offsets.extend((part[name + "_offsets"][1:] + base).tolist())
            base += len(part[name])
        output[name + "_offsets"] = np.asarray(offsets, dtype=np.uint64)
    rows, observation_base, prompt_base, response_base = [], 0, 0, 0
    for part in parts:
        current = part["rows"].copy()
        current["observation"] += observation_base
        current["prompt"][current["prompt"] >= 0] += prompt_base
        current["previous"][current["previous"] >= 0] += response_base
        rows.append(current)
        observation_base += len(part["observations_offsets"]) - 1
        prompt_base += len(part["prompts_offsets"]) - 1
        response_base += len(current)
    output["rows"] = np.concatenate(rows)
    return output


def compact_tokens(arrays, vocabulary_size):
    """Use uint16 shard-local token IDs when possible, without a vocabulary cap."""
    present = np.zeros(vocabulary_size, dtype=bool)
    present[:4] = True
    for name in STREAMS:
        present[arrays[name]] = True
    global_ids = np.flatnonzero(present).astype(np.uint32)
    dtype = np.uint16 if len(global_ids) <= 65536 else np.uint32
    mapping = np.zeros(vocabulary_size, dtype=dtype)
    mapping[global_ids] = np.arange(len(global_ids), dtype=dtype)
    result = dict(arrays, global_token_ids=global_ids)
    for name in STREAMS:
        result[name] = mapping[arrays[name]]
    return result


def validate(arrays, vocabulary_size=None):
    rows = arrays["rows"]
    if rows.dtype != ROW_DTYPE:
        raise ValueError("Invalid native Arena row dtype")
    for name in STREAMS:
        tokens, offsets = arrays[name], arrays[name + "_offsets"]
        if (tokens.dtype not in (np.uint16, np.uint32) or offsets.dtype != np.uint64 or not len(offsets)
                or offsets[0] != 0 or offsets[-1] != len(tokens)
                or np.any(offsets[1:] <= offsets[:-1])):
            raise ValueError(f"Invalid native Arena {name} offsets")
        size = len(arrays["global_token_ids"]) if "global_token_ids" in arrays else vocabulary_size
        if len(tokens) and (np.min(tokens) < 4 or size is not None and np.max(tokens) >= size):
            raise ValueError(f"Invalid native Arena {name} token")
    if "global_token_ids" in arrays:
        ids = arrays["global_token_ids"]
        if (ids.dtype != np.uint32 or ids[:4].tolist() != [0, 1, 2, 3]
                or np.any(ids[1:] <= ids[:-1]) or vocabulary_size is not None and ids[-1] >= vocabulary_size):
            raise ValueError("Invalid shard-local vocabulary")
    if len(arrays["responses_offsets"]) != len(rows) + 1:
        raise ValueError("Response count differs from row count")
    if (np.any(rows["observation"] >= len(arrays["observations_offsets"]) - 1)
            or np.any(rows["prompt"] < -1) or np.any(rows["prompt"] >= len(arrays["prompts_offsets"]) - 1)
            or np.any(rows["previous"] < -1) or np.any(rows["previous"] >= np.arange(len(rows)))
            or np.any(rows["partition"] > 1)):
        raise ValueError("Invalid native Arena row references")
    previous = rows["previous"]
    linked = previous >= 0
    if np.any(rows["capture"][linked] != rows["capture"][previous[linked]]):
        raise ValueError("A causal link crosses captures")


class Dataset:
    """Memory-map shards and expose complete conditioning and target token arrays."""
    def __init__(self, manifest):
        self.path = Path(manifest)
        self.root = self.path.parent
        self.manifest = json.loads(self.path.read_bytes())
        if self.manifest.get("representation") != VERSION:
            raise ValueError("Expected the native Arena NumPy representation")
        with gzip.open(self.root / self.manifest["vocabulary"]["path"], "rt") as stream:
            self.vocabulary = Vocabulary(json.load(stream))

    def shard(self, entry):
        path = self.root / entry["path"]
        result = {name: np.load(path / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                  for name in (*STREAMS, *(name + "_offsets" for name in STREAMS), "rows")}
        if (path / "global_token_ids.npy").exists():
            result["global_token_ids"] = np.load(path / "global_token_ids.npy", mmap_mode="r", allow_pickle=False)
        validate(result, len(self.vocabulary.values))
        return result

    @staticmethod
    def tokens(arrays, name, index):
        offsets = arrays[name + "_offsets"]
        tokens = arrays[name][int(offsets[index]):int(offsets[index + 1])]
        return arrays["global_token_ids"][tokens] if "global_token_ids" in arrays else tokens

    def sample(self, arrays, index, *, decode=False):
        row = arrays["rows"][index]
        observation = self.tokens(arrays, "observations", int(row["observation"]))
        prompt = (self.tokens(arrays, "prompts", int(row["prompt"]))
                  if row["prompt"] >= 0 else np.empty(0, dtype=np.uint32))
        response = self.tokens(arrays, "responses", index)
        if decode:
            return dict(observation=self.vocabulary.decode(observation),
                        prompt=self.vocabulary.decode(prompt) if len(prompt) else None,
                        response=self.vocabulary.decode(response),
                        flags={key: bool(int(row["flags"]) & bit) for key, bit in FLAGS.items()})
        # No sequence truncation or fixed candidate cap in the data loader.
        context = np.concatenate((np.array([2], np.uint32), observation, [1], prompt, [1])).astype(np.uint32)
        target = np.concatenate((response, np.array([3], np.uint32)))
        return context, target
