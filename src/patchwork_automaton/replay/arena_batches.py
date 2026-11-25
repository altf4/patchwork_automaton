"""Causal imitation-learning batches from complete native Arena NumPy records.

This module imposes no model width, fixed sequence length, action vocabulary,
card whitelist, or gameplay eligibility rule. The learner must use causal
attention when consuming the concatenated teacher-forcing sequence.
"""

import numpy as np

from .arena_numpy import FLAGS


def teacher_forcing_batch(dataset, arrays, indices):
    """Pad complete records and supervise only recorded response tokens + EOS.

Undecodable source messages remain rows, with zero loss weight because their
response is genuinely missing. Partial states and every parsed response family
remain supervised. Post-response rejection/rewind flags are never input features.
    """
    indices = [int(index) for index in indices]
    examples = []
    for index in indices:
        index = int(index)
        context, response = dataset.sample(arrays, index)
        sequence = np.concatenate((context, response))
        observed = bool(int(arrays["rows"][index]["flags"]) & FLAGS["has_response"])
        loss = np.zeros(len(sequence) - 1, dtype=np.float32)
        if observed:
            loss[len(context) - 1:] = 1
        examples.append((sequence[:-1], sequence[1:], loss))
    if not examples:
        raise ValueError("An imitation batch requires at least one record")
    width = max(len(example[0]) for example in examples)
    inputs = np.zeros((len(examples), width), dtype=np.int32)
    targets = np.zeros_like(inputs)
    loss_mask = np.zeros(inputs.shape, dtype=np.float32)
    attention_mask = np.zeros(inputs.shape, dtype=bool)
    for row, (tokens, labels, loss) in enumerate(examples):
        length = len(tokens)
        inputs[row, :length] = tokens
        targets[row, :length] = labels
        loss_mask[row, :length] = loss
        attention_mask[row, :length] = True
    return dict(input_ids=inputs, labels=targets, loss_mask=loss_mask,
                attention_mask=attention_mask, row_indices=np.asarray(indices, dtype=np.int64))
