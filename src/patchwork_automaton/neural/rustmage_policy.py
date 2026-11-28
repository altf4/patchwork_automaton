"""RustMage actor-critic policy; all non-forced choices are neural."""
from .compact_dispatch import is_compact,codec,neural,DECKLIST

import json
from pathlib import Path

import keras
import numpy as np

from ..errors import StaleDecision
from .features import collate
from .policy import NeuralPolicy, ActionRecord, Selection
from .rustmage_features import RustMageEncoder, expand_options
from .training import Sample


class RustMagePolicy(NeuralPolicy):
    def __init__(self, model, encoder=None, *, seed=0, temperature=1., batcher=None,
                 version=0, sink=None, greedy=False):
        super().__init__(model, encoder or RustMageEncoder(), seed=seed, temperature=temperature)
        if model.feature_spec != self.encoder.feature_spec:
            raise ValueError('Model feature schema does not match RustMage')
        self.batcher, self.version, self.sink, self.greedy = batcher, version, sink, greedy
        from .native_pipeline import enabled, NativeHistory
        if enabled(): self.history = NativeHistory(self.encoder.registry)

    def observe(self,observation):
        if is_compact(self.model):return
        super().observe(observation)

    def act(self, obs):
        if obs.backend != 'rustmage' or obs.decision is None:
            raise ValueError('RustMage decision required')
        token = obs.decision.token
        key = (token.session, token.game, token.actor)
        if self.previous.get(key) == token: raise StaleDecision('Already answered')
        self.observe(obs)
        if getattr(self.model, 'input_format', None) == DECKLIST:
            from ..replay.hartford_native_policy import factored_response
            factors = []
            def choose(encoded):
                selected, sample, _ = self._score_encoded(obs, encoded, key, stage='factor')
                factors.append((selected, sample))
                return selected.index
            response = factored_response(self.encoder, obs, choose)
            if response is not None:
                if self.sink:
                    for _, sample in factors:
                        self.sink.write(sample)
                self.previous[key] = token
                return ActionRecord(response, tuple(s for s, _ in factors),
                                    factors[0][1].value if factors else 0.)
        choices = (obs.native.native_choices(self.encoder.allow_concede) if hasattr(obs.native, 'native_choices')
                   else self.encoder.expand_options(obs.decision))
        # Forced rules choices need no inference. Their visible changes are kept
        # in History and consumed at the next genuine choice, including changes
        # during opponent actions. There is no strategy fallback here.
        if len(choices) == 1:
            self.previous[key] = token
            return ActionRecord(choices[0][0], (), 0.)
        encoded = self.encoder.encode(obs, choices=choices)
        selection, sample, memory_out = self._score_encoded(obs, encoded, key, stage='option')
        if self.sink:
            self.sink.write(sample)
        self.states[key] = memory_out
        if not is_compact(self.model):
            self.last_choices[key] = encoded.arrays['candidates'][selection.index].copy()
        self.previous[key] = token
        return ActionRecord(encoded.responses[selection.index], (selection,), sample.value)

    def _score_encoded(self, obs, encoded, key, *, stage):
        arrays = encoded.arrays
        compact=is_compact(self.model)
        if compact:
            arrays=codec(self.model).observation(arrays)
        else:
            arrays.update(self.history.take(obs))
        state = self.states.get(key, np.zeros(self.model.memory_size, np.float32))
        if key in self.last_choices: arrays['selection'] = self.last_choices[key]
        if self.batcher:
            # Queue unpadded arrays; the service packs all requests exactly once.
            batch = dict(arrays, memory_in=state, advance_memory=np.ones(1, np.float32))
            output = self.batcher.predict(batch, version=self.version, identity=key, unbatched=True)
        else:
            if compact:
                import tensorflow as tf
                batch=neural(self.model).TensorStore(codec(self.model).pack([arrays['_compact']])).batch(tf.constant([0],tf.int32))
            else:
                batch = collate([arrays])
                batch.update(memory_in=state[None, :], advance_memory=np.ones((1, 1), np.float32))
            output = self.model(batch, training=False)
        logits = np.asarray(output['logits'])[0].astype(np.float64) / self.temperature
        if not np.isfinite(logits).all(): raise ValueError('Nonfinite model scores')
        logp = logits - np.max(logits)
        logp -= np.log(np.exp(logp).sum())
        probabilities = np.exp(logp)
        index = int(np.argmax(logits) if self.greedy else self.rng.choice(len(logp), p=probabilities))
        value = float(np.asarray(output['value'])[0, 0])
        selection = Selection(stage, index, len(logp), float(logp[index]), float(-np.sum(probabilities*logp)))
        sample = Sample(arrays, state, True, index, value, logp.astype(np.float32))
        return selection, sample, np.asarray(output['memory_out'])[0].copy()

    @classmethod
    def load(cls, path, *, encoder=None, **options):
        path = Path(path)
        saved = json.loads(path.with_suffix('.manifest.json').read_text())
        if saved.get('backend') != 'rustmage': raise ValueError('Not a RustMage checkpoint')
        encoder = encoder or RustMageEncoder(allow_concede=saved['allow_concede'])
        current = encoder.manifest()
        # JSON's sorted-key fingerprint describes the action field mapping, but
        # its insertion order also defines tensor columns. Check that separately
        # for version-1 manifests, whose JSON writer preserves insertion order.
        if (saved['fingerprint'] != current['fingerprint']
                or tuple(saved['actions']) != tuple(current['actions'])):
            raise ValueError('RustMage checkpoint feature schema mismatch')
        return cls(keras.saving.load_model(path), encoder, **options)
