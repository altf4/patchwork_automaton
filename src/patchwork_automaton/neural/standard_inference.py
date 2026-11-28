"""Numerical Standard inference in game workers, without importing TensorFlow."""
from .compact_dispatch import is_compact,codec,neural,V2,ARENA,HARTFORD

from types import SimpleNamespace
import math
import numpy as np
from ..errors import StaleDecision
from .history import History
from .standard_features import StandardEncoder


class StandardInferencePolicy:
    def __init__(self, model, *, batcher, seed=0, greedy=False, temperature=1., version=0, sink=None,
                 block_failure_recorder=None):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('Temperature must be finite and positive')
        if greedy and sink is not None:
            raise ValueError('PPO trajectories require sampled actions, not greedy selection')
        self.model, self.batcher, self.greedy, self.version = model, batcher, greedy, version
        self.temperature = temperature
        if getattr(model,'input_format',None) in HARTFORD:
            from ..replay.native_playback import encoder
            self.encoder=encoder(model.native_cards, visibility_mode=getattr(model, 'visibility_mode', None))
        elif getattr(model,'input_format',None)==V2:
            projection = getattr(model, 'historical_runtime_projection', None)
            if projection is not None:
                from ..replay.historical_identity_runtime import Runtime213IdentityEncoder, Runtime227IdentityEncoder
                projections = {cls.runtime_projection: cls for cls in (Runtime213IdentityEncoder, Runtime227IdentityEncoder)}
                if projection not in projections:
                    raise ValueError('Unknown historical identity runtime projection')
                self.encoder = projections[projection]()
            else:
                from .compact_identity import IdentityEncoder
                self.encoder=IdentityEncoder()
        else:self.encoder = StandardEncoder()
        if model.feature_spec != self.encoder.feature_spec:
            raise ValueError('Model feature schema does not match Standard')
        self.history = History(self.encoder.registry)
        self.rng = np.random.default_rng(seed)
        self.states, self.previous, self.last_choices = {}, {}, {}
        self.sink = sink
        if block_failure_recorder is not None and getattr(model, 'input_format', None) != ARENA:
            raise ValueError('Block failure recording requires Hartford native policy inputs')
        self.block_failure_recorder = block_failure_recorder
        self.backup_tracker = None

    def observe(self, observation):
        if is_compact(self.model):return
        self.history.observe(observation)

    def act(self, obs):
        if obs.backend != 'rustmage' or obs.decision is None:
            raise ValueError('RustMage decision required')
        token = obs.decision.token
        key = (token.session, token.game, token.actor)
        if self.previous.get(key) == token: raise StaleDecision('Already answered')
        self.observe(obs)
        if getattr(self.model,'input_format',None) in HARTFORD:
            from ..replay.hartford_native_policy import factored_response
            pending = []
            def select(encoded):
                arrays=codec(self.model).observation(encoded.arrays)
                if len(arrays['candidate_mask']) == 1:
                    return 0
                output=self.batcher.predict(dict(arrays,memory_in=np.zeros(0,np.float32),advance_memory=np.ones(1,np.float32)),
                    version=self.version,identity=key,unbatched=True)
                logits=np.asarray(output['logits'])[0].astype(np.float64)
                if self.temperature != 1.:
                    logits /= self.temperature
                if not np.isfinite(logits).all():raise ValueError('Nonfinite factored scores')
                probabilities=np.exp(logits-logits.max());probabilities/=probabilities.sum()
                index = int(np.argmax(logits) if self.greedy else self.rng.choice(len(logits),p=probabilities))
                if self.sink is not None:
                    from .rollout_records import Sample
                    value = float(np.asarray(output['value'])[0, 0])
                    if not np.isfinite(value):
                        raise ValueError('Nonfinite behavior value')
                    logp = logits - logits.max()
                    logp -= np.log(np.exp(logp).sum())
                    # Each factor is a stateless policy decision with its own
                    # causal prefix, normalized distribution and critic value.
                    # Monte Carlo returns therefore credit every sampled factor;
                    # forced factors require neither inference nor a record.
                    pending.append(Sample(arrays, np.zeros(0,np.float32), True,
                                          index, value, logp.astype(np.float32)))
                return index
            def scored(choices, index, encoded):
                if self.backup_tracker is not None:
                    self.backup_tracker.selected(obs.native, choices, index, encoded.arrays['_compact'], self.encoder, factored=True)
            response=factored_response(self.encoder,obs,select, on_choice=scored if self.backup_tracker else None)
            if response is not None:
                # Publish only after the assembled engine response is validated.
                # A failed later factor must not leave an actionable prefix in
                # a trajectory that could be mistaken for a completed response.
                for sample in pending:
                    self.sink.write(sample)
                self.previous[key]=token
                return SimpleNamespace(response=response)
        choices = self.encoder.expand_options(obs.decision)
        if len(choices) == 1:
            self.previous[key] = token
            return SimpleNamespace(response=choices[0][0])
        encoded = self.encoder.encode(obs, choices=choices)
        arrays = encoded.arrays
        compact=is_compact(self.model)
        if compact:
            arrays=codec(self.model).observation(arrays)
        else:
            arrays.update(self.history.take(obs))
        state = self.states.get(key, np.zeros(self.model.memory_size, np.float32))
        if key in self.last_choices: arrays['selection'] = self.last_choices[key]
        output = self.batcher.predict(dict(arrays, memory_in=state, advance_memory=np.ones(1, np.float32)),
            version=self.version, identity=key, unbatched=True)
        logits = np.asarray(output['logits'])[0].astype(np.float64)
        if self.temperature != 1.:
            logits /= self.temperature
        if not np.isfinite(logits).all(): raise ValueError('Nonfinite model scores')
        logp = logits - np.max(logits)
        logp -= np.log(np.exp(logp).sum())
        index = int(np.argmax(logits) if self.greedy else self.rng.choice(len(logp), p=np.exp(logp)))
        if self.backup_tracker is not None:
            self.backup_tracker.selected(obs.native, choices, index, arrays.get('_compact'), self.encoder)
        if self.block_failure_recorder is not None and obs.decision.kind == 'blockers':
            self.block_failure_recorder.selected_block(obs.native, choices, index, arrays['_compact'], self.encoder)
        if self.sink is not None:
            from .rollout_records import Sample
            value = float(np.asarray(output['value'])[0, 0])
            if not np.isfinite(value):
                raise ValueError('Nonfinite behavior value')
            self.sink.write(Sample(arrays, state.copy(), True, index, value, logp.astype(np.float32)))
        self.states[key] = np.asarray(output['memory_out'])[0].copy()
        if not compact:self.last_choices[key] = arrays['candidates'][index].copy()
        self.previous[key] = token
        return SimpleNamespace(response=encoded.responses[index])
