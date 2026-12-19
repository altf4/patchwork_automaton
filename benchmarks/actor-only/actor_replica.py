"""Frozen-opponent-only inference prototype, isolated to benchmark replicas.

The checkpoint and model remain unchanged. The service computes the opponent's
actor and carries the unused critic memory through unchanged; it returns no
critic value. An optional shadow run compares actor outputs to the full model
on the exact same batches and never contributes to the timed comparison.
"""
import multiprocessing as mp
import os

from patchwork_automaton.neural.inference_processes import InferenceProcessGroup, weights_digest


def actor_only_replica(control, connections, config, weights, version, wait_ms, device,
                       cpu_intra_threads, shadow):
    from patchwork_automaton.neural import inference_processes
    from patchwork_automaton.neural.devices import canonical_device
    if canonical_device(device) == '/CPU:0':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        inference_processes._configure_replica_threads(device,
            inference_processes._cpu_intra_threads(device, cpu_intra_threads))
    from patchwork_automaton.neural import batching
    original_main = inference_processes._replica_main
    original_start = batching.InferenceBatcher.start
    original_stats = batching.InferenceBatcher.stats
    original_infer = batching.InferenceBatcher._infer

    async def start(self):
        import tensorflow as tf
        from patchwork_automaton.neural.devices import device_scope, assert_output_device
        from contextlib import nullcontext
        if (not getattr(self.model, 'separate_value', False)
                or not callable(getattr(self.model, 'actor_output', None))
                or not isinstance(getattr(self.model, 'actor_memory', None), int)
                or not isinstance(getattr(self.model, 'critic_memory', None), int)
                or self.model.memory_size != self.model.actor_memory + self.model.critic_memory):
            raise ValueError('Actor-only opponent requires a separate actor/critic model with independent memory')
        await original_start(self)
        self.full_compiled = self.compiled
        self.shadow_stats = dict(batches=0, requests=0, logits_mismatches=0,
            actor_memory_mismatches=0, critic_passthrough_mismatches=0,
            max_abs_logits_error=0., max_abs_actor_memory_error=0.)
        def actor_call(inputs):
            actor = self.model.actor_output(inputs, training=False)
            return dict(logits=actor['logits'],
                memory_out=tf.concat([actor['memory_out'], inputs['memory_in'][:, self.model.actor_memory:]], axis=-1))
        def warm():
            batch = batching.example_batch(self.model.memory_size, self.model.feature_spec)
            with device_scope(self.device) if self.device else nullcontext():
                compiled = tf.function(actor_call, input_signature=[batching.input_signature(batch)], autograph=False)
                outputs = compiled(batch)
            if self.device:
                self.output_placements = assert_output_device(outputs, self.device)
            return compiled
        self.compiled = await self.loop.run_in_executor(self.executor, warm)
        return self

    def infer(self, requests):
        if not shadow:
            return original_infer(self, requests)
        import numpy as np
        from patchwork_automaton.neural.devices import device_scope, assert_output_device
        from contextlib import nullcontext
        items, batch = batching.pack_requests(requests)
        with device_scope(self.device) if self.device else nullcontext():
            fast = self.compiled(batch)
            full = self.full_compiled(batch)
        if self.device:
            self.output_placements = assert_output_device(fast, self.device)
        f = {k: np.asarray(v) for k,v in fast.items()}
        ref = {k: np.asarray(v) for k,v in full.items()}
        if set(f) != {'logits', 'memory_out'}:
            raise RuntimeError('Actor-only output unexpectedly exposes a critic value')
        n = self.model.actor_memory
        stats = self.shadow_stats
        stats['batches'] += 1; stats['requests'] += len(requests)
        for actual, expected, name in ((f['logits'], ref['logits'], 'logits'),
                                        (f['memory_out'][:, :n], ref['memory_out'][:, :n], 'actor_memory')):
            if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError('Shadow actor outputs have incompatible shape or nonfinite values')
            stats['max_abs_'+name+'_error'] = max(stats['max_abs_'+name+'_error'], float(np.max(np.abs(actual-expected))))
            if not np.allclose(actual, expected, rtol=1e-5, atol=1e-6):
                stats[name+'_mismatches'] += 1
        if not np.array_equal(f['memory_out'][:, n:], batch['memory_in'][:, n:]):
            stats['critic_passthrough_mismatches'] += 1
        return [{k: (v[i:i+1, :len(items[i]['candidates'])] if k == 'logits' else v[i:i+1])
                 for k,v in f.items()} for i in range(len(requests))]

    def stats(self):
        return dict(original_stats(self), actor_only=True, shadow_enabled=bool(shadow),
                    shadow_stats=dict(self.shadow_stats))

    batching.InferenceBatcher.start = start
    batching.InferenceBatcher._infer = infer
    batching.InferenceBatcher.stats = stats
    original_main(control, connections, config, weights, version, wait_ms, device, cpu_intra_threads)


class ActorOnlyOpponentGroup(InferenceProcessGroup):
    """Experimental frozen opponent group; never used for the learner."""
    def __init__(self, *args, shadow=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.shadow = bool(shadow)

    async def start(self, model, *, version=0):
        if self.started or self.closed or self.busy: raise RuntimeError('Inference group cannot start')
        import keras
        self.busy = True
        try:
            config = keras.saving.serialize_keras_object(model)
            weights = model.get_weights()
            digest = weights_digest(weights)
            context = mp.get_context('spawn')
            for i in range(self.replicas):
                parent, child = context.Pipe()
                assigned = self.connections[i::self.replicas]
                process = context.Process(target=actor_only_replica,
                    args=(child, assigned, config, weights, version, self.wait_ms, self.device,
                          self.cpu_intra_threads, self.shadow), name=f'actor-only-opponent-{i}')
                try: process.start()
                except BaseException:
                    parent.close(); child.close(); raise
                child.close(); self.handles.append((parent, process))
            for connection in self.connections: connection.close()
            self._verify(await self._receive_all(), version, digest)
            if any(not s.get('actor_only') or s.get('shadow_enabled') != self.shadow for s in self.states):
                raise RuntimeError('Opponent replica did not report the expected actor-only mode')
            self.started = True
        except BaseException:
            self.broken = True
            await self.close()
            raise
        finally:
            self.busy = False
        return self

    async def sync(self, model, version):
        raise RuntimeError('Actor-only prototype is restricted to frozen evaluation')
