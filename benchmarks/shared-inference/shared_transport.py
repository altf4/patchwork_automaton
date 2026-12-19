"""Benchmark-only shared input slots for the existing inference replicas.

Each game worker/role has a private slot and a synchronous pipe. A slot stays
owned by the request until the response arrives. Large requests fall back to
the ordinary pipe; outputs and model execution are unchanged.
"""
import hashlib
import multiprocessing as mp
import os
import numpy as np
from patchwork_automaton.neural.inference_processes import InferenceProcessGroup, weights_digest
from patchwork_automaton.rl.rustmage_processes import _RemoteInference

SLOT_BYTES = 2 * 1024 * 1024
MARKER = 'benchmark-shared-v1'


def encode(batch, slot, verify=False):
    arrays = []
    offset = 0
    for key, value in batch.items():
        value = np.asarray(value)
        if value.dtype.hasobject:
            raise ValueError('Object arrays cannot use shared transport')
        offset = (offset + 7) & ~7
        end = offset + value.nbytes
        if end > len(slot):
            return None
        arrays.append((key, value, offset))
        offset = end
    descriptors = []
    for key, value, start in arrays:
        target = np.ndarray(value.shape, dtype=value.dtype, buffer=slot, offset=start)
        np.copyto(target, value, casting='no')
        checksum = hashlib.sha256(target.tobytes()).hexdigest() if verify else None
        descriptors.append((key, value.dtype.str, value.shape, start, value.nbytes, checksum))
    return descriptors, offset


def decode(descriptors, slot, verify=False):
    result = {}
    for key, dtype, shape, offset, nbytes, checksum in descriptors:
        dt = np.dtype(dtype)
        if dt.hasobject or offset < 0 or nbytes < 0 or offset + nbytes > len(slot):
            raise ValueError('Invalid shared-memory array descriptor')
        if int(np.prod(shape, dtype=np.int64)) * dt.itemsize != nbytes:
            raise ValueError('Invalid shared-memory array length')
        value = np.ndarray(shape, dtype=dt, buffer=slot, offset=offset)
        if verify and hashlib.sha256(value.tobytes()).hexdigest() != checksum:
            raise ValueError('Shared-memory array contents differ from sender')
        if key in result:
            raise ValueError('Duplicate shared-memory array key')
        result[key] = value
    return result


class SharedRemoteInference(_RemoteInference):
    def __init__(self, connection, slot, verify):
        super().__init__(connection)
        self.slot = slot
        self.verify = verify

    def predict(self, batch, *, version, identity, unbatched=False):
        import time
        started = time.perf_counter()
        packed = encode(batch, self.slot, self.verify)
        if packed is None:
            self.connection.send((batch, version, identity, unbatched))
        else:
            descriptors, nbytes = packed
            self.connection.send((MARKER, descriptors, nbytes, version, identity, unbatched))
        if not self.connection.poll(120):
            raise TimeoutError('Shared-memory inference timed out')
        ok, result = self.connection.recv()
        self.wait_seconds += time.perf_counter() - started
        self.requests += 1
        if not ok:
            raise RuntimeError(result)
        return result


def shared_replica(control, connections, config, weights, version, wait_ms, device,
                   cpu_intra_threads, slots, verify):
    from patchwork_automaton.neural import inference_processes
    # One bridge thread owns each pipe and its private slot.
    slots_by_fd = {c.fileno(): (slot, {'shared_requests': 0, 'fallback_requests': 0,
        'shared_bytes': 0, 'max_payload_bytes': 0, 'verified_requests': 0})
        for c, slot in zip(connections, slots)}

    def bridge(connection, batcher, stopping):
        slot, stats = slots_by_fd[connection.fileno()]
        while not stopping.is_set():
            try:
                if not connection.poll(.2):
                    continue
                request = connection.recv()
                if len(request) == 2 and request[0] == 'reset':
                    connection.send(request)
                    continue
                try:
                    if len(request) == 6 and request[0] == MARKER:
                        _, descriptors, size, request_version, identity, unbatched = request
                        batch = decode(descriptors, slot, verify)
                        stats['shared_requests'] += 1
                        stats['shared_bytes'] += size
                        stats['max_payload_bytes'] = max(stats['max_payload_bytes'], size)
                        stats['verified_requests'] += int(verify)
                    else:
                        batch, request_version, identity, unbatched = request
                        stats['fallback_requests'] += 1
                    result = batcher.predict(batch, version=request_version, identity=identity, unbatched=unbatched)
                    message = (True, result)
                except Exception as error:
                    message = (False, f'{type(error).__name__}: {error}')
                connection.send(message)
            except (EOFError, BrokenPipeError, OSError):
                return

    # Patch only this benchmark's spawned replica; the full model is unchanged.
    inference_processes.bridge_requests = bridge
    from patchwork_automaton.neural.devices import canonical_device
    if canonical_device(device) == '/CPU:0':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        inference_processes._configure_replica_threads(device,
            inference_processes._cpu_intra_threads(device, cpu_intra_threads))
    from patchwork_automaton.neural import batching
    original_stats = batching.InferenceBatcher.stats
    def stats(self):
        counters = {key: sum(x[1][key] for x in slots_by_fd.values())
                    for key in ('shared_requests', 'fallback_requests', 'shared_bytes', 'verified_requests')}
        counters['max_payload_bytes'] = max((x[1]['max_payload_bytes'] for x in slots_by_fd.values()), default=0)
        return dict(original_stats(self), shared_transport=True, shared_verify=verify, shared_stats=counters)
    batching.InferenceBatcher.stats = stats
    inference_processes._replica_main(control, connections, config, weights, version, wait_ms, device, cpu_intra_threads)


class SharedInferenceGroup(InferenceProcessGroup):
    def __init__(self, *args, slots, verify=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.slots, self.verify = slots, verify

    async def start(self, model, *, version=0):
        if self.started or self.closed or self.busy:
            raise RuntimeError('Inference group cannot start')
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
                process = context.Process(target=shared_replica,
                    args=(child, assigned, config, weights, version, self.wait_ms, self.device,
                          self.cpu_intra_threads, self.slots[i::self.replicas], self.verify),
                    name=f'shared-inference-{i}')
                try:
                    process.start()
                except BaseException:
                    parent.close(); child.close(); raise
                child.close()
                self.handles.append((parent, process))
            for connection in self.connections:
                connection.close()
            self._verify(await self._receive_all(), version, digest)
            if any(not s.get('shared_transport') or s.get('shared_verify') != self.verify for s in self.states):
                raise RuntimeError('Replica did not report expected transport mode')
            self.started = True
        except BaseException:
            self.broken = True
            await self.close()
            raise
        finally:
            self.busy = False
        return self
