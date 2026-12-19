"""Benchmark-only replica counting complete input-shape tuples after batching."""
from collections import Counter
import multiprocessing as mp
import os
from patchwork_automaton.neural.inference_processes import InferenceProcessGroup, weights_digest


def shape_replica(control, connections, config, weights, version, wait_ms, device, cpu_intra_threads):
    from patchwork_automaton.neural import inference_processes
    from patchwork_automaton.neural.devices import canonical_device
    if canonical_device(device)=='/CPU:0':
        os.environ['CUDA_VISIBLE_DEVICES']='-1'
        inference_processes._configure_replica_threads(device,
            inference_processes._cpu_intra_threads(device,cpu_intra_threads))
    from patchwork_automaton.neural import batching
    counts=Counter();original_pack=batching.pack_requests;original_stats=batching.InferenceBatcher.stats
    def pack(requests):
        items,batch=original_pack(requests)
        shape=(len(requests),batch['entities'].shape[1],batch['semantics'].shape[2],
               batch['candidates'].shape[1],batch['history'].shape[1])
        counts[','.join(map(str,shape))]+=1
        return items,batch
    def stats(self):
        return dict(original_stats(self),shape_profile=True,shape_counts=dict(counts))
    batching.pack_requests=pack
    batching.InferenceBatcher.stats=stats
    inference_processes._replica_main(control,connections,config,weights,version,wait_ms,device,cpu_intra_threads)


class ShapeInferenceGroup(InferenceProcessGroup):
    async def start(self,model,*,version=0):
        if self.started or self.closed or self.busy:raise RuntimeError('Inference group cannot start')
        import keras
        self.busy=True
        try:
            config=keras.saving.serialize_keras_object(model);weights=model.get_weights();digest=weights_digest(weights)
            context=mp.get_context('spawn')
            for i in range(self.replicas):
                parent,child=context.Pipe();assigned=self.connections[i::self.replicas]
                process=context.Process(target=shape_replica,args=(child,assigned,config,weights,version,
                    self.wait_ms,self.device,self.cpu_intra_threads),name=f'shape-profile-{i}')
                try:process.start()
                except BaseException:
                    parent.close();child.close();raise
                child.close();self.handles.append((parent,process))
            for connection in self.connections:connection.close()
            self._verify(await self._receive_all(),version,digest)
            if any(not s.get('shape_profile') for s in self.states):raise RuntimeError('Missing shape profiling')
            self.started=True
        except BaseException:
            self.broken=True;await self.close();raise
        finally:self.busy=False
        return self
