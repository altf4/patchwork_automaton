"""Experimental native coalesced reader; numerical records and padding unchanged."""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
import numpy as np
from patchwork_automaton.neural.packed_rollouts import NumericRollout


class Field(C.Structure):
    _fields_=[('output',C.c_void_p),('output_bytes',C.c_int64),('itemsize',C.c_int64),
              ('rank',C.c_int64),('shape_column',C.c_int64),('target',C.c_int64*8)]
class Stats(C.Structure):
    _fields_=[('calls',C.c_int64),('bytes',C.c_int64),('read_ns',C.c_int64),('copy_ns',C.c_int64)]

I64=C.POINTER(C.c_int64)
lib=C.CDLL(str(Path(__file__).with_name('libgather.so')))
lib.gather_spans.argtypes=[C.c_int,C.c_int64,I64,I64,C.c_int64,C.c_int64,C.c_int64,
    I64,C.c_int64,I64,I64,C.c_int64,I64,C.c_int64,I64,C.c_int64,C.POINTER(Field),C.POINTER(Stats)]
lib.gather_spans.restype=C.c_int

def ptr(array):return array.ctypes.data_as(I64)


class NativeNumericRollout(NumericRollout):
    """Keep NumPy allocation, shuffled rows, coalesced spans and thread count."""
    def _gather_coalesced(self, indices):
        identities,inverse=np.unique(indices,return_inverse=True)
        identities=np.ascontiguousarray(identities,dtype=np.int64)
        starts=self.offsets[identities,0]
        ends=np.asarray([self.offsets[i+1,0] if i+1<self.count else self.disk_bytes for i in identities],np.int64)
        largest=int((ends-starts).max())
        if largest*2>self.read_buffer_bytes:
            raise ValueError('Numerical record exceeds declared reader-buffer budget')
        workers=min(self.read_workers,max(1,self.read_buffer_bytes//(2*largest)))
        limit=self.read_buffer_bytes//(2*workers)
        spans=[]
        for i,(start,end) in enumerate(zip(starts,ends)):
            start=int(start);end=int(end)
            if spans and start==spans[-1][1] and end-spans[-1][0]<=limit:
                spans[-1][1]=end;spans[-1][3]+=1
            else:spans.append([start,end,i,1])
        spans=np.ascontiguousarray(spans,dtype=np.int64)
        destination_rows=np.ascontiguousarray(np.argsort(inverse,kind='stable'),dtype=np.int64)
        destination_offsets=np.empty(len(identities)+1,dtype=np.int64);destination_offsets[0]=0
        np.cumsum(np.bincount(inverse,minlength=len(identities)),out=destination_offsets[1:])
        descriptors=(Field*len(self.schema))();result={};column=0
        for field,(key,dtype,rank) in enumerate(self.schema):
            if not 1<=rank<=8:raise ValueError('Native reader supports array ranks 1 through 8')
            shapes=self.shapes[indices,column:column+rank]
            target=tuple(map(int,shapes.max(axis=0)))
            output=np.full((len(indices),*target),-1.e9 if key=='_old' else 0,dtype=dtype)
            result[key]=output
            desc=descriptors[field]
            desc.output=output.ctypes.data;desc.output_bytes=output.nbytes;desc.itemsize=output.dtype.itemsize
            desc.rank=rank;desc.shape_column=column
            for i,value in enumerate(target):desc.target[i]=value
            column+=rank
        workers=min(workers,len(spans))
        def consume(worker):
            selected=np.arange(worker,len(spans),workers,dtype=np.int64)
            stats=Stats()
            rc=lib.gather_spans(self.file.fileno(),self.disk_bytes,ptr(self.offsets),ptr(self.shapes),
                self.count,len(self.schema),self.shapes.shape[1],ptr(identities),len(identities),
                ptr(destination_offsets),ptr(destination_rows),len(indices),ptr(spans),len(spans),
                ptr(selected),len(selected),descriptors,C.byref(stats))
            if rc:raise RuntimeError(f'Native coalesced reader failed ({rc})')
            return stats
        if workers==1:statistics=[consume(0)]
        else:
            if self.read_pool is None:self.read_pool=ThreadPoolExecutor(max_workers=self.read_workers,thread_name_prefix='ppo-record-read')
            futures=[self.read_pool.submit(consume,i) for i in range(workers)]
            try:statistics=[f.result() for f in futures]
            except BaseException:
                for f in futures:f.cancel()
                wait(futures);raise
        self.read_spans+=len(spans)
        self.maximum_span_bytes=max(self.maximum_span_bytes,int(np.max(spans[:,1]-spans[:,0])))
        for stat in statistics:
            self.read_calls+=stat.calls;self.read_bytes+=stat.bytes
            self.read_seconds+=stat.read_ns/1e9;self.copy_seconds+=stat.copy_ns/1e9
        return result

    def stats(self):
        return dict(super().stats(),implementation='benchmark-native-coalesced')
