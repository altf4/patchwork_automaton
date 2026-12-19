"""Exact coalesced-reader parity on ragged records and duplicate indices."""
import os
import numpy as np
from patchwork_automaton.neural.packed_rollouts import NumericRollout
from patchwork_automaton.neural.rollout_records import Sample
from native_reader import NativeNumericRollout


def main():
    rng=np.random.default_rng(20261031)
    control=NumericRollout(read_workers=4);single=NumericRollout(read_workers=1)
    candidate=NativeNumericRollout(read_workers=4)
    try:
        for i in range(43):
            n=i%9+1;a=i%7+1;s=i%4;h=i%5
            data={'entities':rng.normal(size=(n,4)).astype(np.float32),
                  'semantics':rng.normal(size=(n,s,3)).astype(np.float32),
                  'relations':rng.normal(size=(n,n,4)).astype(np.float32),
                  'candidate_mask':np.ones(a,dtype=bool),
                  'card_ids':np.arange(n,dtype=np.int32),
                  'history':rng.normal(size=(h,3)).astype(np.float32),
                  'selection':np.array([-0.,float(i)],np.float32)}
            sample=Sample(data,np.array([i,-0.,i+1],np.float32),bool(i%2),0,np.float32(.5),
                          np.arange(a,dtype=np.float32))
            control.append(sample);single.append(sample);candidate.append(sample)
        control.finish();single.finish();candidate.finish()
        for indices in ([0],[42,0,0,4,19,19,7],list(range(43)),rng.integers(0,43,512).tolist()):
            a=control.gather(indices);b=candidate.gather(indices);c=single.gather(indices)
            assert set(a)==set(b)==set(c)
            for key in a:
                assert a[key].dtype==b[key].dtype==c[key].dtype and a[key].shape==b[key].shape==c[key].shape
                assert a[key].tobytes()==b[key].tobytes()==c[key].tobytes(),key
        # EOF is detected even though the mapped file length still has the original size.
        os.ftruncate(candidate.file.fileno(),candidate.disk_bytes-1)
        try:candidate.gather([42])
        except RuntimeError:pass
        else:raise AssertionError('Expected native short-read failure')
    finally:
        control.close();single.close();candidate.close()
    print('Bit-exact ragged, duplicate, padding, signed-zero and EOF checks passed.')
if __name__=='__main__':main()
