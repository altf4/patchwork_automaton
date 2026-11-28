import numpy as np
import hashlib
import json
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n');temp.replace(path)


def arrays_at(directory, *, allow_all_positive=False):
    arrays={p.stem:np.load(p,mmap_mode='r',allow_pickle=False) for p in directory.glob('*.npy')}
    if any(a.dtype.hasobject for a in arrays.values()):raise ValueError('Object array in packed cache')
    lengths=np.diff(arrays['action_splits'])
    if np.any(lengths<2) or len(arrays['sample_weight'])!=len(lengths) or len(arrays['positive'])!=sum(lengths):
        raise ValueError('Invalid cache dimensions')
    positives=np.add.reduceat(arrays['positive'].astype(np.int32),arrays['action_splits'][:-1])
    if np.any(positives<1) or (not allow_all_positive and np.any(positives>=lengths)) or np.any(arrays['sample_weight']<=0):raise ValueError('Invalid target mask/weight')
    return arrays
