"""Compare isolated final model/Adam arrays across baseline and reader candidates."""
import argparse,json
from pathlib import Path
import numpy as np


def compare(left,right):
    groups={}
    with np.load(left,allow_pickle=False) as a, np.load(right,allow_pickle=False) as b:
        if set(a.files)!=set(b.files):raise ValueError('Final array keys differ')
        for name in a.files:
            x,y=a[name],b[name]
            if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError('Final array layout differs: '+name)
            kind=('actor_optimizer' if name.startswith('actor_optimizer_') else
                  'critic_optimizer' if name.startswith('critic_optimizer_') else 'model')
            v=groups.setdefault(kind,dict(arrays=0,elements=0,arrays_bitwise_different=0,
                int_arrays_different=0,max_abs_difference=0.,max_abs_array=None,squared_difference=0.,squared_reference=0.,
                outside_tolerance=0))
            v['arrays']+=1;v['elements']+=x.size
            if x.tobytes()!=y.tobytes():v['arrays_bitwise_different']+=1
            if x.dtype.kind in 'iu':
                if not np.array_equal(x,y):v['int_arrays_different']+=1
            else:
                if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Non-finite final values')
                xd=x.astype(np.float64);yd=y.astype(np.float64);delta=np.abs(xd-yd)
                greatest=float(np.max(delta,initial=0.))
                if greatest>v['max_abs_difference']:v['max_abs_difference']=greatest;v['max_abs_array']=name
                v['squared_difference']+=float(np.sum(delta*delta))
                v['squared_reference']+=float(np.sum(xd*xd))
                v['outside_tolerance']+=int(np.count_nonzero(delta>1e-6+1e-5*np.abs(xd)))
    for v in groups.values():
        v['relative_l2_difference']=(v.pop('squared_difference')/max(v.pop('squared_reference'),1e-300))**.5
    return groups


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    pairs=[('baseline-1','baseline-2'),('baseline-1','single-1'),('baseline-1','single-2'),
           ('baseline-1','native-1'),('baseline-1','native-2'),('native-1','native-2'),('single-1','single-2')]
    result={f'{left}__{right}':compare(a.root/left/'final-arrays.npz',a.root/right/'final-arrays.npz') for left,right in pairs}
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
