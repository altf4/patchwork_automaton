"""Alternating matched oneDNN-on/off playback; each phase has fresh TF runtime."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from parity import compare, compare_trajectories, save, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--pairs',type=int,default=2);p.add_argument('--games',type=int,default=1000)
    p.add_argument('--seed',type=int,default=2122610310000)
    a=p.parse_args()
    if a.pairs not in (1,2) or not 48<=a.games<=1000: p.error('One or two pairs, 48–1000 games per phase')
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=False)
    here=Path(__file__).resolve().parent
    manifest=dict(status='running',seed=a.seed,pairs=a.pairs,games_per_phase=a.games,
        checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=sha(a.checkpoint.resolve()),
        phase_sha256=sha(here/'phase.py'),parity_sha256=sha(here/'parity.py'),
        driver_sha256=sha(Path(__file__)),phase_order=[],phases=[],comparisons=[])
    save(root/'manifest.json',manifest)
    try:
        for pair in range(1,a.pairs+1):
            order=('baseline','onednn') if pair%2 else ('onednn','baseline')
            manifest['phase_order'].append('-'.join(order))
            rows={};phases={}
            for label in order:
                output=root/f'pair-{pair:02d}'/label
                env=os.environ.copy();env['TF_ENABLE_ONEDNN_OPTS']='1' if label=='onednn' else '0'
                cmd=[sys.executable,'-u',str(here/'phase.py'),'--checkpoint',str(a.checkpoint.resolve()),
                    '--output',str(output),'--pair',str(pair),'--seed',str(a.seed),'--games',str(a.games),
                    '--label',label,'--onednn',env['TF_ENABLE_ONEDNN_OPTS']]
                subprocess.run(cmd,env=env,check=True)
                phase=json.loads((output/'summary.json').read_text())
                if phase['status']!='complete' or phase['onednn']!=env['TF_ENABLE_ONEDNN_OPTS']:
                    raise RuntimeError('Phase was incomplete or used the wrong runtime setting')
                phases[label]=phase
                rows[label]=[json.loads(s) for s in (output/'games.jsonl').read_text().splitlines()]
                manifest['phases'].append(phase);save(root/'manifest.json',manifest)
            for key in ('checkpoint_sha256','source_sha256','native_library_sha256','driver_sha256','weights_sha256'):
                if phases['baseline'][key]!=phases['onednn'][key]:
                    raise RuntimeError('Paired phases disagree on '+key)
            game_parity=compare(rows['baseline'],rows['onednn'])
            trajectory=compare_trajectories(rows['baseline'],rows['onednn'])
            manifest['comparisons'].append(dict(pair=pair,trajectory=trajectory,**game_parity))
            print(json.dumps(dict(event='pair_checked',pair=pair,game_match=game_parity['matching'],
                games=game_parity['games'],differing_indices=game_parity['differing_indices'],trajectory=trajectory)),flush=True)
            save(root/'manifest.json',manifest)
        if sha(a.checkpoint.resolve())!=manifest['checkpoint_sha256'] or sha(here/'phase.py')!=manifest['phase_sha256'] or sha(here/'parity.py')!=manifest['parity_sha256']:
            raise RuntimeError('Checkpoint or experiment code changed')
        manifest['status']='complete';save(root/'manifest.json',manifest)
    except BaseException as error:
        manifest.update(status='failed',error=f'{type(error).__name__}: {error}')
        save(root/'manifest.json',manifest);raise

if __name__=='__main__':main()
