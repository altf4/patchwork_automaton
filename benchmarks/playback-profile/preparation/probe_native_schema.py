"""Show whether the native numeric encoder matches current Standard tensors."""
import argparse
import hashlib
import json
from itertools import combinations_with_replacement
from pathlib import Path
import numpy as np
from patchwork_automaton.backends.rustmage import RustMageMatch
from patchwork_automaton.baselines.standard_decks import STANDARD_DECKS,standard_deck
from patchwork_automaton.neural.native_pipeline import NativeObservation
from patchwork_automaton.neural.rustmage_observation import learning_observation
from patchwork_automaton.neural.standard_features import StandardEncoder
from patchwork_automaton.neural.rustmage_features import RustMageEncoder

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
encoder=StandardEncoder(); probes=[]
for n,pair in enumerate(combinations_with_replacement(STANDARD_DECKS,2)):
    with RustMageMatch(*(standard_deck(d) for d in pair),seed=1172610310000+n) as match:
        for seat in ('P0','P1'):
            obs=learning_observation(match,seat)
            if obs.decision is None:continue
            choices=encoder.expand_options(obs.decision)
            reference=encoder.encode(obs,choices=choices)
            native=NativeObservation.from_raw(obs.native)
            try:
                nchoices=native.native_choices(); encoded=native.encoded(obs.decision.token)
                arrays={k:dict(standard_shape=list(v.shape),native_shape=list(encoded.arrays[k].shape),
                    equal=bool(v.shape==encoded.arrays[k].shape and v.dtype==encoded.arrays[k].dtype and np.array_equal(v,encoded.arrays[k])))
                    for k,v in reference.arrays.items()}
                probes.append(dict(decks=pair,viewer=seat,decision=obs.decision.kind,
                    choice_match=choices==nchoices, arrays=arrays))
            except Exception as error:
                probes.append(dict(decks=pair,viewer=seat,decision=obs.decision.kind,error=f'{type(error).__name__}: {error}'))
result=dict(standard_fingerprint=encoder.manifest()['fingerprint'],native_config_fingerprint=RustMageEncoder().manifest()['fingerprint'],
    standard_spec=encoder.feature_spec,native_spec=RustMageEncoder.feature_spec,probes=probes)
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(probes=len(probes),same_schema=result['standard_spec']==result['native_spec'])))
