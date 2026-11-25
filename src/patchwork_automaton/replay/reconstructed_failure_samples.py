"""Recover interrupted stateless policy samples from native replay and frozen weights.

The raw behavior stream remains immutable. Recovered samples carry explicit
provenance and can be independently reproduced from their original native state.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..backends.rustmage import _plain
from ..core import Handle, Response
from ..neural.rollout_records import Sample
from ..neural.rustmage_observation import learning_observation
from .hartford_native_features import PackedBuilder
from .runtime_227 import RUNTIME_REVISION, RUNTIME_SCHEMA

_MODELS = {}


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(_plain(value),sort_keys=True,separators=(',',':'),
                                    allow_nan=False).encode()).hexdigest()


def packed_sha256(arrays):
    """Bind all features, including sparse ordering and the selected action."""
    digest=hashlib.sha256()
    for name in sorted(arrays):
        value=np.asarray(arrays[name])
        digest.update(name.encode()+b'\0')
        digest.update(value.dtype.str.encode()+b'\0')
        digest.update(str(value.shape).encode()+b'\0')
        digest.update(value.tobytes())
    return digest.hexdigest()


def _policy(checkpoint,expected_sha256,fingerprint):
    checkpoint=Path(checkpoint).resolve(strict=True)
    manifest=checkpoint.with_suffix('.manifest.json')
    if _sha(checkpoint)!=expected_sha256:
        raise ValueError('Reconstruction checkpoint differs from frozen behavior actor')
    key=(str(checkpoint),expected_sha256,fingerprint)
    if key not in _MODELS:
        import tensorflow as tf
        from ..neural.standard_policy import StandardPolicy
        from .native_playback import encoder
        saved=json.loads(manifest.read_bytes())
        with tf.device('/CPU:0'):
            policy=StandardPolicy.load(checkpoint)
        if policy.model.memory_size!=0:
            raise ValueError('Interrupted behavior reconstruction requires a stateless policy')
        actual=encoder(saved['cards'],allow_concede=saved['allow_concede'])
        if actual.manifest()['fingerprint']!=fingerprint:
            raise ValueError('Reconstruction encoder differs from frozen behavior fingerprint')
        _MODELS[key]=(policy.model,actual,_sha(manifest))
    return _MODELS[key]


def _witness(path,expected_sha256,fingerprint,revision,menu,index,arrays):
    if expected_sha256 is None or _sha(path)!=expected_sha256:
        raise ValueError('Archived reconstruction witness checksum changed')
    from .block_cancel_loss import _read_event
    _,stored,meta=_read_event(Path(path),fingerprint)
    if (meta['revision']!=revision or meta['options']!=menu or meta['chosen_index']!=index
            or any(name not in stored or not np.array_equal(value,stored[name]) for name,value in arrays.items())):
        raise ValueError('Native reconstruction differs from archived pre-action feature witness')
    return dict(path=str(Path(path).resolve()),sha256=expected_sha256,revision=revision,
                packed_sha256=packed_sha256(arrays))


def reconstruct_sample(raw,step,menu,*,checkpoint,checkpoint_sha256,fingerprint,factor_context=None,
                       source_label=None,source_label_sha256=None,source_hashes=None,temperature=.5):
    """Return a reconstructed Sample and its explicit replay/checkpoint provenance.

    The caller obtains the menu from exact recorded choices or deterministic
    replay of the original guards. No action or option selection is sampled.
    """
    temperature=float(temperature)
    if not np.isfinite(temperature) or temperature<=0:
        raise ValueError('Reconstruction temperature must be finite and positive')
    if (raw['schema']!=RUNTIME_SCHEMA or raw['revision']!=step['revision']
            or raw['actor']!=step['actor'] or raw['decision']!=step['decision']
            or step['requested']!=step['action'] or step['forced']
            or step['raw_sample_range'][1]-step['raw_sample_range'][0]!=1
            or len(menu)<2 or menu.count(step['requested'])!=1):
        raise ValueError('Missing behavior sample lacks a unique witnessed policy decision')
    index=menu.index(step['requested'])
    model,encoder,manifest_sha=_policy(checkpoint,checkpoint_sha256,fingerprint)
    match=SimpleNamespace(session='reconstructed-failure',handle=Handle('rustmage','game','reconstruction'),
                          _raw=lambda viewer:raw)
    obs=learning_observation(match,step['actor'])
    choices=tuple((Response(f'reconstructed:{i}'),dict(action)) for i,action in enumerate(menu))
    options=dict(factor_context or {})
    encoded=encoder.encode(obs,choices=choices,**options)
    arrays=encoded.arrays
    if tuple(encoded.responses)!=tuple(response for response,_ in choices) or len(arrays['_compact'].roles)!=len(menu):
        raise ValueError('Reconstruction encoder changed the original policy menu')
    sample=Sample(arrays,np.zeros(0,np.float32),True,index,0.,None)
    builder=PackedBuilder()
    builder.append(arrays['_compact'],action=index)
    packed=builder.finish()
    witness=(_witness(source_label,source_label_sha256,fingerprint,step['revision'],menu,index,packed)
             if source_label is not None else None)
    import tensorflow as tf
    from ..neural.batching import record_batch
    with tf.device('/CPU:0'):
        output=model(record_batch(model,[sample]),training=False)
    # This is the original collector's float64 softmax and temperature recipe.
    logits=np.asarray(output['logits'])[0].astype(np.float64)/temperature
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite reconstructed behavior probabilities')
    logp=logits-np.max(logits)
    logp-=np.log(np.exp(logp).sum())
    sample.log_probs=logp.astype(np.float32)
    sample.value=float(np.asarray(output['value'])[0,0])
    if not np.isfinite(sample.value):
        raise ValueError('Nonfinite reconstructed behavior value')
    provenance=dict(method='native-replay-frozen-actor-v1',sample_source='reconstructed',
        runtime_revision=RUNTIME_REVISION,schema=RUNTIME_SCHEMA,policy_temperature=temperature,
        checkpoint=str(Path(checkpoint).resolve()),checkpoint_sha256=checkpoint_sha256,
        checkpoint_manifest_sha256=manifest_sha,encoder_fingerprint=fingerprint,
        original_revision=step['revision'],raw_sample_index=step['raw_sample_range'][0],
        native_state_sha256=_digest(raw),menu_sha256=_digest(menu),packed_sha256=packed_sha256(packed),
        source_hashes=dict(source_hashes or {}),archived_feature_witness=witness)
    return sample,provenance
