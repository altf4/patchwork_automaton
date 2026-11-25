"""Authenticated original policy samples from complete observed failed attempts."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .attempt_failure_trajectories import read_failure, incident_key
from .block_cancel_loss import join_packed
from .hartford_native_features import NativeEncoder
from .hartford_native_model import TensorStore


def _features(arrays):
    return {key:value for key,value in arrays.items() if not key.startswith('failure_')}


class AttemptFailureExamples:
    """Batch whole incidents; every incident has total sample weight one."""
    failed_attempts = True

    def __init__(self,descriptors,model,budget_bytes):
        self.fingerprint = NativeEncoder(model.native_cards).manifest()['fingerprint']
        self.budget = budget_bytes
        self.sources,self.incidents = [],set()
        self.versions,self.learner_hashes,self.games = set(),set(),set()
        self.causes = Counter()
        self.input_bytes = self.samples = 0
        self.native_decisions = self.factored_decisions = 0
        digest = hashlib.sha256()
        for row in descriptors:
            path = Path(row['path'])
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != row['sha256']:
                raise ValueError('Observed failure tensors changed after publication')
            arrays,meta = read_failure(path,self.fingerprint,payload)
            if (row['partition'] != 'training' or any(meta[k] != row[k] for k in
                    ('game_index','seed','seat','attempt_id','committed_revision','family','partition'))
                    or meta['source']['behavior_version'] != row['behavior_version']
                    or meta['source']['learner_checkpoint_sha256'] != row['learner_checkpoint_sha256']
                    or meta['source']['game_manifest_sha256'] != row['game_manifest_sha256']
                    or len(meta['steps']) != row['samples']):
                raise ValueError('Failed attempt belongs to another incident or frozen policy')
            sample_indices = [step['raw_sample_index'] for step in meta['steps']]
            factor_keys = [(step['revision'],step.get('factor_index',0)) for step in meta['steps']]
            if (any(type(index) is not int or index < 0 for index in sample_indices)
                    or sample_indices != sorted(set(sample_indices))
                    or factor_keys != sorted(set(factor_keys))):
                raise ValueError('Failed attempt repeats or reorders an original policy factor')
            decisions = Counter(step['revision'] for step in meta['steps'])
            receipt = path.with_suffix('.json').read_bytes()
            if (hashlib.sha256(receipt).hexdigest() != row['receipt_sha256']
                    or json.loads(receipt) != meta or meta['label_file'] != path.name):
                raise ValueError('Observed failure receipt differs from packed original segment')
            identity = incident_key(row['game_index'],row['seat'],row['attempt_id'],row['committed_revision'])
            if identity in self.incidents:
                raise ValueError('Observed failed attempt has more than one penalty')
            self.incidents.add(identity)
            size = sum(array.nbytes for array in arrays.values())
            if size > budget_bytes:
                raise ValueError('One observed failed attempt exceeds the input budget')
            self.sources.append((path,row['sha256'],size,len(meta['steps'])))
            self.input_bytes += size
            self.samples += len(meta['steps'])
            self.native_decisions += len(decisions)
            self.factored_decisions += sum(count > 1 for count in decisions.values())
            self.versions.add(row['behavior_version'])
            self.learner_hashes.add(row['learner_checkpoint_sha256'])
            self.games.add((row['seed'],row['game_index']))
            self.causes[meta['outcome']] += 1
            for key in ('sha256','receipt_sha256','game_manifest_sha256','learner_checkpoint_sha256'):
                value = bytes.fromhex(row[key])
                if len(value) != 32:
                    raise ValueError('Invalid observed failed-attempt descriptor hash')
                digest.update(value)
        if len(self.versions) != 1 or len(self.learner_hashes) != 1:
            raise ValueError('Failed attempts require one frozen policy version and checkpoint')
        self.count = len(self.incidents)
        self.digest = digest.hexdigest()
        self.epoch = None

    def select(self,epoch,batch_index,batches):
        if self.epoch != epoch:
            self.order = np.random.default_rng([int(self.digest[:16],16),epoch]).permutation(self.count).astype(np.int32)
            self.epoch = epoch
        return self.order[batch_index*self.count//batches:(batch_index+1)*self.count//batches]

    def chunks(self,ids,max_batch):
        start,used,samples = 0,0,0
        for i,index in enumerate(ids):
            size,n = self.sources[index][2:]
            if i > start and (samples+n > max_batch or used+size > self.budget):
                yield ids[start:i]
                start,used,samples = i,0,0
            used += size
            samples += n
        if start < len(ids):
            yield ids[start:]

    def batch(self,ids):
        parts,old,weights,owners,behavior = [],[],[],[],[]
        for owner,index in enumerate(ids):
            path,pinned,_,_ = self.sources[index]
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != pinned:
                raise ValueError('Observed failed-attempt source changed after admission')
            arrays,_ = read_failure(path,self.fingerprint,payload)
            parts.append(_features(arrays))
            old.append(arrays['failure_old_logp'])
            weights.append(arrays['failure_weights'])
            owners.extend([owner]*len(arrays['failure_old_logp']))
            behavior.append(arrays['failure_behavior_log_probs'])
        with tf.device('/CPU:0'):
            packed = join_packed(parts)
            batch = TensorStore(packed).batch(tf.range(len(owners)))
            batch.update(failure_old_logp=tf.convert_to_tensor(np.concatenate(old),tf.float32),
                failure_weights=tf.convert_to_tensor(np.concatenate(weights),tf.float32),
                failure_owner=tf.convert_to_tensor(owners,tf.int32),n_failures=tf.constant(len(ids),tf.int32),
                failure_behavior_log_probs=tf.convert_to_tensor(np.concatenate(behavior),tf.float32))
            return batch

    def describe(self):
        return dict(unique_events=self.count,sampled_choices=self.samples,games=len(self.games),
            native_decisions=self.native_decisions,factored_decisions=self.factored_decisions,
            input_bytes=self.input_bytes,storage='streamed',input_budget_bytes=self.budget,
            behavior_version=next(iter(self.versions)),learner_checkpoint_sha256=next(iter(self.learner_hashes)),
            descriptor_sha256=self.digest,by_cause=dict(sorted(self.causes.items())),
            loss='mean per incident negative-one clipped PPO',sample_weighting='uniform within incident')
