"""Admission and checkpoint provenance for the standard procedural pre-training stage."""
import json
from pathlib import Path

from .cache_hartford_native import digest
from .hartford_native_features import VERSION
from .precomputed_curriculum import (
    ARCHIVE_SHA256, DATASET_SHA256, ENCODER_FINGERPRINT, ENCODER_PARENT_SHA256, SOURCE_SHA256,
)

PROMOTED_POLICY = '1c1cc22996a644d3c5bf3c62fd56cb0778850da5704508b2bbfa821a4483e783'
PROMOTED_MANIFEST = '0c7ef5c6a981dc4e11ea804d66369503a837702ac3113620aa405a88f2d056ff'
REPLAY_SHA256 = 'eb224ec1a6a3cd8a2ebe48c9998017bd963a33da474ba5712ddd1f325c7536b5'
PARENTS_PER_ROUTINE = 10_000
PRESENTATIONS = 1_106_690
UPDATES = 9_825


def completion_receipt(policy_sha, manifest_sha, stage_parent_sha):
    return dict(completed=True, archive_receipt_sha256=ARCHIVE_SHA256, dataset_sha256=DATASET_SHA256,
                policy_sha256=policy_sha, manifest_sha256=manifest_sha, parent_sha256=stage_parent_sha,
                updates=UPDATES)


def prior_pretraining(parent, policy_sha, manifest_sha):
    """Recognize the promotion, a stage output, or a registered descendant with bound provenance."""
    manifest = json.loads(parent.with_suffix('.manifest.json').read_bytes())
    if manifest.get('representation') != VERSION or manifest.get('fingerprint') != ENCODER_FINGERPRINT:
        raise ValueError('The starting checkpoint and saved curriculum use different feature contracts')
    registered = registered_pretraining(parent, policy_sha, manifest_sha)
    if registered is not None:
        return registered
    # Unpackaged PPO checkpoints record the initialization in state.json.
    # The run's committed checkpoint inventory binds the state to the weights.
    where = parent.parent
    if parent.name != 'policy.keras' or where.parent.name != 'checkpoints' or not (where/'state.json').is_file():
        return None
    state = json.loads((where/'state.json').read_bytes())
    cfg = state.get('config', {})
    origin_sha = cfg.get('parent_sha256')
    if origin_sha is None or not cfg.get('parent'):
        return None
    origin = Path(cfg['parent'])
    if origin_sha != PROMOTED_POLICY and (not origin.is_file() or digest(origin) != origin_sha):
        return None  # A movable Control alias may now refer to a later release.
    trained = registered_pretraining(origin, origin_sha, cfg['parent_manifest_sha256'])
    if trained is None:
        return None
    report = json.loads((where.parent.parent/'report.json').read_bytes())
    files = report['checkpoints'][str(state['round'])]
    if (files.get('policy.keras') != policy_sha or files.get('policy.manifest.json') != manifest_sha
            or files.get('state.json') != digest(where/'state.json')):
        raise ValueError('PPO descendant differs from its committed checkpoint receipt')
    return dict(trained, policy_sha256=policy_sha, manifest_sha256=manifest_sha)


def registered_pretraining(parent, policy_sha, manifest_sha):
    if policy_sha == PROMOTED_POLICY:
        if manifest_sha != PROMOTED_MANIFEST:
            raise ValueError('The promoted Control checkpoint has a different model manifest')
        return completion_receipt(policy_sha, manifest_sha, ENCODER_PARENT_SHA256)
    sidecar = parent.with_suffix('.pretraining.json')
    if sidecar.exists():
        receipt = json.loads(sidecar.read_bytes())
        expected = completion_receipt(policy_sha, manifest_sha, receipt['parent_sha256'])
        if 'supplement' in receipt:
            from .etb_pretraining import supplement_receipt
            item = receipt['supplement']
            if not isinstance(item, dict) or not item.get('parent_sha256'):
                raise ValueError('Invalid supplement provenance')
            expected['supplement'] = supplement_receipt(item['parent_sha256'])
        if receipt != expected:
            raise ValueError('Checkpoint or pre-training receipt differs from the completed Control stage')
        return expected
    card_path = parent.parent / 'base-model.json'
    if card_path.exists():
        card = json.loads(card_path.read_bytes())
        if card.get('checkpoint') != parent.name:
            return None
        stage = card.get('pretraining', {})
        certified_base = stage.get('completed') is True and stage.get('dataset_sha256') == DATASET_SHA256
        if certified_base:
            if stage.get('archive_receipt_sha256') != ARCHIVE_SHA256 or stage.get('updates') != UPDATES:
                raise ValueError('Model card pre-training provenance differs from the Control curriculum')
            stage_parent = stage['parent_sha256']
        elif card.get('parent_sha256') == PROMOTED_POLICY:
            stage_parent = ENCODER_PARENT_SHA256
        else:
            return None
        if (card['files'].get(parent.name) != policy_sha
                or card['files'].get(parent.with_suffix('.manifest.json').name) != manifest_sha):
            raise ValueError('Pre-trained checkpoint differs from the registered model card')
        prior = completion_receipt(policy_sha, manifest_sha, stage_parent)
        if certified_base and 'supplement' in stage:
            from .etb_pretraining import supplement_receipt
            item = stage['supplement']
            if not isinstance(item, dict) or not item.get('parent_sha256') or item != supplement_receipt(item['parent_sha256']):
                raise ValueError('Registered model card has invalid supplement provenance')
            prior['supplement'] = item
        return prior
    return None


def admit_pack(path, packed, replay):
    """Unscored solver labels may be reused with another actor on the identical encoder."""
    if (digest(path) != DATASET_SHA256 or packed.get('source_manifest_sha256') != SOURCE_SHA256
            or packed.get('checkpoint_sha256') != ENCODER_PARENT_SHA256 or packed.get('scored_partitions') != []
            or packed.get('representation') != VERSION or replay.get('representation') != VERSION
            or packed.get('encoder_fingerprint') != ENCODER_FINGERPRINT
            or replay['encoder']['fingerprint'] != ENCODER_FINGERPRINT):
        raise ValueError('Standard pre-training requires the sealed unscored curriculum and its replay encoder')
