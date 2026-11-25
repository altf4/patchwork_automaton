"""Immutable receipts for observed backups and sparse examples for attributed policy decisions."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .block_failure_records import _persist
from .hartford_native_features import PackedBuilder
from .runtime_227 import RUNTIME_SCHEMA


FORMAT = 'hartford-backup-event-v2'
FAMILIES = ('spell', 'ability', 'special_action', 'attack', 'block', 'unknown')
ATTRIBUTIONS = ('attempt_start', 'payment_choice', 'attempt_choice', 'declaration_choice',
                'failed_branch_choice')
STAGED_FAMILIES = ('spell', 'ability', 'special_action')


def recovery_action(action):
    kind = action['kind']
    return (kind.startswith(('Cancel', 'Undo', 'Abort')) or 'Rollback' in kind
            or kind.startswith('Reset') or kind == 'Concede')


def attributable_option(options, index):
    selected = options[index]
    if not any(other != selected for other in options):
        return False
    if not recovery_action(selected):
        return True
    # A choice between two retention/restoration routes is compulsory recovery.
    # A voluntary cancel with a real continuation available is a policy choice.
    return (selected['kind'].startswith(('Abort', 'Cancel', 'Undo', 'Reset'))
            and any(not recovery_action(other) for other in options))


def explicit_reset(meta):
    evidence = meta['evidence']
    witness = evidence.get('native_reset') or {}
    if (not witness.get('before_decision') or not witness.get('after_decision')
            or witness.get('before_revision') != meta['before_revision']
            or witness.get('after_revision') != meta['committed_revision']):
        return False
    kind = meta['recovery_action']['kind']
    if kind == 'ResetCostSelection':
        attempt = witness.get('before_attempt_id')
        return type(attempt) is int and attempt == witness.get('after_attempt_id')
    if kind.startswith(('Cancel', 'Abort', 'Undo', 'Reset')):
        return True
    # Recovery continuations can be committed several decisions after the abort.
    return (kind == 'ChooseManaRollback' and type(evidence.get('attempt_id')) is int
            and witness.get('opened_attempt_id') == evidence['attempt_id']
            and witness.get('restored_attempt_id') != evidence['attempt_id'] and any(
        step['revision'] == witness.get('abort_revision') and step['action'] == witness.get('abort_action')
        and step['action']['kind'].startswith('Abort')
        for step in evidence.get('prefix', [])))


@dataclass(frozen=True)
class PolicySelection:
    revision: int
    actor: str
    turn: int
    decision: str
    options: tuple
    index: int
    record: object
    encoder: object


def validate_attribution(meta):
    """Check recorded scope, seat, decision and native rollback evidence again at load time."""
    family = meta['family']
    attribution = meta['attribution']
    index = meta['chosen_index']
    options = meta['options']
    evidence = meta['evidence']
    if (family not in FAMILIES or attribution not in ATTRIBUTIONS
            or not isinstance(meta['cause'], str) or not meta['cause']
            or meta['actor'] != f"P{meta['seat']}" or meta['seat'] not in (0, 1)
            or not (0 <= meta['revision'] == meta['causal_revision']
                    <= meta['before_revision'] < meta['committed_revision'])
            or type(index) is not int or not 0 <= index < len(options)
            or meta['action'] != options[index] or not attributable_option(options, index)):
        raise ValueError('Invalid causal policy selection for backup')
    if recovery_action(meta['action']):
        immediate = (meta['forced'] is False and meta['before_revision'] == meta['revision']
                     and meta['recovery_action'] == meta['action'])
        delayed = (evidence.get('selected_recovery_revision') == meta['revision']
                   and evidence.get('requested_action') == meta['action'])
        if not (immediate or delayed):
            raise ValueError('An unavoidable recovery is not a selected negative example')
    rev = meta['revision']
    if (rev not in evidence.get('abandoned_revisions', []) or rev in evidence.get('retained_revisions', [])
            or rev in evidence.get('uncertain_revisions', [])):
        raise ValueError('Backup label lacks an abandoned action or belongs to a retained or unresolved action')
    choice = next((s for s in evidence.get('prefix', []) if s['revision'] == rev), None)
    if (not choice or choice['actor'] != meta['actor'] or choice['forced'] or choice['stage'] == 'recover'):
        raise ValueError('Causal choice differs from the witnessed selectable native prefix')
    factors = choice.get('factors') or []
    if factors:
        if (choice.get('selected_option') != meta['action']
                or not any(factor['index'] == index and factor['options'] == options for factor in factors)
                or choice['requested'] != (evidence.get('requested_action') or choice['action'])):
            raise ValueError('Causal factor differs from the scored action menu')
    elif choice['choices'] != len(options) or choice['requested'] != meta['action']:
        raise ValueError('Causal option differs from the scored action menu')
    outcome = evidence.get('native_outcome') or {}
    committed = (type(evidence.get('attempt_id')) is int and outcome.get('outcome') == 'failed'
                 and outcome.get('player') == meta['actor'] and outcome.get('attempt_id') == evidence['attempt_id'])
    if family in STAGED_FAMILIES:
        if attribution == 'declaration_choice' or not (committed or explicit_reset(meta)):
            raise ValueError('Staged backup requires its own committed native failure or reset')
    elif family == 'unknown':
        if not (committed or explicit_reset(meta)):
            raise ValueError('Unclassified backup label requires a witnessed native failure or reset')
    elif (not committed and not explicit_reset(meta) and
          (evidence.get('restored_declaration') is None and not evidence.get('combat_payment_witness'))):
        raise ValueError('Combat backup requires a witnessed declaration or payment reset')


def _receipt(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.partial', delete=False) as stream:
        try:
            stream.write(content)
            stream.flush()
            try:
                os.link(stream.name, path)
            except FileExistsError:
                if path.read_bytes() != content:
                    raise ValueError(f'Conflicting backup receipt for {path}')
        finally:
            os.unlink(stream.name)


class BackupFailureRecorder:
    def __init__(self, directory, game, seat):
        self.seat = seat
        self.seed = game['seed']
        self.game_index = game['index']
        self.directory = Path(directory) / f'game-{self.game_index}-seed-{self.seed}-p{seat}'
        self.fingerprint = None

    def snapshot(self, raw, choices, index, record, encoder):
        """Keep the actual model menu and original features before applying its choice."""
        if (raw['schema'] != RUNTIME_SCHEMA or raw['actor'] != f'P{self.seat}'
                or isinstance(index, bool) or not isinstance(index, (int, np.integer))
                or not 0 <= index < len(choices)):
            return None
        options = tuple(dict(a) for _, a in choices)
        if not attributable_option(options, index):
            return None
        return PolicySelection(raw['revision'], raw['actor'], raw['turn'], raw['decision'],
                               options, int(index), record, encoder)

    def record_backup(self, *, family, cause, before, after, action, forced,
                      selection=None, attribution=None, evidence=None):
        """Write a receipt for every backup and pack a label only with specific causal evidence."""
        evidence = {} if evidence is None else evidence
        attempt_id = evidence.get('attempt_id')
        if (family not in FAMILIES or not isinstance(cause, str) or not cause
                or before['schema'] != RUNTIME_SCHEMA or after['schema'] != RUNTIME_SCHEMA
                or before['revision'] >= after['revision'] or type(forced) is not bool
                or (attempt_id is not None and type(attempt_id) is not int)
                or (selection is None) != (attribution is None)):
            raise ValueError('Invalid backup event or incomplete attribution')
        stem = f"backup-{after['revision']}-{family}-{attempt_id if attempt_id is not None else 'none'}"
        event = dict(format=FORMAT, seed=self.seed, game_index=self.game_index, seat=self.seat,
                     before_revision=before['revision'], committed_revision=after['revision'],
                     family=family, cause=cause, forced=forced, recovery_action=dict(action),
                     attribution=attribution, evidence=evidence, label_file=None, causal_revision=None)
        if selection is not None:
            event.update(label_file=stem + '.npz', causal_revision=selection.revision)
            if self.fingerprint is None:
                self.fingerprint = selection.encoder.manifest()['fingerprint']
            meta = dict(event, feature_version=selection.record.input_format,
                        encoder_fingerprint=self.fingerprint, revision=selection.revision,
                        turn=selection.turn, actor=selection.actor, decision=selection.decision,
                        options=list(selection.options), chosen_index=selection.index,
                        action=selection.options[selection.index])
            validate_attribution(meta)
            builder = PackedBuilder()
            builder.append(selection.record, action=selection.index)
            arrays = builder.finish()
            arrays['event_metadata'] = np.asarray(json.dumps(meta, sort_keys=True, allow_nan=False))
            _persist(self.directory / event['label_file'], arrays)
        _receipt(self.directory / (stem + '.json'), event)
        return selection is not None
