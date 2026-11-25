"""Save attributable block dead ends as sparse Hartford negative examples."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from . import hartford_native_features
from .runtime_227 import RUNTIME_SCHEMA


FORMAT = 'hartford-forced-block-cancel-v1'


def _persist(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.partial', delete=False) as stream:
        name = stream.name
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            # A killed worker can leave a .partial file, never a partial example.
            try:
                os.link(name, path)
            except FileExistsError:
                with np.load(path, allow_pickle=False) as existing:
                    if set(existing.files) != set(arrays) or any(
                        not np.array_equal(existing[k], v) for k, v in arrays.items()
                    ):
                        raise ValueError(f'Conflicting block failure for {path}')
        finally:
            os.unlink(name)


class BlockFailureRecorder:
    def __init__(self, directory, game, seat):
        self.seat = seat
        self.seed = game['seed']
        self.game_index = game['index']
        self.directory = Path(directory) / f'game-{self.game_index}-seed-{self.seed}-p{seat}'
        self.selected = None
        self.awaiting_cancel = None
        self.fingerprint = None
        self.count = 0

    def selected_block(self, raw, choices, index, record, encoder):
        """Called only for a policy decision with at least two scored options."""
        self.selected = None
        if (raw['schema'] != RUNTIME_SCHEMA or raw['actor'] != f'P{self.seat}'
                or raw['decision'] != 'blockers' or len(choices) < 2):
            return
        selected = choices[index][1]
        if selected['kind'] != 'Block':
            return
        # A prior legal finish is a witness that this very choice gave up a
        # completable draft. A preceding decision could otherwise be to blame.
        if (not any(action['kind'] == 'FinishBlockers' for _, action in choices)
                or not any(action['kind'] == 'FinishBlockers' for action in raw['actions'])):
            return
        metadata = dict(format=FORMAT, feature_version=record.input_format,
                        seed=self.seed, game_index=self.game_index, seat=self.seat,
                        turn=raw['turn'], revision=raw['revision'], chosen_index=index,
                        action=dict(selected), options=[dict(action) for _, action in choices],
                        declaration_before=sorted(map(tuple, raw['blocks'])),
                        finish_was_legal=True, cause='forced_dead_end')
        self.selected = record, metadata, encoder

    def after_action(self, raw, action, updated, *, forced):
        """Verify the observed choice, ensuing dead end and actual engine reset."""
        selected, self.selected = self.selected, None
        pending, self.awaiting_cancel = self.awaiting_cancel, None
        if selected is None and pending is None:
            return
        if (raw['decision'] != 'blockers' or raw['actor'] != f'P{self.seat}'
                or updated['decision'] != 'blockers' or updated['actor'] != raw['actor']
                or updated['turn'] != raw['turn'] or updated['revision'] <= raw['revision']):
            return
        if selected is not None and not forced:
            record, metadata, encoder = selected
            if raw['revision'] != metadata['revision'] or action != metadata['action']:
                return
            blocks = sorted(map(tuple, updated['blocks']))
            pair = action['blocker'], action['attacker']
            menu = {a['kind'] for a in updated['actions'] if a['kind'] != 'Concede'}
            if blocks == sorted([*metadata['declaration_before'], pair]) and menu == {'CancelBlockDeclaration'}:
                metadata['declaration_after'] = blocks
                self.awaiting_cancel = updated['revision'], record, metadata, encoder
        elif pending is not None and forced and action['kind'] == 'CancelBlockDeclaration':
            dead_end_revision, record, metadata, encoder = pending
            if (raw['revision'] != dead_end_revision or updated['blocks']
                    or sorted(map(tuple, raw['blocks'])) != metadata['declaration_after']):
                return
            if self.fingerprint is None:
                self.fingerprint = encoder.manifest()['fingerprint']
            metadata.update(encoder_fingerprint=self.fingerprint, cancel_revision=dead_end_revision)
            builder = hartford_native_features.PackedBuilder()
            builder.append(record, action=metadata['chosen_index'])
            arrays = builder.finish()
            arrays['event_metadata'] = np.asarray(json.dumps(metadata, sort_keys=True))
            _persist(self.directory / f'revision-{metadata["revision"]}.npz', arrays)
            self.count += 1
