"""Passive measurements at the committed native-action boundary."""
from ..backends.rustmage import _plain
from .game_blunders import GameBlunders


class BlunderObserver:
    def __init__(self):
        self.tracker = GameBlunders(native_combat=True)
        self.sequence = 0
        self.error = None

    def prepare(self, raw, source, actions, native_game):
        if self.error is None:
            try:
                self.tracker.prepare(raw, source=source, actions=actions, seq=self.sequence, native_game=native_game)
            except Exception as exc:
                self.error = dict(seq=self.sequence, type=type(exc).__name__, message=str(exc))

    def observe(self, raw, source, actions):
        if self.error is None:
            try:
                self.tracker.observe(raw, source=source, actions=actions, seq=self.sequence)
            except Exception as exc:
                # A diagnostic failure must not adjudicate a game or count a partial trace as zero.
                self.error = dict(seq=self.sequence, type=type(exc).__name__, message=str(exc))
        self.sequence += 1

    def finish(self, row, views):
        if views is None or row['status'] == 'error':
            return
        native = views[0].native
        if native.get('actor') == 'P1':
            native = views[1].native
        self.observe(native, 'endpoint', ())
        if self.error is None:
            try:
                row['blunders'] = _plain(self.tracker.result())
            except Exception as exc:
                self.error = dict(seq=self.sequence, type=type(exc).__name__, message=str(exc))
        if self.error is not None:
            row['blunder_error'] = self.error
