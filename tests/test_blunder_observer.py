from types import SimpleNamespace

from patchwork_automaton.replay.blunder_observer import BlunderObserver


def test_measurement_failure_preserves_the_result_and_cannot_become_a_zero_blunder_game():
    class FailingTracker:
        def observe(self, raw, **options):
            raise ValueError('unexpected diagnostic shape')

        def result(self):
            raise AssertionError('Incomplete evidence cannot be summarized')

    observer = BlunderObserver()
    observer.tracker = FailingTracker()
    raw = {'actor': 'P1'}
    observer.observe(raw, 'policy', [{'kind': 'Pass'}])
    row = {'status': 'win', 'winner_seat': 0}
    observer.finish(row, [SimpleNamespace(native=raw), SimpleNamespace(native=raw)])
    assert row == {'status': 'win', 'winner_seat': 0, 'blunder_error': {
        'seq': 0, 'type': 'ValueError', 'message': 'unexpected diagnostic shape'}}


def test_last_observation_of_a_natural_game_is_included_even_without_another_action():
    observer = BlunderObserver()
    captured = []

    class Tracker:
        def observe(self, raw, **options):
            captured.append((raw, options))

        def result(self):
            return {'version': 1, 'events': []}

    observer.tracker = Tracker()
    observer.observe({'actor': 'P0'}, 'automatic', [{'kind': 'PayMana'}])
    views = [SimpleNamespace(native={'viewer': seat, 'actor': 'P1'}) for seat in ('P0', 'P1')]
    row = {'status': 'draw'}
    observer.finish(row, views)
    assert [opts['seq'] for _, opts in captured] == [0, 1]
    assert captured[-1] == (views[1].native, {'source': 'endpoint', 'actions': (), 'seq': 1})
    assert row['blunders'] == {'version': 1, 'events': []}
