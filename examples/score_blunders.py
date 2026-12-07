"""Measure blunders in a held-back collection of control-game-v1 JSONL recordings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zlib

from patchwork_automaton.replay.blunder_metrics import summarize_blunders

try:
    from orjson import loads
except ImportError:
    from json import loads


class InvalidRecording(ValueError):
    pass


def records(stream):
    for line in stream:
        try:
            row = loads(line)
        except (ValueError, UnicodeDecodeError) as exc:
            raise InvalidRecording('Invalid JSON record') from exc
        if not isinstance(row, dict):
            raise InvalidRecording('Expected an object record')
        yield row


def game_evidence(stream, scheduled, tracker):
    source = records(stream)
    header = next(source, {})
    if header.get('type') != 'header' or header.get('schema') != 'control-game-v1':
        raise InvalidRecording('Missing control-game-v1 header')
    game = header.get('game', {})
    identity = ('index', 'seed', 'learner_seat')
    if (not isinstance(game, dict)
            or any(key not in game or (key in scheduled and scheduled[key] != game[key]) for key in identity)):
        raise InvalidRecording('Recording does not match the scheduled game')
    frame_count = action_count = 0
    ended = terminal = False
    result = None
    for record in source:
        if result is not None:
            raise InvalidRecording('Unexpected record after the game result')
        if record.get('type') == 'result':
            result = record.get('result')
            if not isinstance(result, dict) or any(result.get(key) != game[key] for key in identity):
                raise InvalidRecording('Game result does not match the header')
            continue
        if ended or record.get('type') != 'frame' or record.get('seq') != frame_count:
            raise InvalidRecording('Missing or out-of-order frame')
        kind, actor, moves = record.get('source'), record.get('actor'), record.get('actions')
        ended = kind == 'endpoint'
        if (kind not in ('policy', 'guard', 'automatic', 'endpoint') or not isinstance(moves, list)
                or (ended and moves) or (not ended and (actor not in ('P0', 'P1') or not moves))):
            raise InvalidRecording('Missing action or control source')
        viewer = actor or 'P0'
        raw = record.get(viewer.lower())
        if (not isinstance(raw, dict) or raw.get('viewer') != viewer or raw.get('actor') != actor
                or not isinstance(raw.get('objects'), list) or not isinstance(raw.get('actions'), list)):
            raise InvalidRecording('Missing acting-seat native observation')
        if any(not isinstance(move, dict) or not isinstance(move.get('kind'), str) for move in moves):
            raise InvalidRecording('Invalid native action')
        try:
            tracker.observe(raw, source=kind, actions=moves, seq=frame_count)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise InvalidRecording(f'Unrepresentable frame {frame_count}: {exc}') from exc
        frame_count += 1
        action_count += len(moves)
        terminal = bool(raw.get('outcome'))
    if result is None:
        raise InvalidRecording('Missing final game result')
    row = {key: result[key] for key in (*identity, 'status', 'adjudicated', 'reason') if key in result}
    if not result.get('adjudicated') and result.get('status') in ('win', 'loss', 'draw'):
        if not (ended and terminal):
            raise InvalidRecording('Missing terminal native observation')
        if 'decisions' in result and result['decisions'] != action_count:
            raise InvalidRecording('Recorded action count differs from the native result')
    return dict(row, frames=frame_count, blunders=tracker.result())


def score_recording(job):
    from patchwork_automaton.replay.game_blunders import GameBlunders
    path, scheduled = job
    try:
        with gzip.open(path, 'rb') as stream:
            return game_evidence(stream, scheduled, GameBlunders())
    except (OSError, EOFError, zlib.error, InvalidRecording) as exc:
        return dict(scheduled, recording_error=str(exc))


def scheduled_recordings(capture):
    is_root = (capture / 'games').is_dir() or (capture / 'schedule.json').is_file()
    recordings = capture / 'games' if is_root else capture
    root = recordings.parent
    schedule = root / 'schedule.json'
    paths = {}
    for path in recordings.glob('game-*.jsonl.gz'):
        index = int(path.name.split('-', 1)[1].split('.', 1)[0])
        if index in paths:
            raise ValueError(f'Duplicate recording for game {index}')
        paths[index] = path
    if schedule.is_file():
        scheduled = json.loads(schedule.read_bytes())
        games = {row['index']: row for row in scheduled}
        if len(games) != len(scheduled) or paths.keys() - games.keys():
            raise ValueError('Duplicate or unscheduled recording index')
    else:
        games = {index: {'index': index} for index in paths}
    if not games:
        raise ValueError(f'No scheduled games or game-*.jsonl.gz recordings under {capture}')
    for index in sorted(games):
        path = paths.get(index, recordings / f'game-{index:06d}.jsonl.gz')
        scheduled = {key: games[index][key] for key in ('index', 'seed', 'learner_seat') if key in games[index]}
        yield path, scheduled


def write_report(rows, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: row['index'])
    report = summarize_blunders(rows)
    # Publish only complete files. The summary binds the exact per-game evidence.
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=output, delete=False) as staged:
        for row in rows:
            game = summarize_blunders([row])
            counts = {name: game[name]['total'] for name in ('learner', 'opponent', 'table')}
            output_row = dict(row, blunder_counts=counts if game['coverage']['scored_games'] else None)
            line = (json.dumps(output_row, sort_keys=True, allow_nan=False) + '\n').encode()
            staged.write(line)
            digest.update(line)
    os.replace(staged.name, output / 'games.jsonl')
    report['games_sha256'] = digest.hexdigest()
    with NamedTemporaryFile(dir=output, mode='w', delete=False) as staged:
        json.dump(report, staged, sort_keys=True, indent=2, allow_nan=False)
        staged.write('\n')
    os.replace(staged.name, output / 'summary.json')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path, help='Capture root or its games/ directory')
    parser.add_argument('--output', type=Path, required=True, help='Directory for summary.json and games.jsonl')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    jobs = list(scheduled_recordings(args.capture))
    if args.workers == 1:
        report = write_report(map(score_recording, jobs), args.output)
    else:
        with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
            report = write_report(pool.map(score_recording, jobs), args.output)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
