"""Serve a read-only progress dashboard for the Control + 10× curriculum experiment."""
import argparse
from collections import Counter
from contextlib import closing
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
from threading import Lock
import time
from urllib.parse import urlsplit

from archive_control_curriculum import cutoff_counts, published_counts


CONTROL = 'eaca3a61820373b32fa03c23dd661b01d38fe33e828bf87399777477c625de02'
PARTS = ('training', 'validation', 'test')
STAGES = ('generating', 'packing', 'training', 'evaluating', 'complete')


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}


def generation(root):
    manifest = read(root / 'data/full/manifest.json')
    quotas = dict(training=10000, validation=100, test=100)
    counts = {}
    cutoff = False
    if manifest:
        quotas = manifest['challenge']['quotas']
        counts = published_counts(root, manifest)
        cutoff = 'cutoff_sha256' in manifest['production']
    elif (db := root / 'data/progress.sqlite').is_file():
        with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True, timeout=.5)) as connection:
            connection.execute('BEGIN')
            tables = {t[0] for t in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if {'records','protocol'} <= tables and (spec := connection.execute('SELECT spec FROM protocol').fetchone()):
                config = json.loads(spec[0])
                quotas = dict(training=config['full_training'], validation=config['validation'], test=config['test'])
                counts = {family: {key: 0 for key in PARTS} for family in config['families']}
                # The generator's covering cell index holds every column in this query.
                for name, part, n in connection.execute(
                        "SELECT family,part,count(*) FROM records WHERE stage IN ('pilot','full') GROUP BY family,part"):
                    counts[name][part] = n
                if (receipt := read(root / 'data/cutoff.json')):
                    if counts != cutoff_counts(receipt, config['families'], quotas):
                        raise ValueError('The live ledger disagrees with its generation cutoff')
                    cutoff = True
    totals = {key: sum(values[key] for values in counts.values()) for key in PARTS}
    return dict(published=bool(manifest), cutoff=cutoff, routines=counts, quotas=quotas, totals=totals,
                targets={k: v * (len(counts) or 38) for k, v in quotas.items()})


@lru_cache(maxsize=2)
def packed_manifest(path, mtime_ns):
    data = read(path)
    return dict(published=True, parents=sum(len(s['parents']) for s in data['shards'])
                + sum(data['parents_without_labels'].values()), decisions=sum(s['samples'] for s in data['shards']),
                shards=len(data['shards']))


def packing(root):
    p = root / 'packed/dataset.json'
    if p.is_file():
        return packed_manifest(p, p.stat().st_mtime_ns)
    log = root / 'pipeline.log'
    if log.is_file():
        with log.open('rb') as f:
            f.seek(max(0, f.seek(0, 2)-65536))
            matches = re.findall(rb'Native replay and encoding verified for ([\d,]+) of ([\d,]+) parents', f.read())
            if matches:
                done, total = (int(v.replace(b',', b'')) for v in matches[-1])
                return dict(published=False, parents=done, target=total)
    return dict(published=False, parents=None)


def training(root):
    directory = root / 'supervised'
    plan = read(directory / 'protocol.json')
    selection = read(directory / 'selection.json')
    progress = read(directory / 'mixed/progress.json')
    selected = selection.get('winner', {}) if selection.get('status') == 'selected' else {}
    checkpoint = selected.get('model_sha256')
    return dict(selected=bool(checkpoint), checkpoint=checkpoint, updates=selected.get('update', progress.get('update')),
                target_updates=plan.get('updates'), parents=plan.get('distinct_training_parents'),
                decisions=plan.get('distinct_tactical_rows'), presentations=plan.get('tactical_presentations'),
                completed_presentations=plan.get('tactical_presentations') if checkpoint else progress.get('tactical_presentations'),
                completed_parents=plan.get('distinct_training_parents') if checkpoint else progress.get('distinct_training_parents'),
                minimum=plan.get('min_tactical_presentations', 1106690),
                baseline=selection.get('baseline',{}).get('tactical',{}).get('family_macro'),
                final=selected.get('tactical',{}).get('family_macro'))


def weighted_target(root, candidate):
    recipe = read(root / 'protocol.json')
    target = recipe['weighted_panel_games'] if recipe else 1000
    if (type(target) is not int or target < 4 or target % 4
            or recipe.get('control_sha256', CONTROL) != CONTROL):
        raise ValueError('Invalid weighted comparison target or Control checkpoint')
    evaluation = read(root / 'head-to-head/protocol.json')
    if evaluation and (evaluation['opponent_checkpoint_sha256'] != CONTROL
                       or evaluation['learner_checkpoint_sha256'] != candidate
                       or evaluation.get('weighted_panel_games', target) != target
                       or evaluation['deal_sha256']['weighted'] != recipe['deals_sha256']['weighted']):
        raise ValueError('The weighted comparison differs from the registered protocol')
    return target


# Keep every immutable game receipt in the 10,000-game comparison across refreshes.
@lru_cache(maxsize=16384)
def game_result(path, mtime_ns, size, candidate):
    row = read(path)
    if (row.get('opponent_checkpoint_sha256') != CONTROL or row.get('learner_checkpoint_sha256') != candidate
            or row.get('evaluation_pool', 'weighted') != 'weighted'
            or path.name != f"game-{row.get('index', -1):06d}.json"):
        raise ValueError('An evaluation receipt has a different checkpoint or game identity')
    if row.get('adjudicated') or row.get('reason') or row.get('status') not in ('win','loss','draw'):
        return 'unscored'
    if row.get('draw'):
        return 'draws'
    return 'wins' if row['learner_won'] else 'losses'


def panel(directory, candidate, target):
    summary = read(directory / 'summary.json')
    if summary:
        if (not candidate or summary.get('learner_checkpoint_sha256') != candidate
                or summary.get('opponent_checkpoint_sha256') != CONTROL or summary.get('opponent_name') != 'Control'
                or summary.get('panel', 'weighted') != 'weighted'):
            raise ValueError('The final evaluation is for different checkpoints')
        s = summary['overall']
        natural = s['wins'] + s['losses'] + s['draws']
        if (s['scheduled'] != target or s.get('natural', natural) != natural or natural + s['skipped'] > target):
            raise ValueError('The final weighted result disagrees with its registered game count')
        return dict(final=True, target=target, completed=s['scheduled'], wins=s['wins'], losses=s['losses'],
                    draws=s['draws'], skipped=s['skipped'], score=s['natural_score'], ci=s['natural_score_ci95'])
    counts = Counter()
    skipped = 0
    if candidate:
        for path in (directory / 'results').glob('game-*.json'):
            st = path.stat()
            kind = game_result(path, st.st_mtime_ns, st.st_size, candidate)
            counts[kind] += 1
            if kind == 'unscored' and (directory / 'skipped' / path.name).is_file():
                skipped += 1
    scored = counts['wins']+counts['losses']+counts['draws']
    if sum(counts.values()) > target:
        raise ValueError('The live weighted evaluation exceeds its registered game count')
    return dict(final=False, target=target, completed=sum(counts.values()), skipped=skipped, wins=counts['wins'],
                losses=counts['losses'], draws=counts['draws'], ci=None,
                score=(counts['wins']+.5*counts['draws'])/scored if scored else None)


def snapshot(root):
    pipeline = read(root/'pipeline-status.json')
    generated, packed, trained = generation(root), packing(root), training(root)
    weighted = panel(root/'head-to-head/weighted', trained['checkpoint'], weighted_target(root, trained['checkpoint']))
    stage = pipeline.get('stage')
    if stage not in STAGES:
        stage = ('evaluating' if trained['selected'] else 'training' if packed['published']
                 else 'packing' if generated['published'] else 'generating')
    complete = read(root/'completion.json').get('success') is True and weighted['final']
    status = 'complete' if complete else pipeline.get('status', 'running' if generated['routines'] else 'pending')
    return dict(experiment='Experiment G', observed_unix=time.time(), stage='complete' if complete else stage,
                status=status, generation=generated, packing=packed, training=trained, panels={'weighted': weighted})


def run(root, bind, port):
    page = Path(__file__).with_name('control_curriculum_progress.html').read_bytes()
    lock = Lock()
    expires = 0.
    cached = b''

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.respond()

        def do_HEAD(self):
            self.respond(head=True)

        def respond(self, head=False):
            nonlocal cached, expires
            path = urlsplit(self.path).path
            if path in ('/', '/index.html'):
                body, mime, code = page, 'text/html; charset=utf-8', 200
            elif path == '/status.json':
                mime, code = 'application/json', 200
                try:
                    with lock:
                        if time.monotonic() >= expires:
                            cached = json.dumps(snapshot(root), allow_nan=False).encode()
                            expires = time.monotonic()+5
                        body = cached
                except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
                    self.log_error('Could not read progress: %s', exc)
                    body, code = b'{"error":"Progress data temporarily unavailable"}', 503
            else:
                self.send_error(404)
                return
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            if not head:
                self.wfile.write(body)
    with ThreadingHTTPServer((bind, port), Handler) as server:
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--bind', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    run(args.run_root.resolve(strict=True), args.bind, args.port)
