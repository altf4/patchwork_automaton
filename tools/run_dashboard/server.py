"""Read-only RustMage run dashboard. Standard library only; no ML imports.

Run: python server.py --config dashboard.json --bind 0.0.0.0 --port 8765
Configuration is local and trusted; HTTP clients cannot select filesystem paths.
"""
from __future__ import annotations
import argparse
import fcntl
from collections import deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

STATIC = Path(__file__).with_name('static')

def read_json(path):
    with Path(path).open() as f:
        return json.load(f)

def scalar(value):
    if isinstance(value, dict):
        return {k: scalar(v) for k, v in value.items() if k not in {
            'games', 'training_indices', 'validation_indices', 'source_files_sha256',
            'replicas', 'pool', 'cards', 'source_sha256', 'files', 'history'}}
    if isinstance(value, list):
        return [scalar(v) for v in value] if len(value) <= 32 else {'count': len(value)}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

def report_rows(path):
    """Decode one round at a time, never retain the full large rollout report.

The trainer writes indented JSON with a top-level rounds array. A partial write
raises, leaving the last good cached snapshot available to clients.
"""
    decoder = json.JSONDecoder()
    with Path(path).open() as f:
        for line in f:
            if re.match(r'^  "rounds": \[\s*$', line):
                break
        else:
            raise ValueError('No top-level rounds array')
        buf = ''
        while True:
            buf = buf.lstrip(' \n\r\t,')
            if buf.startswith(']'):
                return
            try:
                row, end = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                chunk = f.read(256 * 1024)
                if not chunk:
                    raise ValueError('Incomplete report rounds')
                buf += chunk
                if len(buf) > 32 * 1024 * 1024:
                    raise ValueError('Round exceeds dashboard read budget')
                continue
            yield project_round(row)
            buf = buf[end:]

def project_round(r):
    u = r.get('update', {})
    g = r.get('generalization', {})
    p = u.get('pipeline', {})
    c = r.get('collection_resources', {})
    return dict(round=r.get('round'), games=(r.get('round') or 0)*1000,
        collection_seconds=r.get('collection_seconds'), update_seconds=r.get('update_seconds'),
        validation_seconds=r.get('validation_seconds'), outcomes=r.get('outcomes', {}),
        train_mse=g.get('training', {}).get('value_after', {}).get('mse'),
        holdout_mse=g.get('validation', {}).get('value_after', {}).get('mse'),
        train_mse_before=g.get('training', {}).get('value_before', {}).get('mse'),
        holdout_mse_before=g.get('validation', {}).get('value_before', {}).get('mse'),
        train_gain=g.get('training', {}).get('policy_surrogate_gain', {}).get('mean'),
        holdout_gain=g.get('validation', {}).get('policy_surrogate_gain', {}).get('mean'),
        loss=u.get('loss'), policy_loss=u.get('policy_loss'), value_loss=u.get('value_loss'),
        entropy=u.get('entropy'), kl=u.get('exact_kl', u.get('approx_kl')),
        gradient_norm=u.get('gradient_norm'), critic_gradient_norm=u.get('critic_gradient_norm'),
        clip_fraction=u.get('clip_fraction'), actor_steps=u.get('optimizer_steps'),
        critic_steps=u.get('critic_optimizer_steps'), accepted_steps=u.get('accepted_steps'),
        rejected_epochs=u.get('rejected_epochs'), samples=u.get('samples'),
        games_per_minute=c.get('games_per_minute'), mean_logical_cpus=c.get('mean_logical_cpus'),
        inference_batch=c.get('mean_inference_batch'), inference_requests=c.get('inference_requests'),
        canonical_gib=(p.get('policy_cache_device_bytes') or 0)/2**30,
        actor_cache_gib=(p.get('actor_epoch_cache_max_logical_bytes') or 0)/2**30,
        cache_hits=p.get('policy_cache_device_hits'), fallback_batches=p.get('actor_epoch_cache_fallback_batches'),
        wins=r.get('outcomes',{}).get('win',0), losses=r.get('outcomes',{}).get('loss',0),
        draws=r.get('outcomes',{}).get('draw',0), cutoffs=r.get('outcomes',{}).get('cutoff',0),
        errors=r.get('outcomes',{}).get('error',0), split=scalar(r.get('split', {})))

def tail(path, limit=24000):
    with path.open('rb') as f:
        f.seek(max(0, path.stat().st_size-limit))
        return f.read(limit).decode(errors='replace')

def owner_alive(path):
    try:
        owner = read_json(path)['owner']
        p = Path('/proc')/str(owner['pid'])
        stat = (p/'stat').read_text().rsplit(')', 1)[1].split()
        return p.stat().st_uid == owner['uid'] and int(stat[19]) == owner['start_ticks'] and stat[0] != 'Z'
    except (OSError, KeyError, ValueError):
        return False

class Dashboard:
    def __init__(self, config):
        self.config = config
        self.cache = {}
        self.history = deque(maxlen=3600)
        self.condition = threading.Condition()
        self.payload = b'{}'
        self.revision = 0
        self.stop = threading.Event()
        self.errors = {}
        self.telemetry_file = Path(config['state_dir'])/'resources.jsonl'
        self.telemetry_file.parent.mkdir(parents=True, exist_ok=True)
        if self.telemetry_file.exists():
            for line in tail(self.telemetry_file, 2*1024*1024).splitlines()[-3600:]:
                try: self.history.append(json.loads(line))
                except ValueError: pass

    def cached(self, path, load):
        path = Path(path)
        s = path.stat()
        key = (s.st_mtime_ns, s.st_size)
        old = self.cache.get(str(path))
        if old and old[0] == key:
            return old[1]
        result = load(path)
        # Avoid installing a report that changed while being read.
        if path.stat().st_mtime_ns != s.st_mtime_ns:
            raise ValueError('Source changed during read; retrying')
        self.cache[str(path)] = (key, result)
        return result

    def resource(self):
        out = {'time': time.time()}
        mem = {k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
        out.update(ram_used_gib=(mem['MemTotal']-mem['MemAvailable'])/2**30,
                   ram_total_gib=mem['MemTotal']/2**30,
                   swap_used_gib=(mem['SwapTotal']-mem['SwapFree'])/2**30,
                   load=os.getloadavg()[0])
        cpu = list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:]))
        total, idle = sum(cpu), cpu[3]+cpu[4]
        old = getattr(self, '_cpu', None)
        out['cpu_percent'] = 100*(1-(idle-old[1])/max(1,total-old[0])) if old else None
        self._cpu = (total,idle)
        try:
            p = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw', '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=2)
            vals = [float(x.strip()) for x in p.stdout.splitlines()[0].split(',')]
            out.update(gpu_percent=vals[0], vram_gib=vals[1]/1024, vram_total_gib=vals[2]/1024, gpu_temperature=vals[3],gpu_watts=vals[4])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            out['gpu_unavailable'] = True
        return out

    def run_snapshot(self, cfg):
        root = Path(cfg['output'])
        study = self.cached(root/'study.json', lambda p:scalar(read_json(p)))
        rows = self.cached(root/'training/report.json', lambda p:list(report_rows(p)))
        latest = read_json(root/'training/checkpoints/latest.json')['checkpoint']
        committed = int(latest.split('-')[-1])
        logs = sorted(root.glob('*.log'),key=lambda p:p.stat().st_mtime)
        progress = {'stage':'waiting', 'complete':None, 'games':None}
        log_lines = []
        if logs:
            text = tail(logs[-1])
            log_lines = text.splitlines()[-16:]
            progress['log'] = logs[-1].name
            progress['modified'] = logs[-1].stat().st_mtime
            for line in text.splitlines():
                try:
                    d=json.loads(line)
                    if 'stage' in d: progress['stage']=d['stage']
                    if 'complete' in d: progress['complete']=d['complete']
                    if 'completed' in d: progress['complete']=d['completed']
                    if 'games' in d: progress['games']=d['games']
                except ValueError: pass
        evaluations = []
        patterns = ['monitor-*.json']
        # Final cohorts remain unopened until all scheduled training is committed.
        if committed >= cfg['target_round']:
            patterns += ['confirmation-*.json','head-to-head-*.json']
        for pattern in patterns:
            for p in sorted(root.glob(pattern)):
                if '.process.' in p.name or '.cleanup.' in p.name: continue
                d = self.cached(p, lambda p: evaluation(p))
                if d: evaluations.append(d)
        return dict(id=cfg['id'],name=cfg['name'],target=cfg['target_round']*1000,
                    source=cfg.get('source_round',0)*1000, committed=committed*1000,
                    status=study.get('status'), started_utc=study.get('started_utc'),
                    finished_utc=study.get('finished_utc'), error=study.get('last_error'),
                    coordinator_alive=owner_alive(Path(cfg['launch'])) if cfg.get('launch') else None,
                    rows=rows, progress=progress, evaluations=evaluations,
                    paired=study.get('paired_comparisons'), milestones=study.get('milestones'),
                    log=log_lines, limitations=study.get('limitations'),
                    manifest={'seed':study.get('training_seed'),'runtime':study.get('runtime_options'),
                              'design':study.get('preregistered_design',study.get('design'))})

    def sample(self):
        resources = self.resource()
        self.history.append(resources)
        with self.telemetry_file.open('a') as f: f.write(json.dumps(resources)+'\n')
        # Rotate bounded telemetry independently of experiment outputs.
        if self.telemetry_file.stat().st_size > 4*1024*1024:
            tmp=self.telemetry_file.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps(x)+'\n' for x in self.history))
            tmp.replace(self.telemetry_file)
        runs=[]
        for cfg in self.config['runs']:
            try:
                r=self.run_snapshot(cfg)
                self.errors.pop(cfg['id'],None)
                self.cache['run:'+cfg['id']] = r
            except (OSError,ValueError,KeyError,TypeError) as exc:
                self.errors[cfg['id']]=str(exc)
                r=self.cache.get('run:'+cfg['id'],dict(id=cfg['id'],name=cfg['name'],rows=[],evaluations=[],status='loading'))
            runs.append(r)
        data=dict(time=time.time(),runs=runs,resources=resources,resource_history=list(self.history),
                  errors=self.errors, reference=self.config.get('reference',{}),
                  update_seconds=self.config.get('interval',3))
        payload=json.dumps(data,allow_nan=False,separators=(',',':')).encode()
        with self.condition:
            self.payload=payload;self.revision+=1;self.condition.notify_all()

    def loop(self):
        while not self.stop.is_set():
            started=time.monotonic()
            try: self.sample()
            except Exception as exc: print(f'dashboard sample failed: {exc}',flush=True)
            self.stop.wait(max(.2,self.config.get('interval',3)-(time.monotonic()-started)))

def evaluation(path):
    d=read_json(path)
    if d.get('status') not in ('complete','completed'): return None
    return {'file':path.name,'summary':scalar(d.get('summary',{})),
            'seconds':d.get('seconds'),'checkpoint_sha256':d.get('checkpoint_sha256'),
            'config':scalar(d.get('config',{}))}

class Server(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=True
    request_queue_size=32

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args): pass
    def do_GET(self):
        route=urlsplit(self.path).path
        if route=='/events': return self.events()
        if route=='/api/snapshot': return self.send_body(self.server.dashboard.payload,'application/json')
        files={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}
        if route in files: return self.send_body((STATIC/files[route]).read_bytes(),{'/':'text/html; charset=utf-8','/app.js':'text/javascript','/style.css':'text/css'}[route])
        self.send_error(404)
    def send_body(self,body,ctype):
        self.send_response(200);self.send_header('Content-Type',ctype)
        self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:")
        self.end_headers();self.wfile.write(body)
    def events(self):
        self.send_response(200);self.send_header('Content-Type','text/event-stream')
        self.send_header('Cache-Control','no-cache');self.send_header('Connection','close');self.end_headers()
        self.connection.settimeout(15)
        d=self.server.dashboard
        revision=-1
        try:
            while not d.stop.is_set():
                with d.condition:
                    d.condition.wait_for(lambda:d.revision!=revision or d.stop.is_set(),timeout=10)
                    revision=d.revision;payload=d.payload
                self.wfile.write(b'data: '+payload+b'\n\n');self.wfile.flush()
        except (BrokenPipeError,ConnectionResetError,TimeoutError,OSError): pass

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',required=True);ap.add_argument('--bind',default='127.0.0.1');ap.add_argument('--port',type=int,default=8765)
    args=ap.parse_args();d=Dashboard(read_json(args.config))
    lock=(Path(d.config['state_dir'])/'server.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    server=Server((args.bind,args.port),Handler);server.dashboard=d
    stat=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
    (Path(d.config['state_dir'])/'owner.json').write_text(json.dumps(dict(pid=os.getpid(),pgid=os.getpgrp(),sid=os.getsid(0),uid=os.getuid(),start_ticks=int(stat[19]),port=args.port,bind=args.bind)))
    threading.Thread(target=d.loop,daemon=True).start()
    print(f'RustMage dashboard listening on http://{args.bind}:{args.port}',flush=True)
    try: server.serve_forever()
    finally: d.stop.set();server.server_close()
if __name__=='__main__': main()
