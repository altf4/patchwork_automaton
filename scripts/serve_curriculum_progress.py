"""Serve the live curriculum progress page from the experiment host."""
import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from curriculum_progress import snapshot


def run(args):
    page = Path(__file__).with_name('curriculum_progress.html').read_bytes()
    root = args.run_root.resolve(strict=True)
    lock = Lock()
    status = b''
    expires = 0.

    def current_status():
        nonlocal status, expires
        with lock:
            if monotonic() >= expires:
                data = snapshot(root, args.unit)
                status = json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
                expires = monotonic() + 5
            return status

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.respond(head=False)

        def do_HEAD(self):
            self.respond(head=True)

        def respond(self, *, head):
            path = urlsplit(self.path).path
            code = HTTPStatus.OK
            if path in ('/', '/index.html'):
                mime, body = 'text/html; charset=utf-8', page
            elif path == '/status.json':
                mime = 'application/json; charset=utf-8'
                try:
                    body = current_status()
                except (OSError, ValueError, KeyError, RuntimeError) as error:
                    self.log_error('Could not read experiment status: %s', error)
                    code = HTTPStatus.SERVICE_UNAVAILABLE
                    body = b'{"error":"Could not read the latest experiment status"}'
            elif path == '/favicon.ico':
                mime, body, code = 'image/x-icon', b'', HTTPStatus.NO_CONTENT
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            if not head and body:
                self.wfile.write(body)

    with ThreadingHTTPServer((args.bind, args.port), Handler) as server:
        print(f'Serving curriculum progress at http://{args.bind}:{server.server_port}/', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--unit', required=True, help='Experiment systemd user unit')
    parser.add_argument('--bind', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    run(parser.parse_args())
