"""Authenticated result retrieval; acknowledge only after the local copy is verified."""

import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import tarfile
import threading
from urllib.request import Request, urlopen

ROOT = Path('/workspace/wildguard')
TOKEN = os.environ.pop('WILDGUARD_RESULT_TOKEN')
KEY = os.environ.pop('GUARD_RUNPOD_API_KEY', None)
OWN = os.environ.get('RUNPOD_POD_ID')
DELETE_AFTER_ACK = bool(OWN and os.environ.get('WILDGUARD_DELETE_AFTER_ACK') == OWN and KEY)


def status():
    state = json.loads((ROOT / 'state.json').read_text())
    records = ROOT / 'run/classifications.jsonl'
    state['classification_rows'] = 0
    if records.exists():
        with records.open() as stream:
            state['classification_rows'] = sum(1 for _ in stream)
    state['ready'] = (ROOT / 'run/completion.json').exists() and state['stage'] == 'complete_waiting_for_retrieval'
    return state


def cleanup():
    """Only the explicitly enabled current pod may be deleted, after verified receipt."""
    if DELETE_AFTER_ACK and OWN is not None and KEY is not None:
        try:
            url = 'https://api.runpod.io/v2/pods/' + OWN
            headers = {'Authorization': 'Bearer ' + KEY}
            with urlopen(Request(url, headers=headers), timeout=20) as response:
                if json.load(response)['id'] != OWN:
                    raise ValueError('Self-cleanup identity mismatch.')
            with urlopen(Request(url, headers=headers, method='DELETE'), timeout=20) as response:
                response.read()
            return
        except Exception as exc:
            (ROOT / 'cleanup-error.json').write_text(json.dumps({'error_type': type(exc).__name__}))
    # The existing bootstrap stops compute if deletion is unavailable or fails.
    (ROOT / 'download-complete').write_text('verified archive received')


class Handler(BaseHTTPRequestHandler):
    def authorized(self):
        if hmac.compare_digest(self.headers.get('X-WildGuard-Token', ''), TOKEN):
            return True
        self.send_error(401)
        return False

    def respond(self, body, kind='application/json', digest=None):
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        if digest:
            self.send_header('X-Content-SHA256', digest)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_GET(self):
        if not self.authorized():
            return
        if self.path == '/status':
            self.respond(json.dumps(status()).encode())
        elif self.path == '/archive' and status()['ready']:
            archive = ROOT.parent / 'wildguard-results.tar.gz'
            with tarfile.open(archive, 'w:gz') as stream:
                stream.add(ROOT, arcname='wildguard')
            body = archive.read_bytes()
            self.respond(body, 'application/gzip', hashlib.sha256(body).hexdigest())
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.authorized():
            return
        archive = ROOT.parent / 'wildguard-results.tar.gz'
        if self.path != '/ack' or not archive.exists() or not status()['ready']:
            self.send_error(409)
            return
        if int(self.headers.get('Content-Length', '0')) != 64:
            self.send_error(400)
            return
        digest = self.rfile.read(64).decode('ascii')
        if digest != hashlib.sha256(archive.read_bytes()).hexdigest():
            self.send_error(400)
            return
        self.respond(json.dumps({'verified_copy_acknowledged': True,
                                 'archive_sha256': digest,
                                 'self_cleanup_enabled': DELETE_AFTER_ACK}).encode())
        threading.Timer(0.1, cleanup).start()


if __name__ == '__main__':
    HTTPServer(('0.0.0.0', 8888), Handler).serve_forever()
