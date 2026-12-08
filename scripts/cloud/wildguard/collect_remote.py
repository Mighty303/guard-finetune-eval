"""Poll authenticated results, verify and summarize locally, then acknowledge the copy."""

import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.wildguard_replay import aggregate


def main(config_path):
    config = json.loads(Path(config_path).read_text())
    destination = Path(config['destination'])
    destination.mkdir(parents=True, exist_ok=False)
    state_file = destination.parent / 'remote-run-status.json'

    def fetch(path, body=None):
        request = Request(config['origin'] + path, data=body,
                          headers={'X-WildGuard-Token': config['token'], 'User-Agent': 'Mozilla/5.0'})
        return urlopen(request, timeout=45)

    while time.time() < config['deadline'] + 120:
        try:
            with fetch('/status') as response:
                state = json.load(response)
            state['checked_at_unix'] = time.time()
            state_file.write_text(json.dumps(state, indent=2) + '\n')
            print(json.dumps(state), flush=True)
            if state['ready']:
                break
            if state['stage'] == 'failed':
                raise RuntimeError('GPU collection failed; preserve the remote checkpoint.')
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            print(json.dumps({'poll_error': type(exc).__name__}), flush=True)
        time.sleep(30)
    else:
        raise TimeoutError('Result retrieval deadline reached.')
    with fetch('/archive') as response:
        body = response.read()
        expected = response.headers['X-Content-SHA256']
    digest = hashlib.sha256(body).hexdigest()
    if digest != expected:
        raise ValueError('Downloaded archive checksum mismatch.')
    archive = destination / 'wildguard-results.tar.gz'
    archive.write_bytes(body)
    with tarfile.open(archive) as stream:
        stream.extractall(destination, filter='data')
    run_dir = destination / 'wildguard/run'
    summary = aggregate(Path(config['packet']), run_dir)
    if summary['missing_requests'] or summary['parsing_errors'] or not summary['all_classifications_complete']:
        raise ValueError('Classification errors retained locally; leave remote evidence available.')
    state = {'stage': 'downloaded_verified_summarized', 'pod_id': config['pod_id'],
             'archive_sha256': digest, 'local_run_dir': str(run_dir), **summary}
    state_file.write_text(json.dumps(state, indent=2) + '\n')
    with fetch('/ack', digest.encode()) as response:
        state['acknowledged'] = json.load(response)
    state_file.write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
