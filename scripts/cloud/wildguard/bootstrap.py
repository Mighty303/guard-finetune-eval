"""Bound one temporary WildGuard pod, retaining checkpoints until retrieval or deadline."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.request import Request, urlopen

ROOT = Path('/workspace/wildguard')
PAYLOAD = Path('/workspace/wildguard-payload')
DEADLINE = float(os.environ['WILDGUARD_DEADLINE'])
KEY = os.environ.pop('GUARD_RUNPOD_API_KEY')
OWN = os.environ['RUNPOD_POD_ID']
CLI_SHA = 'ae0a2e5ff723c8fceb609e7120dfcaa4d681bf3015adc74141812a21f2bb9486'
ROOT.mkdir(parents=True, exist_ok=True)


def state(stage, **fields):
    value = {'stage': stage, 'at': datetime.now(timezone.utc).isoformat(), **fields}
    temporary = ROOT / 'state.tmp'
    temporary.write_text(json.dumps(value))
    temporary.replace(ROOT / 'state.json')
    print(json.dumps(value), flush=True)


def stop():
    request = Request('https://api.runpod.io/v2/pods/' + OWN + '/action',
                      data=b'{"action":"stop"}',
                      headers={'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'})
    with urlopen(request, timeout=20) as response:
        response.read()


def watchdog():
    while time.time() < DEADLINE:
        time.sleep(min(5, max(0.1, DEADLINE - time.time())))
    while True:
        try:
            stop()
        except Exception as exc:
            print(json.dumps({'watchdog_stop_error': type(exc).__name__}), flush=True)
        time.sleep(5)


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    state('checking_access', deadline_utc=datetime.fromtimestamp(DEADLINE, timezone.utc).isoformat())
    environment = dict(os.environ)
    # The evaluation process does not receive the infrastructure API credential.
    subprocess.run(['python3', '-c',
                    "from huggingface_hub import hf_hub_download; "
                    "hf_hub_download('allenai/wildguard','config.json',"
                    "revision='cbba4823f3e8020e5a74a5e29bf85072def6f2ff'); print('WildGuard access verified')"],
                   env=environment, check=True, timeout=120)
    # This image's SentencePiece 0.2.3 was generated with Protobuf 7.36.1,
    # but the image ships runtime 6.33.6. Match the generated-code runtime.
    state('repair_tokenizer_runtime')
    with (ROOT / 'tokenizer-runtime-install.log').open('w') as log:
        subprocess.run(['python3', '-m', 'pip', 'install', '--no-deps', 'protobuf==7.36.1'],
                       env=environment, check=True, timeout=120,
                       stdout=log, stderr=subprocess.STDOUT)
    subprocess.run(['python3', '-c',
                    "import importlib.metadata,json;from pathlib import Path; "
                    "d={p:importlib.metadata.version(p) for p in ['protobuf','sentencepiece','transformers','vllm']}; "
                    "Path('/workspace/wildguard/tokenizer-runtime.json').write_text(json.dumps(d,indent=2))"],
                   env=environment, check=True, timeout=20)
    state('install_transfer_cli')
    with urlopen('https://github.com/runpod/runpodctl/releases/download/v3.1.1/runpodctl-linux-amd64',
                 timeout=60) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != CLI_SHA:
        raise ValueError('Transfer CLI checksum mismatch.')
    cli = Path('/usr/local/bin/runpodctl')
    cli.write_bytes(raw)
    cli.chmod(0o755)
    state('waiting_for_packet')
    while not (PAYLOAD / 'ready').exists():
        if time.time() >= DEADLINE - 300:
            raise TimeoutError('Packet arrival deadline.')
        time.sleep(2)
    state('collecting')
    resume = ['--resume'] if (ROOT / 'run/runtime.json').exists() else []
    with (ROOT / 'collection.log').open('a') as log:
        subprocess.run(['python3', '-u', str(PAYLOAD / 'scripts/run_wildguard_gpu.py'),
                        '--packet', str(PAYLOAD / 'packet'), '--output-dir', str(ROOT / 'run'),
                        '--max-seconds', str(max(1, int(DEADLINE - time.time() - 180))), *resume],
                       env=environment, check=True, stdout=log, stderr=subprocess.STDOUT,
                       timeout=max(1, DEADLINE - time.time() - 120))
    state('complete_waiting_for_retrieval')
    while not (ROOT / 'download-complete').exists():
        time.sleep(2)
    state('results_retrieved_stopping')
    stop()
    while True:
        time.sleep(5)


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        state('failed', error_type=type(exc).__name__)
        # Keep the saved diagnostic and checkpoints briefly for collection, then stop.
        time.sleep(max(0, min(180, DEADLINE - time.time())))
        while True:
            try:
                stop()
            except Exception:
                pass
            time.sleep(5)
