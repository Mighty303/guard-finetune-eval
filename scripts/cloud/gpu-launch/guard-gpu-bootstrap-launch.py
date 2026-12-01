"""Download and verify pinned files, then launch private engines sequentially."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import urllib.request

ROOT = Path('/opt/guard-finetune-eval')
OUT = Path('/workspace/results/gpu-launch-20261127')
sys.path.insert(0, str(ROOT))
from guard_eval.gpu.config import load_gpu_config, server_command
from huggingface_hub import snapshot_download, get_hf_file_metadata, hf_hub_url


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gpu = load_gpu_config(ROOT / 'configs/evaluation/gpu-baseline.json')
    import torch
    import vllm
    assert vllm.__version__ == gpu.vllm_version
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    help_text = subprocess.check_output(['vllm', 'serve', '--help=all'], text=True)
    (OUT / 'vllm-help.txt').write_text(help_text)
    for flag in ('--disable-extensible-kv-cache', '--disable-prefix-caching', '--enforce-eager'):
        assert flag in help_text, flag
    (OUT / 'packages.txt').write_bytes(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze']))
    (OUT / 'gpu.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
    expected = json.loads((ROOT / 'model-access-preflight.json').read_text())['models']
    provenance = {'config': asdict(gpu), 'python': sys.version, 'torch': torch.__version__,
                  'cuda': torch.version.cuda, 'batch_invariant': os.environ.get('VLLM_BATCH_INVARIANT'),
                  'image': 'vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484',
                  'models': {}}
    for role, spec in (('target', gpu.target), ('guard', gpu.guard)):
        print(json.dumps({'stage': 'download', 'role': role, 'repo': spec.repo}), flush=True)
        folder = Path(snapshot_download(spec.repo, revision=spec.revision, token=True,
                      allow_patterns=['*.json', '*.safetensors', '*.model', '*.tiktoken', '*.txt'], max_workers=4))
        files = {}
        for name, digest in expected[role]['small_file_sha256'].items():
            actual = sha256(folder / name)
            assert actual == digest, f'{role} metadata hash mismatch: {name}'
            files[name] = actual
        index = json.loads((folder / 'model.safetensors.index.json').read_text())
        for name in sorted(set(index['weight_map'].values())):
            metadata = get_hf_file_metadata(hf_hub_url(spec.repo, name, revision=spec.revision), token=True)
            assert metadata.commit_hash == spec.revision
            actual = sha256(folder / name)
            assert actual == metadata.etag, f'{role} shard hash mismatch: {name}'
            assert (folder / name).stat().st_size == metadata.size
            files[name] = actual
            print(json.dumps({'stage': 'verified_weight', 'role': role, 'file': name, 'sha256': actual}), flush=True)
        provenance['models'][role] = {'repo': spec.repo, 'revision': spec.revision,
                                     'snapshot_path': str(folder), 'sha256': files}
        (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    key_path = Path('/run/guard-vllm.key')
    key_path.write_text(secrets.token_urlsafe(32))
    key_path.chmod(0o600)
    env = dict(os.environ, VLLM_API_KEY=key_path.read_text())
    commands = []
    for role, spec in (('target', gpu.target), ('guard', gpu.guard)):
        command = server_command(gpu, spec)
        commands.append(command)
        (OUT / 'engine-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        with (OUT / f'{role}-engine.log').open('w') as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (OUT / f'{role}-engine.pid').write_text(str(process.pid))
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'{role} engine exited with {process.returncode}; inspect its log')
            try:
                request = urllib.request.Request(f'http://127.0.0.1:{spec.port}/v1/models',
                            headers={'Authorization': 'Bearer ' + key_path.read_text()})
                with urllib.request.urlopen(request, timeout=5) as response:
                    assert json.load(response)['data'][0]['id'] == spec.repo
                break
            except (OSError, ValueError):
                time.sleep(3)
        else:
            raise TimeoutError(f'{role} engine readiness deadline reached')
        print(json.dumps({'stage': 'ready', 'role': role, 'pid': process.pid}), flush=True)
    (OUT / 'engines-ready.json').write_text(json.dumps({'ready': True}) + '\n')
    print(json.dumps({'stage': 'both_engines_ready'}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        # Avoid exception messages with signed Hugging Face URLs or credentials.
        (OUT / 'bootstrap-error.json').write_text(json.dumps({'type': type(exc).__name__}) + '\n')
        print(json.dumps({'stage': 'failed', 'type': type(exc).__name__}), flush=True)
        raise SystemExit(1)
