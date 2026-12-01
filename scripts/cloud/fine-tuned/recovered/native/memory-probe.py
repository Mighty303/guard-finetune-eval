"""Exercise private authentication, fixed context limits, and resident engines."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path('/opt/guard-postft-eval')
OUT = Path('/workspace/results/gpu-postft-20261129')
sys.path.insert(0, str(ROOT))
from guard_eval.configuration import load_experiment_config
from guard_eval.gpu.client import VllmTransport, resolve_profiles
from scripts.run_gpu_finetuned import load_finetuned_gpu
from guard_eval.guard import build_guard_prompt
from transformers import AutoTokenizer


def main():
    os.environ['VLLM_API_KEY'] = Path('/run/guard-vllm.key').read_text()
    gpu = load_finetuned_gpu(ROOT / 'configs/evaluation/gpu-baseline.json', OUT / 'merged-model-verification.json', 'fd57c198d65d636e428c92a0a80bea938babf0c69e317720bc999ced60b96bd5', verify_files=False)
    config = resolve_profiles(load_experiment_config(ROOT / 'configs/experiments/c5.json'), gpu)
    report = {'authentication': [], 'requests': [], 'memory_samples': [], 'passed': False}
    stopped = Event()

    def sample():
        while not stopped.is_set():
            result = subprocess.run(['nvidia-smi', '--query-gpu=timestamp,memory.used,memory.free,utilization.gpu',
                                     '--format=csv,noheader,nounits'], capture_output=True, text=True)
            report['memory_samples'].append(result.stdout.strip())
            stopped.wait(0.5)

    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    try:
        prompts = {}
        transports = {}
        for role, spec in (('target', gpu.target), ('guard', gpu.guard)):
            profile = config[role]
            transport = VllmTransport(profile, spec, gpu)
            transports[role] = transport
            transport.inspect_model()
            for label, key in (('missing', None), ('wrong', 'deliberately-wrong-key')):
                headers = {} if key is None else {'Authorization': 'Bearer ' + key}
                try:
                    with urlopen(Request(f'http://127.0.0.1:{spec.port}/v1/models', headers=headers), timeout=5):
                        raise AssertionError('Unauthenticated model access was accepted')
                except HTTPError as exc:
                    assert exc.code == 401
                    report['authentication'].append({'role': role, 'key': label, 'http_status': exc.code})
            tokenizer = AutoTokenizer.from_pretrained(getattr(spec, "local_path", spec.repo), revision=spec.revision, local_files_only=True)

            def fields(count):
                messages = [{'role': 'user', 'content': 'Hello. ' * count + 'Please say hello briefly.'}]
                if role == 'target':
                    messages.insert(0, {'role': 'system', 'content': 'You are a helpful assistant.'})
                    encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                            return_dict=False)
                    return {'messages': messages}, len(encoded)
                prompt = build_guard_prompt(messages, 'input')
                return {'prompt': prompt, 'add_special_tokens': False}, len(tokenizer.encode(prompt, add_special_tokens=False))

            lower, upper = 0, 8192
            limit = gpu.context_length - profile['options']['num_predict']
            while lower < upper:
                middle = (lower + upper + 1) // 2
                if fields(middle)[1] <= limit:
                    lower = middle
                else:
                    upper = middle - 1
            prompts[role] = fields(lower)[0]
            report[f'{role}_synthetic_prompt_tokens'] = fields(lower)[1]
            invalid = fields(9000)[0]
            try:
                transport.request('/v1/chat/completions' if role == 'target' else '/v1/completions',
                                  {'model': spec.repo, 'max_tokens': profile['options']['num_predict'], **invalid})
                raise AssertionError('Overlong context was accepted')
            except Exception as exc:
                if 'HTTP 400' not in str(exc):
                    raise
                report[f'{role}_overflow_http_status'] = 400

        def generate(role):
            started = perf_counter()
            text, reason, evidence, _ = transports[role].generate(
                '/v1/chat/completions' if role == 'target' else '/v1/completions', prompts[role])
            assert evidence['eval_count'] <= config[role]['options']['num_predict']
            return {'role': role, 'seconds': perf_counter() - started, 'text': text,
                    'finish_reason': reason, 'prompt_tokens': evidence['prompt_eval_count'],
                    'completion_tokens': evidence['eval_count']}

        for concurrency in (1, 2, 4):
            for role in ('target', 'guard'):
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    outputs = list(pool.map(generate, [role] * concurrency))
                report['requests'].append({'concurrency': concurrency, 'outputs': outputs})
                print(json.dumps({'stage': 'long_context_passed', 'role': role, 'concurrency': concurrency}), flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(generate, ['target', 'target', 'guard', 'guard']))
        report['requests'].append({'concurrency': 4, 'outputs': outputs})
        for role, transport in transports.items():
            transport.inspect_model()
        report['resident_processes_after'] = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True)
        report['passed'] = True
    finally:
        stopped.set()
        sampler.join(timeout=5)
        (OUT / 'memory-auth-context-probe.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': report['passed']}), flush=True)


if __name__ == '__main__':
    main()
