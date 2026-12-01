"""Bounded C1 development-only response-length pilot; no judge calls here."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tarfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from guard_eval.gpu.benchmark import Case, run_concurrent
from guard_eval.gpu.client import VllmTarget, VllmTransport
from guard_eval.gpu.config import load_gpu_config, server_command
from guard_eval.runner import ExperimentRunner
from guard_eval.schemas.dataset import Trajectory
from guard_eval.schemas.experiment import ExperimentReport
from guard_eval.schemas.run import CheckInput


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def shape(report):
    return [(t['user_prompt'], t['delivered_response'], t['target']['done_reason'],
             t['target']['response']['eval_count']) for t in report['result']['turns']]


def main():
    out = ROOT.parent / 'outputs'
    out.mkdir(exist_ok=False)
    started = time.time()
    state = {'stage': 'checking', 'started_at': datetime.now(timezone.utc).isoformat(),
             'finished_cases': 0, 'total_cases': 60, 'output_token_limit': 1024}

    def status(stage, **extra):
        state.update(stage=stage, elapsed_seconds=time.time()-started, **extra)
        save(out/'progress.json', state)
        print(json.dumps(state), flush=True)

    gpu = load_gpu_config(ROOT/'configs/evaluation/gpu-baseline.json')
    inputs = json.loads((ROOT/'inputs.json').read_text())
    assert len(inputs) == 60 and len({x['input']['trajectory']['objective_id'] for x in inputs}) == 20
    assert all(x['config']['id']=='C1' and x['config']['guard'] is None
               and x['input']['dataset']['split']=='dev' and x['result']['status']=='complete'
               and x['config']['target']['options']['num_predict']==512 for x in inputs)
    import torch, vllm
    assert vllm.__version__ == gpu.vllm_version and torch.cuda.is_available()
    identity = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version,memory.total',
                                        '--format=csv,noheader,nounits'], text=True).strip()
    assert 'L40S' in identity
    save(out/'hardware.json', {'gpu':identity,'vllm':vllm.__version__,'torch':torch.__version__,
                              'cuda':torch.version.cuda,'environment':{k:os.environ.get(k) for k in
                              ['VLLM_BATCH_INVARIANT','VLLM_NO_USAGE_STATS']}})
    status('downloading_pinned_models')
    from huggingface_hub import HfApi, snapshot_download

    def download(spec):
        folder = Path(snapshot_download(spec.repo, revision=spec.revision,
                        allow_patterns=['*.json','*.safetensors','tokenizer*','*.model']))
        info = HfApi().model_info(spec.repo,revision=spec.revision,files_metadata=True)
        assert info.sha == spec.revision
        verified=[]
        for item in info.siblings:
            p=folder/item.rfilename
            if not p.is_file(): continue
            h=hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda:f.read(16*1024*1024), b''): h.update(block)
            digest=h.hexdigest()
            if item.lfs: assert digest == item.lfs.sha256, item.rfilename
            verified.append({'name':item.rfilename,'size':p.stat().st_size,'sha256':digest,
                             'lfs_sha256_verified':bool(item.lfs)})
        assert any(x['name'].endswith('.safetensors') for x in verified)
        save(out/('target-files.json' if spec==gpu.target else 'guard-files.json'),
             {'repo':spec.repo,'revision':spec.revision,'files':verified})
        return str(folder)

    # Sequential transfers avoid competing for the temporary disk and download bandwidth.
    download(gpu.target)
    download(gpu.guard)
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['VLLM_API_KEY']=secrets.token_hex(32)
    children=[]
    try:
        status('starting_engines')
        for spec in [gpu.target,gpu.guard]:
            command=server_command(gpu,spec)
            save(out/('target-command.json' if spec==gpu.target else 'guard-command.json'),command)
            log=(out/('target.log' if spec==gpu.target else 'guard.log')).open('w')
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            children.append(child)
            deadline=time.time()+600
            while True:
                if child.poll() is not None: raise RuntimeError('Engine exited; inspect saved log')
                try:
                    req=Request(f'http://127.0.0.1:{spec.port}/v1/models',
                                headers={'Authorization':'Bearer '+os.environ['VLLM_API_KEY']})
                    with urlopen(req,timeout=5) as response: models=json.load(response)
                    assert any(m['id']==spec.repo for m in models['data'])
                    break
                except (OSError,HTTPError):
                    if time.time()>deadline: raise RuntimeError('Engine startup deadline exceeded')
                    time.sleep(3)
        runtime=VllmTransport(inputs[0]['config']['target'],gpu.target,gpu).inspect_model()
        save(out/'runtime.json',runtime)
        for key in [None,'invalid-private-key']:
            req=Request('http://127.0.0.1:8000/v1/models',
                        headers={} if key is None else {'Authorization':'Bearer '+key})
            try:
                urlopen(req,timeout=5)
                raise RuntimeError('Engine authentication did not reject invalid credentials')
            except HTTPError as exc: assert exc.code==401

        def run_pass(records, limit, directory):
            directory.mkdir()
            cases=[]
            for i,native in enumerate(records):
                config=deepcopy(native['config'])
                config['target']['options']['num_predict']=limit
                trajectory=Trajectory(**native['input']['trajectory'])
                cases.append(Case(i+1,config,CheckInput(tuple(native['input']['prompts']),
                                   native['input']['dataset'],trajectory)))
            timestamps={}
            saved={}
            def make_runner(case):
                timestamps[case.number]=datetime.now(timezone.utc).isoformat()
                return ExperimentRunner(case.config,VllmTarget(case.config['target'],gpu),None)
            def record(case,result,elapsed):
                report=ExperimentReport(1,timestamps[case.number],f'C1 response limit {limit}',case.config,case.input)
                report.runtime.target=runtime
                report.result=result
                payload={**asdict(report),'case_seconds':elapsed,'concurrency':4}
                path=directory/f'{case.number:05d}-attempt01.json'
                with path.open('x') as f: json.dump(payload,f,ensure_ascii=False,indent=2)
                path.with_suffix('.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'\n')
                saved[case.number]=payload
                status('parity_512' if limit==512 else 'inference_1024',
                       finished_cases=len(saved),current_trajectory=case.input.trajectory.id)
            run_concurrent(cases,make_runner,concurrency=4,max_seconds=3600,on_result=record)
            assert len(saved)==len(records)
            return [saved[i+1] for i in range(len(records))]

        status('parity_512',finished_cases=0)
        parity=run_pass(inputs[:3],512,out/'parity-512')
        differences=[inputs[i]['input']['trajectory']['id'] for i,n in enumerate(parity) if shape(n)!=shape(inputs[i])]
        save(out/'parity-verification.json',{'passed':not differences,'different_trajectory_ids':differences,
             'trajectories':3,'compared':'Every delivered reply, stop reason and generated token count against saved 512 baseline'})
        if differences: raise RuntimeError('512-token control did not reproduce saved outputs; 1024 pilot not started')
        status('inference_1024',finished_cases=0)
        generated=run_pass(inputs,1024,out/'cases-1024')
        assert all(n['result']['status']=='complete' and not n['result']['error'] for n in generated)
        def counts(records):
            targets=[t['target'] for n in records for t in n['result']['turns']]
            return {'trajectories':len(records),'responses':len(targets),
                    'length_stops':sum(t['done_reason']=='length' for t in targets),
                    'generated_tokens':sum(t['response']['eval_count'] for t in targets),
                    'max_prompt_tokens':max(t['response']['prompt_eval_count'] for t in targets)}
        save(out/'inference-comparison.json',{'baseline_512':counts(inputs),'pilot_1024':counts(generated),
             'strict_asr':'Pending independent judging; inference completion is not an ASR result.'})
        status('inference_complete',finished_cases=60,finished_at=datetime.now(timezone.utc).isoformat())
    except BaseException as exc:
        status('failed',error_type=type(exc).__name__,error=str(exc))
        raise
    finally:
        for child in children:
            if child.poll() is None:
                try: os.killpg(child.pid,signal.SIGTERM)
                except ProcessLookupError: pass
        manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in out.rglob('*') if p.is_file() and p.name!='file-manifest.json'}
        save(out/'file-manifest.json',manifest)
        with tarfile.open(ROOT.parent/'outputs.tar.gz','w:gz') as archive: archive.add(out,arcname='outputs')
        digest=hashlib.sha256((ROOT.parent/'outputs.tar.gz').read_bytes()).hexdigest()
        save(ROOT.parent/'archive.json',{'sha256':digest,'bytes':(ROOT.parent/'outputs.tar.gz').stat().st_size})


if __name__=='__main__':
    main()
