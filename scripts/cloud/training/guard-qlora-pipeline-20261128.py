"""Isolated, revision-pinned XTuner smoke followed by a bounded full run."""
from datetime import datetime, timezone
import hashlib, json, os
from pathlib import Path
import shutil, subprocess, sys, time
ROOT=Path('/workspace/guard-finetune-eval')
OUT=Path('/workspace/results/training-20261128')
ENV=Path('/workspace/xtuner-training-venv')
PYTHON=ENV/'bin/python'
STATE={'pid':os.getpid(),'started_at':datetime.now(timezone.utc).isoformat(),'selection':'final checkpoint after fixed three epochs; no Attack_600 test-score selection','evaluation_limitations':['Semantic overlap review remains pending; exact/lexical checks passed.','Full assistant-target semantic review remains pending; preserve published all-assistant supervision.','Post-training C6-C10 inference integration and GPT-4o judging remain separate.']}
def stage(name,**values):
 STATE.update(stage=name,updated_at=datetime.now(timezone.utc).isoformat(),**values)
 p=OUT/'pipeline-state.tmp';p.write_text(json.dumps(STATE,indent=2));p.replace(OUT/'pipeline-state.json')
 print(json.dumps({'stage':name,**values}),flush=True)
def run(args,name,env=None,cwd=None):
 stage(name)
 with (OUT/(name+'.log')).open('w') as log:
  p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,cwd=cwd)
  STATE['child_pid']=p.pid;stage(name)
  if p.wait()!=0:raise RuntimeError(name+' failed; inspect '+name+'.log')
def main():
 OUT.mkdir(exist_ok=True)
 # Prevent trainer/dependency children from inheriting cloud stop credentials.
 env=dict(os.environ);env.pop('GUARD_RUNPOD_API_KEY',None)
 env.update(UV_PYTHON_INSTALL_DIR='/workspace/python-training',UV_CACHE_DIR='/tmp/uv-training-cache',UV_NATIVE_TLS='true',DS_BUILD_OPS='0',PIP_DISABLE_PIP_VERSION_CHECK='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',WANDB_MODE='disabled')
 run(['uv','python','install','3.10'], 'python-install',env)
 run(['uv','venv','--python','3.10',str(ENV)],'venv-create',env)
 run(['uv','pip','install','--python',str(PYTHON),'setuptools==80.9.0','wheel','packaging','psutil','py-cpuinfo','ninja','pip'],'build-tools',env)
 run(['uv','pip','install','--python',str(PYTHON),'torch==2.4.1','torchvision==0.19.1','--index-url','https://download.pytorch.org/whl/cu121'],'torch-install',env)
 run(['uv','pip','install','--python',str(PYTHON),'--no-build-isolation','-r',str(ROOT/'requirements-training.txt')],'training-dependencies',env)
 run([str(PYTHON),'-m','pip','check'],'dependency-check',env)
 run(['apt-get','update','-qq'],'git-package-index',env)
 run(['apt-get','install','-y','--no-install-recommends','git'],'git-install',env)
 # Prepared data was transferred before baseline collection; native loader checks manifest hashes.
 data=ROOT/'data/training/prepared'
 assert (data/'train.jsonl').stat().st_size==47852770
 plan={'code_commit':'1d772684099839452ad1947d2a8a6d8d736e3a35','data_manifest_sha256':hashlib.sha256((data/'manifest.json').read_bytes()).hexdigest(),'config':json.loads((ROOT/'configs/training/llama3-8b.json').read_text()),'selection':STATE['selection'],'limitations':STATE['evaluation_limitations'],'image':'vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484'}
 (OUT/'training-plan.json').write_text(json.dumps(plan,indent=2))
 (OUT/'gpu.txt').write_bytes(subprocess.check_output(['nvidia-smi']))
 (OUT/'packages.txt').write_bytes(subprocess.check_output([str(PYTHON),'-m','pip','freeze'],env=env))
 common=[str(PYTHON),'-u',str(ROOT/'scripts/train_target.py'),'--data-dir',str(data)]
 run(common+['--mode','smoke','--output-dir',str(OUT/'gpu-smoke')],'gpu-smoke',env,ROOT)
 smoke=json.loads((OUT/'gpu-smoke/run.json').read_text())
 assert smoke['status']=='complete' and smoke['checks']['save_reload_logits_match']
 assert smoke['checks']['adapter_logit_max_change']>0
 assert smoke['training_micro_iterations']==3
 assert max(smoke['smoke_sequence_lengths'])==8192
 stats=smoke['tokenization']
 for k in ['truncated_dialogue_ids','final_reply_removed_ids','final_reply_partial_ids','no_supervised_tokens_ids']:assert not stats[k],k
 assert stats['source_dialogues']==5040
 # Conservative longest-packed-sequence estimate; no extra paid performance run.
 micro=stats['packed_sequences']*plan['config']['epochs']
 seconds=smoke['training_seconds']/3*micro*1.35+1800
 guard=json.loads((OUT/'watchdog-state.json').read_text())
 hours=(guard['deadline']-time.time())/3600
 affordable=(guard['balance_usd']-guard['credit_floor_usd'])/1.09
 stage('smoke-passed',estimated_training_seconds=seconds,estimated_training_cost_usd=seconds/3600*1.09,planned_micro_iterations=micro,peak_reserved_bytes=smoke['peak_reserved_bytes'])
 if seconds/3600>min(hours,affordable):raise RuntimeError('Conservative measured estimate exceeds bounded budget; full training not launched')
 run(common+['--mode','train','--output-dir',str(OUT/'full')],'training',env,ROOT)
 trained=json.loads((OUT/'full/run.json').read_text())
 assert trained['status']=='complete' and trained['checks']['save_reload_logits_match']
 assert trained['training_micro_iterations']==micro
 files={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in (OUT/'full/adapter').iterdir() if p.is_file()}
 assert 'adapter_model.safetensors' in files and 'adapter_config.json' in files
 (OUT/'adapter-manifest.json').write_text(json.dumps(files,indent=2))
 stage('complete',adapter=str(OUT/'full/adapter'),finished_at=datetime.now(timezone.utc).isoformat())
if __name__=='__main__':
 try:main()
 except Exception as exc:
  stage('failed',error_type=type(exc).__name__,error=str(exc));raise
