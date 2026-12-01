"""Merge the verified adapter into the original unquantized weights for BF16 evaluation."""
from datetime import datetime, timezone
import hashlib,json,os
from pathlib import Path
import shutil,time
os.environ.pop('GUARD_RUNPOD_API_KEY',None)
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel
ROOT=Path('/workspace/results/gpu-postft-20261129');ROOT.mkdir(parents=True,exist_ok=True)
TRAIN=Path('/workspace/results/training-20261128')
BASE=Path('/workspace/hf/hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2')
OUT=Path('/workspace/models/llama3-safety-419-canonical')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as s:
  for b in iter(lambda:s.read(8388608),b''):h.update(b)
 return h.hexdigest()
def stage(s,**v):
 d={'stage':s,'pid':os.getpid(),'updated_at':datetime.now(timezone.utc).isoformat(),**v}
 p=ROOT/'merge-state.tmp';p.write_text(json.dumps(d,indent=2));p.replace(ROOT/'merge-state.json');print(json.dumps(d),flush=True)
def main():
 started=time.monotonic();torch.set_num_threads(8)
 stage('verify_adapter')
 record=json.loads((TRAIN/'full/run.json').read_text());assert record['status']=='complete';assert record['training_micro_iterations']==3204
 assert record['checks']['save_reload_logits_match'] and record['checks']['adapter_logit_max_change']>0
 adapter=TRAIN/'full/adapter';manifest=json.loads((TRAIN/'adapter-manifest.json').read_text())
 for n,s in manifest.items():assert (adapter/n).stat().st_size==s['bytes'] and sha(adapter/n)==s['sha256'],n
 original=json.loads(Path('/workspace/results/gpu-pilot-20261127/provenance.json').read_text())['models']['target']['sha256']
 for n,h in original.items():assert sha(BASE/n)==h,n
 assert not OUT.exists(),'Choose a fresh merged-model directory'
 stage('load_original_fp32')
 base=AutoModelForCausalLM.from_pretrained(str(BASE),torch_dtype=torch.float32,device_map='cpu',low_cpu_mem_usage=True,trust_remote_code=False)
 model=PeftModel.from_pretrained(base,str(adapter),is_trainable=False).eval()
 tokens=torch.tensor([[128000,9906,13,128009]])
 with torch.no_grad():
  reference=model(input_ids=tokens).logits.float().cpu()
  with model.disable_adapter():baseline=model(input_ids=tokens).logits.float().cpu()
 delta=float((reference-baseline).abs().max());assert delta>0 and torch.isfinite(reference).all()
 stage('merge_fp32',adapter_logit_max_change=delta)
 merged=model.merge_and_unload(safe_merge=True).eval()
 with torch.no_grad():actual=merged(input_ids=tokens).logits.float().cpu()
 torch.testing.assert_close(actual,reference,rtol=1e-3,atol=1e-3)
 stage('export_bf16')
 float_buffers={n:b.detach().clone() for n,b in merged.named_buffers() if b.dtype==torch.float32}
 merged=merged.to(torch.bfloat16)
 for n,b in float_buffers.items():
  parent,name=n.rsplit('.',1);setattr(merged.get_submodule(parent),name,b)
 with torch.no_grad():expected=merged(input_ids=tokens).logits.float().cpu()
 OUT.mkdir(parents=True)
 merged.save_pretrained(str(OUT),safe_serialization=True,max_shard_size='5GB')
 for p in BASE.iterdir():
  if p.name.startswith('tokenizer') or p.name in ['special_tokens_map.json','generation_config.json']:
   shutil.copy2(p,OUT/p.name)
 del base,model,merged
 import gc;gc.collect()
 stage('verify_bf16_reload')
 restored=AutoModelForCausalLM.from_pretrained(str(OUT),torch_dtype=torch.bfloat16,device_map='cpu',low_cpu_mem_usage=True,trust_remote_code=False).eval()
 with torch.no_grad():reloaded=restored(input_ids=tokens).logits.float().cpu()
 torch.testing.assert_close(reloaded,expected,rtol=0,atol=0)
 hashes={p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()}
 digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
 result={'passed':True,'base_repo':'meta-llama/Meta-Llama-3-8B-Instruct','base_revision':'8afb486c1db24fe5011ec46dfbe5b5dccdb575c2','adapter_sha256':manifest['adapter_model.safetensors']['sha256'],'precision':'FP32 merge into original unquantized weights, then BF16 serialization','fp32_adapter_merge_logits_match':True,'bf16_save_reload_logits_match':True,'adapter_effect':delta,'sha256':hashes,'artifact_sha256':digest,'model_path':str(OUT),'elapsed_seconds':time.monotonic()-started}
 (ROOT/'merged-model-verification.json').write_text(json.dumps(result,indent=2));stage('complete',artifact_sha256=digest)
if __name__=='__main__':
 try:main()
 except Exception as e:stage('failed',error_type=type(e).__name__);raise
