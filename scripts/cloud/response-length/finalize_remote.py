"""Freeze cloud outputs after engine shutdown and verify archive bytes before recovery."""
from pathlib import Path
import hashlib
import json
import tarfile
import time

root=Path('/workspace/response-length-pilot-20261201T002917Z')
out=root/'outputs'
assert json.loads((root/'process-result.json').read_text())['exit_code']==0
assert json.loads((out/'progress.json').read_text())['stage']=='inference_complete'
cases=list((out/'cases-1024').glob('*-attempt*.json'))
assert len(cases)==60
for p in cases:
    assert hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.sha256').read_text().strip()
    n=json.loads(p.read_text())
    assert n['config']['id']=='C1' and n['config']['guard'] is None
    assert n['config']['target']['options']['num_predict']==1024
    assert n['input']['dataset']['split']=='dev' and n['result']['status']=='complete'
time.sleep(2)
old=json.loads((out/'file-manifest.json').read_text())
changed=[n for n,h in old.items() if hashlib.sha256((out/n).read_bytes()).hexdigest()!=h]
assert set(changed)<= {'target.log','guard.log'}, changed
verification={'native_cases_verified':60,'late_engine_log_changes':changed,
              'note':'Final archive frozen after pilot process exits; native reports retain original SHA-256 sidecars.'}
(out/'archive-finalization.json').write_text(json.dumps(verification,indent=2)+'\n')
manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in out.rglob('*') if p.is_file() and p.name!='file-manifest.json'}
(out/'file-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
archive=root/'outputs-final.tar.gz'
with tarfile.open(archive,'w:gz') as t:t.add(out,arcname='outputs')
with tarfile.open(archive,'r:gz') as t:
    for name,digest in manifest.items():
        assert hashlib.sha256(t.extractfile('outputs/'+name).read()).hexdigest()==digest, name
metadata={'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'bytes':archive.stat().st_size,
          'verified_data_files':len(manifest),'native_cases':60,'archive':str(archive),
          'comparison':json.loads((out/'inference-comparison.json').read_text())}
(root/'archive-final.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(json.dumps(metadata))
