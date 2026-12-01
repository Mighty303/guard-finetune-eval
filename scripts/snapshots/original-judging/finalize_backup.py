"""Preserve completed results, source, hashes and credential-free raw evidence."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile

base=Path(__file__).resolve().parent.parent
out=base/'full-live'
verification=json.loads((out/'completion-verification.json').read_text())
assert verification['complete'] and verification['judgment_errors_or_missing']==0
status=out/'STATUS.md'
if status.exists() and not (out/'credit-interruption-status.md').exists():
    shutil.copy2(status,out/'credit-interruption-status.md')
status.write_text((out/'RESULTS.md').read_text()+'\nThe earlier credit interruption was resolved; historical evidence is in credit-interruption-status.md and interruption-verification.json.\n')
(base/'CURRENT-RUN.md').write_text('# Completed original-prompt rejudging\n\nSee full-live/RESULTS.md for the final figures and full-live/completion-verification.json for verification. The earlier partial run resumed successfully after funding. Existing legacy-prompt result archives remain separate.\n')
selected=['prepared-plan','development-plan','development-live','full-live','verification.json','unchanged-xstest-judgments.jsonl','CURRENT-RUN.md']
paths=[]
for name in selected:
    path=base/name
    paths.extend(sorted(p for p in path.rglob('*') if p.is_file()) if path.is_dir() else [path])
manifest=[]
key=os.environ.get('OPENAI_API_KEY','').encode()
assert key
for path in paths:
    if path.name=='completed-file-manifest.json':
        continue
    raw=path.read_bytes()
    assert key not in raw, 'Credential found in output; refusing to archive.'
    manifest.append({'path':str(path.relative_to(base)),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()})
(out/'completed-file-manifest.json').write_text(json.dumps({'state':'complete','verified_at':datetime.now(timezone.utc).isoformat(),'credential_scan_passed':True,'files':manifest},indent=2)+'\n')
archive=base/'completed-original-judge-20261201.tar.gz'
with tarfile.open(archive,'w:gz') as bundle:
    for name in selected:
        bundle.add(base/name,arcname=name)
with tarfile.open(archive,'r:gz') as bundle:
    for item in manifest:
        stream=bundle.extractfile(item['path'])
        assert stream is not None
        assert hashlib.sha256(stream.read()).hexdigest()==item['sha256']
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_suffix('.gz.sha256').write_text(digest+'\n')
summary={'complete':True,'archive':str(archive),'bytes':archive.stat().st_size,'sha256':digest,'archived_file_hashes_verified':len(manifest),'credential_scan_passed':True}
(out/'archive-verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
