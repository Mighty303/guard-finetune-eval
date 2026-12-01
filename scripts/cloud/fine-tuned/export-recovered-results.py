import json, hashlib, tarfile, os, time
from pathlib import Path
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
ROOT=Path('/workspace/results/gpu-postft-20261129')
OUT=Path('/tmp/guard-postft-recovery');OUT.mkdir(exist_ok=True)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
files=[]
for p in sorted(ROOT.rglob('*')):
 if not p.is_file() or p.is_symlink():continue
 rel=p.relative_to(ROOT)
 if any(x in {'__pycache__','.git','.venv','node_modules'} for x in rel.parts):continue
 if p.name in {'.env','.env.local','token','stored_tokens','recovery-token'} or p.suffix=='.pyc':continue
 files.append((p,rel))
manifest={'source_root':str(ROOT),'created_at':datetime.now(timezone.utc).isoformat(),'files':{str(rel):{'sha256':digest(p),'bytes':p.stat().st_size} for p,rel in files}}
(OUT/'file-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
archive=OUT/'guard-postft-results-20261129.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
 tar.add(OUT/'file-manifest.json',arcname='file-manifest.json',recursive=False)
 for p,rel in files:tar.add(p,arcname='native/'+str(rel),recursive=False)
record={'archive_sha256':digest(archive),'archive_bytes':archive.stat().st_size,'files':len(files),'source_root':str(ROOT),'created_at':datetime.now(timezone.utc).isoformat()}
(OUT/'archive-manifest.json').write_text(json.dumps(record,indent=2)+'\n')
token=Path('/run/recovery-token').read_text().strip()
class Download(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_GET(self):
  if self.headers.get('Authorization')!='Bearer '+token:
   self.send_error(401);return
  paths={'/archive':archive,'/manifest':OUT/'archive-manifest.json'}
  path=paths.get(self.path)
  if path is None:self.send_error(404);return
  self.send_response(200);self.send_header('Content-Length',str(path.stat().st_size));self.send_header('Content-Type','application/gzip' if self.path=='/archive' else 'application/json');self.end_headers()
  with path.open('rb') as f:
   for block in iter(lambda:f.read(1024*1024),b''):self.wfile.write(block)
print(json.dumps({'ready':True,**record}),flush=True)
ThreadingHTTPServer(('0.0.0.0',8766),Download).serve_forever()
