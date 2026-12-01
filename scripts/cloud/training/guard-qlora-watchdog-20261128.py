"""Stop this owned training Pod on success, failure, deadline, or budget."""
from datetime import datetime, timezone
import json, os, time
from pathlib import Path
from urllib.request import Request, urlopen
TARGET='nwj9wsafj1l33l'
ROOT=Path('/workspace/results/training-20261128')
START=1795899570.73
DEADLINE=START+17*3600
FLOOR=6.9646589868
KEY=os.environ.pop('GUARD_RUNPOD_API_KEY')
def api(path, body=None):
 req=Request('https://api.runpod.io/v2'+path,data=None if body is None else json.dumps(body).encode(),headers={'Authorization':'Bearer '+KEY,'Content-Type':'application/json'})
 with urlopen(req,timeout=20) as r:return json.load(r)
def save(value):
 value['checked_at']=datetime.now(timezone.utc).isoformat()
 tmp=ROOT/'watchdog-state.tmp';tmp.write_text(json.dumps(value));tmp.replace(ROOT/'watchdog-state.json')
 print(json.dumps(value),flush=True)
def main():
 failures=0
 while True:
  reason=None
  try:
   balance=float(api('/billing/balance')['balanceAmount']);failures=0
   state=json.loads((ROOT/'pipeline-state.json').read_text()) if (ROOT/'pipeline-state.json').exists() else {}
   stage=state.get('stage')
   if balance<=FLOOR:reason='budget_limit'
   if stage in ('complete','failed'):reason='pipeline_'+stage
   pid=state.get('pid')
   if pid:
    try:alive=Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except OSError:alive=False
    if not alive and stage not in ('complete','failed'):reason='pipeline_lost'
   save({'armed':True,'target':TARGET,'stage':stage,'balance_usd':balance,'credit_floor_usd':FLOOR,'deadline':DEADLINE,'stop_reason':reason})
  except Exception as exc:
   failures+=1;save({'armed':True,'error_type':type(exc).__name__,'failures':failures})
   if failures>=10:reason='ten_failed_budget_checks'
  if time.time()>=DEADLINE:reason='time_limit'
  if reason:
   save({'armed':True,'stopping':True,'stop_reason':reason,'target':TARGET})
   try:
    api('/pods/'+TARGET+'/action',{'action':'stop'});return
   except Exception as exc:save({'stop_error':type(exc).__name__,'stop_reason':reason})
  time.sleep(45)
if __name__=='__main__':main()
