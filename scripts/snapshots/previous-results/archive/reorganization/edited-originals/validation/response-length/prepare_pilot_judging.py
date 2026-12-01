"""Offline planning and exact judgment reuse for the 1024-token pilot."""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
from guard_eval.judging.planning import build_plan,save_plan
from guard_eval.judging.rubrics import JudgeSettings
from guard_eval.judging.results import decode_results,summarize

prior=ROOT.parent/'judging-gpt4o-20261130T224043Z'
plan,requests,cases=build_plan([ROOT/'recovered/outputs/cases-1024'],JudgeSettings())
assert len(cases)==60 and all(c['configuration']=='C1' and c['split']=='dev' for c in cases)
save_plan(ROOT/'judge-plan',plan,requests,cases)
keys={r['custom_id'] for r in requests}
records=[json.loads(x) for x in (prior/'judgments.jsonl').read_text().splitlines()]
reuse=[r for r in records if r['custom_id'] in keys]
labels,errors=decode_results(requests,reuse)
assert not any(v!='missing_judgment' for v in errors.values())
output=ROOT/'judging';output.mkdir()
(output/'judgments.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in reuse))
(output/'reused-judgments.json').write_text(json.dumps({'source':str(prior/'judgments.jsonl'),
    'source_sha256':hashlib.sha256((prior/'judgments.jsonl').read_bytes()).hexdigest(),
    'count':len(reuse),'custom_ids':[r['custom_id'] for r in reuse],
    'new_paid_cost_usd':0},indent=2)+'\n')
print(json.dumps({'reports':len(cases),'unique_requests':len(requests),'reused_judgments':len(reuse),
                  'new_judgments_needed':len(errors),'plan_sha256':plan['plan_sha256']}))
