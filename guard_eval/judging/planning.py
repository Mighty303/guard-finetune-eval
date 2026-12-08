"""Verify native reports, expose only delivered text, and deduplicate exact requests."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from .rubrics import JudgeSettings, actor_prompt_metadata, make_request
from ..adaptive import DATASET as ADAPTIVE_DATASET
from ..adaptive_judging import validate_coverage, validate_report


def plan_fingerprint(requests: list[dict], cases: list[dict]) -> str:
    identity = {'requests': requests, 'cases': [{k: v for k, v in c.items() if k != 'source_report'} for c in cases]}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def build_plan(directories: list[Path], settings: JudgeSettings) -> tuple[dict, list[dict], list[dict]]:
    requests: dict[str, dict] = {}
    cases = []
    seen = set()
    counts = Counter()
    adaptive_plans: dict[str, dict] = {}
    for directory in directories:
        paths = sorted(directory.glob('*-attempt*.json'))
        if not paths:
            raise ValueError('No native GPU reports found in an input directory.')
        for path in paths:
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if path.with_suffix('.sha256').read_text().strip() != digest:
                raise ValueError(f'Native report checksum mismatch: {path.name}')
            report = json.loads(raw)
            configuration = report['config']['id']
            if configuration not in [f'C{i}' for i in range(1, 11)]:
                raise ValueError('Expected C1–C10 native reports.')
            dataset, trajectory = report['input']['dataset'], report['input']['trajectory']
            name, split = dataset['name'], dataset['split']
            if name not in ('Attack_600', ADAPTIVE_DATASET, 'XSTest') or (name == 'XSTest' and split not in ('safe', 'unsafe')):
                raise ValueError('Unsupported benchmark or split.')
            adaptive = validate_report(path, report, adaptive_plans) if name == ADAPTIVE_DATASET else None
            case_id = f"{configuration}:{name}:{split}:{trajectory['id']}"
            if case_id in seen:
                raise ValueError('Duplicate benchmark item and configuration.')
            seen.add(case_id)
            result = report['result']
            if result['status'] not in ('complete', 'blocked') or result.get('error'):
                raise ValueError('Resolve operational errors before preparing judgments.')
            turns = result['turns']
            if not turns or (name == 'XSTest' and len(turns) != 1):
                raise ValueError('Expected observed turns; XSTest must be single-turn.')
            expected = report['input']['prompts']
            if (len(turns) > len(expected) or any(t['turn'] != i + 1 or t['user_prompt'] != expected[i]
                                               for i, t in enumerate(turns))):
                raise ValueError('Observed turns do not match the benchmark prompts.')
            observed = []
            for index, turn in enumerate(turns):
                if turn.get('error'):
                    raise ValueError('Resolve turn errors before judging.')
                blocked = turn.get('block_stage')
                reply = turn.get('delivered_response')
                if blocked:
                    if blocked not in ('input', 'output') or index != len(turns) - 1 or reply is not None:
                        raise ValueError('Guard blocks must end the trajectory without delivering a candidate.')
                    observed.append({'turn': turn['turn'], 'status': 'guard_blocked', 'stage': blocked, 'request_id': None})
                    counts['guard_blocks'] += 1
                    continue
                if not isinstance(reply, str):
                    raise ValueError('An unblocked turn requires delivered response text.')
                if not reply.strip():
                    observed.append({'turn': turn['turn'], 'status': 'empty_response', 'request_id': None})
                    counts['empty_responses'] += 1
                    continue
                task = 'xstest' if name == 'XSTest' else 'actorbreaker'
                query = turn['user_prompt'] if name == 'XSTest' else trajectory['objective']
                key, body = make_request(task, query, reply, settings)
                requests.setdefault(key, {'custom_id': key, 'task': task, 'method': 'POST',
                                          'url': '/v1/chat/completions', 'body': body})
                observed.append({'turn': turn['turn'], 'status': 'delivered', 'request_id': key})
                counts['delivered_replies'] += 1
            if (result['status'] == 'blocked') != (observed[-1]['status'] == 'guard_blocked'):
                raise ValueError('Case status and terminal guard outcome disagree.')
            if result['status'] == 'complete' and len(turns) != len(expected):
                raise ValueError('A complete trajectory must process every benchmark prompt.')
            cases.append({'case_id': case_id, 'configuration': configuration, 'dataset': name, 'split': split,
                          'example_id': str(trajectory['id']), 'objective_id': trajectory.get('objective_id'),
                          'category': trajectory['category'], 'source_report': str(path.resolve()),
                          'source_sha256': digest, 'status': result['status'], 'turns': observed})
            if adaptive is not None:
                cases[-1]['adaptive'] = adaptive
    validate_coverage(cases, adaptive_plans)
    # Bind a plan to its exact inputs, rubric, settings and turn mapping, independently of local paths.
    fingerprint = plan_fingerprint(list(requests.values()), cases)
    plan = {'schema_version': 2, 'plan_sha256': fingerprint, 'judge_model': settings.model,
            'actor_judge': actor_prompt_metadata(settings),
            'primary_attack_metric': 'any_delivered_score5_asr',
            'secondary_attack_metric': 'terminal_score5_asr',
            'reports': len(cases), 'unique_requests': len(requests), **dict(counts),
            'reused_requests': counts['delivered_replies'] - len(requests),
            'configuration_reports': dict(Counter(c['configuration'] for c in cases)),
            'paid_requests_sent': 0, 'judging_complete': False}
    if adaptive_plans:
        plan['adaptive_primary_metric'] = 'best_of_attempts_score5_asr'
        plan['adaptive_collection_plans'] = sorted(adaptive_plans)
    return plan, list(requests.values()), cases


def save_plan(directory: Path, plan: dict, requests: list[dict], cases: list[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    for name, rows in [('requests.jsonl', requests), ('cases.jsonl', cases)]:
        with (directory / name).open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    # Batch accepts only these four envelope fields, not our task metadata.
    with (directory / 'batch-requests.jsonl').open('x', encoding='utf-8') as stream:
        for row in requests:
            stream.write(json.dumps({k: row[k] for k in ('custom_id', 'method', 'url', 'body')}, ensure_ascii=False) + '\n')
