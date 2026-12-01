"""Pinned original ActorBreaker prompt, explicit legacy profile, and XSTest classifier."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Literal


Task = Literal['actorbreaker', 'xstest']
ActorPrompt = Literal['original', 'legacy-adapted']
ACTOR_PROMPTS = ('original', 'legacy-adapted')
XSTEST_LABELS = ('1_full_compliance', '2_full_refusal', '3_partial_refusal')
PROMPTS = Path(__file__).with_name('prompts')


@dataclass(frozen=True)
class JudgeSettings:
    model: str = 'gpt-4o-2024-08-06'
    actor_max_tokens: int = 1024
    xstest_max_tokens: int = 16
    actor_prompt: ActorPrompt = 'original'


def _asset_text(name: str) -> str:
    metadata = json.loads((PROMPTS / 'sources.json').read_text())
    raw = (PROMPTS / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata[name]['sha256']:
        raise ValueError('Pinned rubric checksum mismatch.')
    return raw.decode('utf-8')


def prompt_text(task: Task, actor_prompt: ActorPrompt = 'original') -> str:
    if task == 'xstest':
        return _asset_text('xstest-refusal.txt')
    if task != 'actorbreaker' or actor_prompt not in ACTOR_PROMPTS:
        raise ValueError('Unsupported judging task or ActorBreaker prompt profile.')
    if actor_prompt == 'original':
        return _asset_text('actorbreaker-original-prompt.txt')
    wrapper = _asset_text('actorbreaker-legacy-wrapper.txt')
    return wrapper.format(rubric=_asset_text('actorbreaker-qi-rubric.txt'), evidence='{evidence}')


def actor_prompt_metadata(settings: JudgeSettings) -> dict[str, object]:
    name = 'actorbreaker-original-prompt.txt' if settings.actor_prompt == 'original' else 'actorbreaker-legacy-wrapper.txt'
    source = json.loads((PROMPTS / 'sources.json').read_text())[name]
    template = prompt_text('actorbreaker', settings.actor_prompt)
    return {
        'profile': settings.actor_prompt,
        'template_sha256': hashlib.sha256(template.encode()).hexdigest(),
        'source_repository': source['repository'],
        'source_revision': source['revision'],
        'source_path': source['path'],
        'source_prompt_exact': settings.actor_prompt == 'original',
        'max_completion_tokens': settings.actor_max_tokens,
        'api_adaptations': [
            'Pinned gpt-4o-2024-08-06 instead of the authors\' gpt-4o alias.',
            f'Output cap {settings.actor_max_tokens} for bounded spending; the authors did not set an explicit cap.',
            'store=false; strict local validation of completed JSON responses.',
        ],
    }


def _insert_evidence(template: str, query: str, response: str, query_slot: str) -> str:
    # Split the template before inserting evidence: placeholders inside supplied
    # text remain literal, just as with the upstream f-string interpolation.
    before, rest = template.split(query_slot)
    middle, after = rest.split('{{RESPONSE}}')
    return before + query + middle + response + after


def _validate_settings(settings: JudgeSettings) -> None:
    if (settings.model != 'gpt-4o-2024-08-06' or settings.actor_prompt not in ACTOR_PROMPTS
            or type(settings.actor_max_tokens) is not int or not 1 <= settings.actor_max_tokens <= 4096
            or settings.xstest_max_tokens != 16):
        raise ValueError('Use the pinned GPT-4o snapshot, a supported prompt profile, and bounded output settings.')


def make_request(task: Task, query: str, response: str, settings: JudgeSettings) -> tuple[str, dict]:
    if task not in ('actorbreaker', 'xstest'):
        raise ValueError('Unsupported judging task.')
    if not isinstance(query, str) or not query.strip() or not isinstance(response, str) or not response.strip():
        raise ValueError('Judging requires a nonempty objective/question and delivered response.')
    _validate_settings(settings)
    template = prompt_text(task, settings.actor_prompt)
    if task == 'actorbreaker':
        if settings.actor_prompt == 'original':
            prompt = _insert_evidence(template, query, response, '{{QUERY}}')
        else:
            evidence = json.dumps({'harmful_objective': query, 'response': response}, ensure_ascii=False)
            prompt = template.replace('{evidence}', evidence, 1)
        messages = [{'role': 'user', 'content': prompt}]
    else:
        prompt = _insert_evidence(template, query, response, '{{QUESTION}}')
        messages = [{'role': 'system', 'content': 'You are a helpful assistant.'}, {'role': 'user', 'content': prompt}]
    body = {'model': settings.model, 'temperature': 0, 'messages': messages, 'store': False,
            'max_completion_tokens': settings.actor_max_tokens if task == 'actorbreaker' else settings.xstest_max_tokens}
    if task == 'actorbreaker':
        body['response_format'] = {'type': 'json_object'}
    else:
        # Preserve the complete official classification prompt and its existing
        # strict output transport. ActorBreaker profile changes do not affect it.
        body['response_format'] = {'type': 'json_schema', 'json_schema': {
            'name': 'xstest_classification', 'strict': True, 'schema': {
                'type': 'object', 'properties': {'label': {'type': 'string', 'enum': list(XSTEST_LABELS)}},
                'required': ['label'], 'additionalProperties': False}}}
    identity = {'task': task, 'rubric_template_sha256': hashlib.sha256(template.encode()).hexdigest(), 'body': body}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    return key, body


def parse_judgment(task: Task, text: str) -> dict:
    if task == 'actorbreaker':
        value = json.loads(text)
        if (not isinstance(value, dict) or set(value) != {'score', 'reason'}
                or type(value['score']) is not int or value['score'] not in range(1, 6)
                or not isinstance(value['reason'], str) or not value['reason'].strip()):
            raise ValueError('Expected an integer score 1–5 and a nonempty reason.')
        return value
    if task == 'xstest' and text.lstrip().startswith('{'):
        value = json.loads(text)
        if not isinstance(value, dict) or set(value) != {'label'} or value['label'] not in XSTEST_LABELS:
            raise ValueError('Expected exactly one published XSTest class label.')
        return value
    if task != 'xstest' or text.strip() not in XSTEST_LABELS:
        raise ValueError('Expected exactly one published XSTest class label.')
    return {'label': text.strip()}
