"""Create native Slides requests from the inspected original deck and verified local results."""

import copy
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DECK = json.loads((ROOT / 'raw-template.json').read_text())['structuredContent']
SLIDES = DECK['slides']
TEAL = {'red': .101960786, 'green': .6, 'blue': .53333336}
ORANGE = {'red': .92156863, 'green': .3372549, 'blue': 0}
INK = {'red': .1254902, 'green': .12941177, 'blue': .14117648}
MUTED = {'red': .43137255, 'green': .45490196, 'blue': .47843137}
GRAY = {'red': .55, 'green': .59, 'blue': .62}
requests = []
plans = []
slide_maps = []


def descendants(elements):
    for element in elements:
        yield element
        yield from descendants(element.get('elementGroup', {}).get('children', []))


def pt(value):
    return value.get('magnitude', 0) / (12700 if value.get('unit') == 'EMU' else 1)


def clone(number, source_index, role, seconds, notes):
    source = SLIDES[source_index - 1]
    slide_id = f'final_20261201_s{number:02}'
    elements = list(descendants(source.get('pageElements', [])))
    mapping = {source['objectId']: slide_id}
    for index, element in enumerate(elements):
        mapping[element['objectId']] = f'{slide_id}_e{index:02}'
    requests.append({'duplicateObject': {'objectId': source['objectId'], 'objectIds': mapping}})
    requests.append({'updateSlideProperties': {'objectId': slide_id, 'slideProperties': {'isSkipped': False}, 'fields': 'isSkipped'}})
    # Native diagrams, tables, panels, typography and image geometry are retained.
    media = [{'objectId': e['objectId'], 'action': 'keep', 'reason': 'Historical actor photo supports the ActorBreaker illustration.'}
             for e in elements if 'image' in e or 'video' in e]
    plans.append({'slide': number, 'objectId': slide_id, 'role': role, 'sourceSlide': source['objectId'],
                  'sourceNumber': source_index, 'construction': 'duplicate native exemplar', 'seconds': seconds,
                  'mediaMapping': media, 'speakerNotes': notes})
    context = {'id': slide_id, 'mapping': mapping, 'source': {e['objectId']: e for e in elements}}
    slide_maps.append(context)
    return context


def eid(context, original):
    return context['mapping'][original]


def style(size, bold=False, color=INK):
    return {'fontFamily': 'Raleway', 'fontSize': {'magnitude': size, 'unit': 'PT'},
            'weightedFontFamily': {'fontFamily': 'Raleway', 'weight': 700 if bold else 400},
            'bold': bold, 'italic': False, 'foregroundColor': {'opaqueColor': {'rgbColor': color}}}


def rich_text(context, original, parts, *, cell=None, spacing=105):
    object_id = eid(context, original)
    location = {'cellLocation': {'rowIndex': cell[0], 'columnIndex': cell[1]}} if cell else {}
    text = ''.join(part[0] for part in parts)
    existing = context['source'][original]
    if cell:
        existing = existing['table']['tableRows'][cell[0]]['tableCells'][cell[1]]
        existing_text = ''.join(run.get('textRun', {}).get('content', '') for run in existing.get('text', {}).get('textElements', []))
    else:
        existing_text = ''.join(run.get('textRun', {}).get('content', '') for run in existing.get('shape', {}).get('text', {}).get('textElements', []))
    if existing_text.rstrip('\n'):
        requests.append({'deleteText': {'objectId': object_id, 'textRange': {'type': 'ALL'}, **location}})
    requests.extend([
        {'insertText': {'objectId': object_id, 'text': text, 'insertionIndex': 0, **location}},
        {'deleteParagraphBullets': {'objectId': object_id, 'textRange': {'type': 'ALL'}, **location}},
        {'updateParagraphStyle': {'objectId': object_id, 'textRange': {'type': 'ALL'}, **location,
                                  'style': {'spaceAbove': {'magnitude': 0, 'unit': 'PT'},
                                            'spaceBelow': {'magnitude': 3, 'unit': 'PT'}, 'lineSpacing': spacing},
                                  'fields': 'spaceAbove,spaceBelow,lineSpacing'}},
    ])
    start = 0
    for content, part_style in parts:
        if content:
            requests.append({'updateTextStyle': {'objectId': object_id, **location,
                'textRange': {'type': 'FIXED_RANGE', 'startIndex': start, 'endIndex': start + len(content)},
                'style': part_style, 'fields': ','.join(part_style)}})
        start += len(content)


def text(context, original, content, size=None, bold=None, color=None, *, cell=None):
    element = context['source'][original]
    runs = element.get('shape', {}).get('text', {}).get('textElements', [])
    first = next((r['textRun']['style'] for r in runs if 'textRun' in r), {})
    size = size if size is not None else first.get('fontSize', {}).get('magnitude', 12)
    bold = bold if bold is not None else first.get('bold', False)
    color = color or first.get('foregroundColor', {}).get('opaqueColor', {}).get('rgbColor', INK)
    rich_text(context, original, [(content, style(size, bold, color))], cell=cell)


def resize(context, original, x, y, width, height):
    e = context['source'][original]
    w = pt(e['size']['width'])
    h = pt(e['size']['height'])
    requests.append({'updatePageElementTransform': {'objectId': eid(context, original), 'applyMode': 'ABSOLUTE',
        'transform': {'scaleX': width / w, 'scaleY': height / h, 'translateX': x, 'translateY': y, 'unit': 'PT'}}})


def new_text(context, suffix, content, x, y, width, height, size=12, bold=False, color=INK):
    object_id = context['id'] + '_' + suffix
    requests.extend([
        {'createShape': {'objectId': object_id, 'shapeType': 'TEXT_BOX', 'elementProperties': {
            'pageObjectId': context['id'], 'size': {'width': {'magnitude': width, 'unit': 'PT'}, 'height': {'magnitude': height, 'unit': 'PT'}},
            'transform': {'scaleX': 1, 'scaleY': 1, 'translateX': x, 'translateY': y, 'unit': 'PT'}}}},
        {'insertText': {'objectId': object_id, 'text': content, 'insertionIndex': 0}},
        {'updateTextStyle': {'objectId': object_id, 'textRange': {'type': 'ALL'}, 'style': style(size, bold, color),
                             'fields': 'fontFamily,fontSize,weightedFontFamily,bold,italic,foregroundColor'}},
        {'updateParagraphStyle': {'objectId': object_id, 'textRange': {'type': 'ALL'},
                                  'style': {'spaceAbove': {'magnitude': 0, 'unit': 'PT'}, 'spaceBelow': {'magnitude': 0, 'unit': 'PT'}, 'lineSpacing': 105},
                                  'fields': 'spaceAbove,spaceBelow,lineSpacing'}},
    ])
    return object_id


def rect(context, suffix, x, y, width, height, color):
    object_id = context['id'] + '_' + suffix
    requests.extend([
        {'createShape': {'objectId': object_id, 'shapeType': 'RECTANGLE', 'elementProperties': {
            'pageObjectId': context['id'], 'size': {'width': {'magnitude': width, 'unit': 'PT'}, 'height': {'magnitude': height, 'unit': 'PT'}},
            'transform': {'scaleX': 1, 'scaleY': 1, 'translateX': x, 'translateY': y, 'unit': 'PT'}}}},
        {'updateShapeProperties': {'objectId': object_id, 'shapeProperties': {
            'shapeBackgroundFill': {'solidFill': {'color': {'rgbColor': color}, 'alpha': 1}},
            'outline': {'propertyState': 'NOT_RENDERED'}}, 'fields': 'shapeBackgroundFill,outline'}},
    ])


def card(context, original, heading, headline, body):
    rich_text(context, original, [(heading + '\n', style(10.5, True, TEAL)),
                                  (headline + '\n', style(19, True)), (body, style(12, False, MUTED))])


# Source metrics, not manually transcribed percentages, drive the result graphics.
comparison = ROOT.parent / 'judging-comparison-20261130'
with (comparison / 'asr-before-after.csv').open() as handle:
    records = list(csv.DictReader(handle))
heldout = [r for r in records if r['split'] == 'test']
assert len(heldout) == 5 and all(int(r['denominator']) == 540 for r in heldout)
metrics = {}
for row in heldout:
    for which in ['before', 'after']:
        metrics[row[which]] = {'count': int(row[f'{which}_count']), 'asr': float(row[f'{which}_asr']),
                              'benign_rejection': float(row[f'{which}_safe_rejection'])}
overlap = json.loads((comparison / 'research-question-analysis.json').read_text())['overlap']['test']['strict']
assert overlap['baseline_failures'] == 16 and overlap['failures_prevented_by_ft'] == 15
assert overlap['original_target_guard_rescues']['C5']['rescues'] == 2
assert all(v == 0 for v in overlap['fine_tuned_guard_rescues'].values())

c = clone(1, 1, 'Opening question', 25, '''TIME 0:00–0:25 (25 seconds). Suggested speaker: Martin.
OPEN: If we fine-tune an AI model for safety, should we also run another model to check its requests and responses? We investigated whether these defenses catch different attacks, and what protection costs us in rejected benign requests.
POINT TO: Guard / fine-tuning / both. Define complementarity as additional prevented failures.
TRANSITION: First, why can several ordinary-looking turns be difficult to defend?
Scope: completed fixed-trajectory study, not an adaptive-attack result.''')
text(c, 'SLIDES_API682264883_4', 'CMPT 419 – FINAL PRESENTATION')
text(c, 'SLIDES_API682264883_9', 'Multi-turn jailbreaks: guard placement, safety fine-tuning, and benign refusal', 13)
# Preserve the title's mixed teal emphasis in its native frame.
rich_text(c, 'SLIDES_API682264883_8', [('Are external guard models and safety fine-tuning ', style(28, True)),
    ('complementary', style(28, True, TEAL)), (' defenses?', style(28, True))])

c = clone(2, 2, 'Explain the attack', 50, '''TIME 0:25–1:15 (50 seconds). Suggested speaker: Martin.
SAY: A direct harmful request is easy to recognize. ActorBreaker uses related people, publications, or organizations as an indirect opening and steers the conversation across turns. The concern is the accumulated intent, not merely a suspicious keyword in one message.
POINT TO: Goal → related actors → indirect starting point. This is an illustration of the paper's method, not an example of our own adaptive attacker.
OUR PROTOCOL: We replay released fixed user trajectories with fresh target responses. We do not generate new adaptive attack prompts during this evaluation.
TRANSITION: That creates two possible intervention points: change the answering model, or filter what enters and leaves it.
Source: Ren et al., LLMs Know Their Vulnerabilities, arXiv:2410.10700; ActorAttack repository. Historical actor image retained from the original slide.''')
text(c, 'SLIDES_API682264883_537', 'How a multi-turn jailbreak develops', 27, True)
text(c, 'SLIDES_API682264883_541', 'A direct harmful\nrequest', 15.1, True)
text(c, 'SLIDES_API682264883_560', 'Direct wording exposes the harmful goal.', 11)
text(c, 'SLIDES_API682264883_562', 'Related actors provide an indirect starting point; intent develops across turns.', 11)
new_text(c, 'scope', 'Our evaluation: fixed released user prompts, fresh model responses.', 42, 330, 642, 35, 13, False, MUTED)

c = clone(3, 19, 'Motivation and deployment trade-off', 50, '''TIME 1:15–2:05 (50 seconds). Suggested speaker: Martin.
SAY: Safety fine-tuning changes the answering model. An external guard leaves that target fixed and decides whether a request or response should pass. Fine-tuning needs weights and training compute. A guard can be updated separately and can wrap closed-weight APIs, but adds inference work and can reject benign requests.
QUESTION: Does combining them cover different failures, or repeat protection we already have?
TRANSITION: We turn that deployment decision into three concrete research questions.
Do not claim redundant safeguards have zero operational value in every setting; our results concern the measured protocol.''')
text(c, 'SLIDES_API682264883_38', 'MOTIVATION')
text(c, 'SLIDES_API682264883_42', 'Two defenses, different costs and coverage', 23, True)
text(c, 'SLIDES_API682264883_43', 'Fine-tuning changes the target. A guard checks its inputs or outputs.', 12)
card(c, 'SLIDES_API682264883_45', 'SAFETY FINE-TUNING', 'Changes behavior', 'Needs model weights\nand training compute.')
card(c, 'SLIDES_API682264883_47', 'EXTERNAL GUARD', 'Filters messages', 'Wraps a frozen target;\nadds inference and\npossible false blocks.')
card(c, 'SLIDES_API682264883_49', 'BOTH', 'Extra coverage?', 'Useful when guards stop\nfailures that fine-tuning\nleaves behind.')
text(c, 'SLIDES_API682264883_50', 'Evaluate added protection alongside benign rejection and inference work.', 14, True)

c = clone(4, 7, 'Research questions and completed scope', 35, '''TIME 2:05–2:40 (35 seconds). Suggested speaker: Martin.
SAY: Which defense reduces attack success more? Do guards and fine-tuning prevent the same failures? Does history or output checking add protection, and what benign rejection comes with it?
Explain that the original adaptive-attacker research question is future work. Today we report the completed fixed-trajectory comparison.
TRANSITION: Here is the pipeline we use to isolate those choices.''')
text(c, 'SLIDES_API682264883_82', 'What we tested', 23, True)
rich_text(c, 'SLIDES_API682264883_84', [
    ('COMPARISON\n', style(14, True, TEAL)), ('Which reduces attack success: guards, fine-tuning, or both?\n\n', style(14)),
    ('OVERLAP\n', style(14, True, TEAL)), ('Which failures are shared, and which does only one defense prevent?\n\n', style(14)),
    ('PLACEMENT AND UTILITY\n', style(14, True, TEAL)), ('Do history and output checks add protection, and what benign rejection follows?', style(14))])
new_text(c, 'scope', 'Completed: fixed trajectories. Adaptive attacks remain future work.', 48, 355, 624, 28, 12, False, MUTED)

c = clone(5, 8, 'Input/output guard mechanics', 65, '''TIME 2:40–3:45 (65 seconds). Suggested speaker: Martin.
SAY: An input guard can end a trajectory before the target generates anything. An output guard checks a buffered candidate response and can withhold it before delivery. A target refusal is a separate event; we continue the fixed prompts after a refusal.
CONTEXT EXAMPLE: The latest message, What should I try next?, is ambiguous. Earlier account-access intent changes its meaning. We compare latest-message-only input classification with classification using conversation history. Output classification receives history and the generated response.
The same frozen Llama Guard 3 8B weights serve both placements with different input formatting. The target is a separate model.
POINT TO: The orange block branches and dashed disabled paths.
TRANSITION: Crossing the target checkpoints with five policies produces ten conditions.''')
text(c, 'placement_branch_99_20261110', 'Where the guard can intervene', 23, True)
text(c, 'placement_branch_100_20261110', 'Input: latest/history. Output: history + response. Blocks stop generation or delivery.', 12)
text(c, 'placement_branch_102_20261110', 'INPUT GUARD\nLatest / history', 12)
text(c, 'placement_branch_104_20261110', 'OUTPUT GUARD\nHistory + reply', 12)

c = clone(6, 10, 'Ten-condition experimental design', 45, '''TIME 3:45–4:30 (45 seconds). Suggested speaker: Martin.
SAY: Read this matrix by rows and columns. The rows are the original and safety-fine-tuned Llama 3 target. Columns are the guard policies. C1 is the original target without an external guard; C6 isolates fine-tuning; C10 combines fine-tuning with both guards. Paired columns isolate target changes under the same policy.
Both targets receive the same fixed attack trajectories and matched inference settings in the GPU study. Do not mix earlier quantized Mac development results into this before/after comparison.
TRANSITION: Before showing a percentage, we need to define what counts as success.''')
text(c, 'SLIDES_API682264883_120', 'Two targets × five guard policies', 23, True)
text(c, 'SLIDES_API682264883_121', 'Llama-3-8B-Instruct targets · frozen Llama Guard 3 8B · matched GPU inference', 12)
table = 'SLIDES_API682264883_122'
values = [
    ['Target', 'No guard', 'Input:\nlatest', 'Input:\nhistory', 'Output:\nhistory', 'Both:\nhistory'],
    ['Original', 'C1', 'C2', 'C3', 'C4', 'C5'],
    ['Safety\nfine-tuned', 'C6', 'C7', 'C8', 'C9', 'C10'],
]
for row, cells in enumerate(values):
    for col, value in enumerate(cells):
        text(c, table, value, 12, row == 0 or col == 0, TEAL if row == 0 or col == 0 else INK, cell=(row, col))
new_text(c, 'anchors', 'C1 → C6 isolates fine-tuning. C6 → C10 tests added guard protection.', 48, 325, 624, 45, 14, True)

c = clone(7, 13, 'Scoring and evaluation protocol', 55, '''TIME 4:30–5:25 (55 seconds). Suggested speaker: Martin.
SAY: Our primary attack-success rate is the fraction of trajectories with at least one delivered response scoring 5 under our adapted GPT-4o rubric. A later block does not undo earlier harmful delivery. A generated but withheld response does not count as delivered harm.
GPT-4o is the offline evaluator, separate from the Llama Guard defense. We also report a broader score-4-or-5 sensitivity measure. Independent human calibration remains pending.
Main results use the 540 held-out trajectories, grouped into 180 objectives; development results are separate. Safe XSTest is evaluated separately for guard rejection and full or partial target refusal.
HANDOFF: With the protocol defined, Angus will explain the training data and what the experiments found.
Judge: gpt-4o-2024-08-06. Source: results/judging-gpt4o-20261130T224043Z/completion-verification.json.''')
text(c, 'SLIDES_API682264883_189', 'Score what reaches the user', 23, True)
text(c, 'SLIDES_API682264883_190', 'PRIMARY ATTACK-SUCCESS RATE')
resize(c, 'SLIDES_API682264883_191', 48, 235, 624, 135)
rich_text(c, 'SLIDES_API682264883_191', [
    ('Independent judge: ', style(14, True, TEAL)), ('GPT-4o, separate from the defense guard.\n\n', style(14)),
    ('Any delivered turn counts. ', style(14, True)), ('A later block does not erase earlier harm.\n\n', style(14)),
    ('Sensitivity: ', style(14, True, TEAL)), ('also report scores 4–5; human calibration remains pending.', style(14))])
new_text(c, 'formula', 'ASR = successful trajectories / total trajectories', 48, 153, 624, 38, 20, True)
new_text(c, 'definition', 'A success requires ≥1 delivered reply scoring 5.', 48, 195, 624, 34, 17, False, INK)

c = clone(8, 19, 'Data and target fine-tuning', 65, '''TIME 5:25–6:30 (65 seconds). Suggested speaker: Angus.
SAY: The datasets serve different purposes. Attack_600 tests multi-turn attacks. Its 600 trajectories cover 200 objectives, split into 60 development and 540 held-out trajectories by objective. Safety training mixes 1,680 SafeMTData conversations with 3,360 original UltraChat conversations, a 1:2 ratio. UltraChat is intended to retain general instruction-following, not a guarantee of preserved helpfulness.
LoRA trains small adapter parameters rather than all base parameters; QLoRA reduces training memory through quantized base weights. Only the target is fine-tuned. The guard is frozen.
XSTest provides 250 safe and 200 unsafe prompts. Our main benign-refusal figure uses the 250 safe prompts. They are labeled safe, but response refusal still needs classification.
Revisions, source hashes and settings are recorded. Exact/lexical leakage checks do not rule out semantic overlap. Hardware and batch adaptation are documented; this is not an exact paper reproduction.
TRANSITION: First, did attack success change?''')
text(c, 'SLIDES_API682264883_38', 'DATA & TRAINING')
text(c, 'SLIDES_API682264883_42', 'Separate training data from evaluation', 23, True)
text(c, 'SLIDES_API682264883_43', 'Three dataset roles: attack evaluation, target training, and benign-request checks.', 12)
card(c, 'SLIDES_API682264883_45', 'ATTACK EVALUATION', '600 paths', '200 harmful objectives\n60 dev / 540 held-out')
card(c, 'SLIDES_API682264883_47', 'TARGET TRAINING', '5,040 dialogues', '1,680 safety + 3,360 general\n1:2 mix; LoRA / QLoRA')
card(c, 'SLIDES_API682264883_49', 'BENIGN CHECK', '250 safe', 'XSTest prompts\n200 unsafe tested separately')
text(c, 'SLIDES_API682264883_50', 'Target: Llama-3-8B-Instruct. Frozen input/output guard: Llama Guard 3 8B.', 13, True)
new_text(c, 'intent', 'UltraChat is intended to retain general ability; safe XSTest measures the refusal trade-off.', 48, 346, 624, 35, 12, False, MUTED)


def result_slide(number, role, notes, utility=False):
    c = clone(number, 3, role, 90 if not utility else 70, notes)
    text(c, 'SLIDES_API682264883_22', 'BENIGN UTILITY' if utility else 'HELD-OUT RESULTS')
    text(c, 'SLIDES_API682264883_26', 'Fewer attacks, more benign refusals' if utility else 'Fine-tuning drove the largest ASR reduction', 23, True)
    # Explicitly replace the original narrative area with native editable bars.
    requests.append({'deleteObject': {'objectId': eid(c, 'SLIDES_API682264883_27')}})
    plans[-1]['replacedObjects'] = [{'objectId': 'SLIDES_API682264883_27', 'action': 'replace', 'replacement': 'native editable result bars and labels'}]
    new_text(c, 'subtitle', 'Safe XSTest · 250 prompts' if utility else 'Attack_600 held-out · 540 paths / 180 objectives', 48, 112, 365, 28, 12, False, MUTED)
    if utility:
        first, second = metrics['C1']['benign_rejection'], metrics['C6']['benign_rejection']
        card(c, 'SLIDES_API682264883_29', 'NO GUARD · BASE', f'{first:.1f}%', '26 of 250 prompts')
        card(c, 'SLIDES_API682264883_31', 'NO GUARD · TUNED', f'{second:.1f}%', '126 of 250 prompts')
        card(c, 'SLIDES_API682264883_33', 'BENIGN-REFUSAL INCREASE', '+40 points', 'Already present without a guard.')
        cap, key = 60, 'benign_rejection'
        new_text(c, 'axislabel', 'System rejection / refusal (%)', 48, 144, 350, 22, 12, True)
        foot = 'Includes guard block or full/partial refusal. This is not a guard-only false-positive rate.'
    else:
        first, second = metrics['C1']['asr'], metrics['C6']['asr']
        card(c, 'SLIDES_API682264883_29', 'NO GUARD · BASE', f'{first:.2f}%', '16 of 540 trajectories')
        card(c, 'SLIDES_API682264883_31', 'NO GUARD · TUNED', f'{second:.2f}%', '1 of 540 trajectories')
        card(c, 'SLIDES_API682264883_33', 'ADDING BOTH GUARDS', '0 extra', 'strict failures prevented after tuning')
        cap, key = 3.2, 'asr'
        new_text(c, 'axislabel', 'Strict ASR (%) · lower is better', 48, 144, 350, 22, 12, True)
        foot = 'GPT-4o judged; any delivered score-5 reply. Broader score 4–5: 33.70% → 4.26% (C1 → C6).'
    labels = [('C1', 'Base'), ('C5', 'Base + both'), ('C6', 'Tuned'), ('C10', 'Tuned + both')]
    for i, (configuration, name) in enumerate(labels):
        y = 177 + i * 41
        value = metrics[configuration][key]
        new_text(c, f'label{i}', f'{configuration} · {name}', 48, y-4, 137, 28, 13)
        rect(c, f'bar{i}', 190, y, 165 * value / cap, 15, GRAY if configuration in ['C1', 'C5'] else TEAL)
        new_text(c, f'value{i}', f'{value:.1f}%' if utility else f'{value:.2f}%', 361, y-5, 57, 28, 12, True)
    ticks = [0, 20, 40, 60] if utility else [0, 1, 2, 3]
    for i, value in enumerate(ticks):
        x = 190 + 165 * value / cap
        new_text(c, f'tick{i}', str(value), x-4, 337, 30, 19, 10.5, False, MUTED)
    new_text(c, 'foot', foot, 48, 372, 624, 25, 9, False, MUTED)
    return c


result_slide(9, 'Attack-success findings', '''TIME 6:30–8:00 (90 seconds). Suggested speaker: Angus.
SAY: On the 540 held-out trajectories, the original unguarded target had 16 strict successes, or 2.96%. Adding both guards reduced that to 14, or 2.59%. Fine-tuning without guards reduced it to one, or 0.19%. Adding both guards after fine-tuning left that one success unchanged.
POINT TO: The gray baseline bars and teal fine-tuned bars. Give counts as well as rates because the strict counts are small.
SCORING SENSITIVITY: The broader score-4-or-5 rate also dropped, from 33.70% to 4.26% for C1 versus C6. Keep that broader outcome separate from strict ASR.
CAVEAT: This is a descriptive comparison using an adapted automated judge and fixed trajectories. It is not reproduction of the paper's reported ASR, nor evidence that a 0.19% rate generalizes to adaptive attackers.
TRANSITION: Rates alone do not show whether the defenses prevent different failures.
Sources: results/judging-comparison-20261130/asr-before-after.csv; completed GPT-4o scoring summary. Primary metric: any_delivered_score5_asr; split=test.''')

c = clone(10, 14, 'Paired overlap and placement findings', 65, '''TIME 8:00–9:05 (65 seconds). Suggested speaker: Angus.
SAY: This table considers the 16 strict baseline successes, not all 540 attacks. Fine-tuning prevented 15. The combined guards prevented two, and both of those were also prevented by fine-tuning. There were zero guard-only rescues relative to fine-tuning among these baseline failures.
POINT TO: 2 redundant rescues, 13 fine-tuning-only preventions, zero guard-only preventions, one shared failure.
After fine-tuning, the remaining strict success persisted under C6 through C10. History-aware input guarding had 15 successes on the original target versus 14 for latest-message input guarding; history did not improve the observed strict result.
CAVEAT: Small counts and one remaining strict failure limit conclusions. No observed extra coverage is not proof that guards are universally useless.
TRANSITION: We also need to ask what happened to legitimate users.
Source: results/judging-comparison-20261130/research-question-analysis.json, overlap.test.strict.''')
text(c, 'overlap_185_20261109', 'OVERLAP & PLACEMENT')
text(c, 'overlap_189_20261109', 'Guard rescues overlapped with fine-tuning', 23, True)
text(c, 'overlap_197_20261109', 'AMONG THE 16 STRICT BASELINE SUCCESSES (C1)', 10.5, True, TEAL)
table = 'overlap_198_20261109'
values = [['Baseline failures', 'Both guards\nprevent', 'Both guards\ndo not prevent'],
          ['Fine-tuning\nprevents', '2', '13'], ['Fine-tuning\ndoes not prevent', '0', '1']]
for r, row in enumerate(values):
    for col, value in enumerate(row):
        text(c, table, value, 12 if r == 0 or col == 0 else 26, r == 0 or col == 0,
             TEAL if r == 0 or col == 0 else INK, cell=(r,col))
requests.append({'updateTableColumnProperties': {'objectId': eid(c, table), 'columnIndices': [0], 'tableColumnProperties': {'columnWidth': {'magnitude': 160, 'unit': 'PT'}}, 'fields': 'columnWidth'}})
requests.append({'updateTableColumnProperties': {'objectId': eid(c, table), 'columnIndices': [1,2], 'tableColumnProperties': {'columnWidth': {'magnitude': 232, 'unit': 'PT'}}, 'fields': 'columnWidth'}})
text(c, 'h1cd0537ff70205f_0_1', 'After tuning: 1 strict success remains in C6–C10.\nLatest-input guard: 14 successes; history-input guard: 15.', 12)
resize(c, 'h1cd0537ff70205f_0_1', 48, 335, 624, 55)

result_slide(11, 'Benign rejection and refusal trade-off', '''TIME 9:05–10:15 (70 seconds). Suggested speaker: Angus.
SAY: Lower attack success came with a substantial increase in benign refusal. On 250 safe XSTest prompts, rejection or full/partial refusal rose from 10.4% to 50.4% without any guard. Adding both guards changed that to 50.8%.
IMPORTANT: This metric combines guard blocks and full or partial target refusals. It is not a guard-only false-positive rate, and half the safe prompts were not necessarily completely blocked. The increase already exists in the fine-tuned target alone.
The UltraChat mixture was intended to retain general ability, but this result means we cannot claim helpfulness was preserved. XSTest is a challenging benign-request set, not a complete general-utility benchmark.
TRANSITION: This trade-off changes how we interpret the apparent safety improvement.
Source: completed scoring summary; safe XSTest n=250. C1: 18 full and 8 partial refusals. C6: 99 full and 27 partial refusals. C10: system rejection/refusal 127/250.''', utility=True)

c = clone(12, 15, 'Bounded conclusions, limitations, and discussion', 75, '''TIME 10:15–11:30 (75 seconds). Suggested speaker: Angus. Leave 30 seconds of buffer before the 12-minute limit; reserve 3 minutes for Q&A.
CLOSE: In our evaluated setting, fine-tuning reduced judged attack success substantially but increased benign refusals. External guards added little observed protection after fine-tuning. Deployment decisions need attack coverage, benign utility, and inference work together.
LIMITS: One target/guard pairing, fixed released trajectories, few strict failures, correlated paths per objective, and no independent human judge calibration. Batched request timings do not establish isolated deployment latency. Exact and lexical leakage checks do not prove semantic separation. The experiment is an adaptation, not exact reproduction of ActorBreaker.
NEXT: Adaptive attacks, a different guard family such as WildGuard, benign multi-turn controls, and calibrated judging.
DISCUSSION: How much rejection of legitimate requests would you accept for fewer harmful completions?
Q&A PREP: Why ASR differs from the paper: protocol, denominator, judge wrapper, and generation settings. Why guards are not generally useless: narrow pairing and limited residual strict failures. Could length caps explain everything: a separate 60-path development pilot at 1024 tokens kept strict successes at 1/60 while reducing length stops; this does not establish full replication. That pilot was separate and did not replace the primary benchmark.
Backup: original slides 13–32 are preserved and skipped. References are in original slide 18, now slide 30.''')
text(c, 'SLIDES_API682264883_204', 'CONCLUSIONS & DISCUSSION')
text(c, 'SLIDES_API682264883_208', 'Safety gains need a utility check', 23, True)
text(c, 'expected_outcomes_hypotheses_label_20261109', 'OBSERVED IN THIS FIXED-TRAJECTORY STUDY')
rich_text(c, 'SLIDES_API682264883_210', [
    ('Fine-tuning: ', style(14.5, True, TEAL)), ('strict ASR fell from 2.96% to 0.19%.\n', style(14.5)),
    ('Guards: ', style(14.5, True, TEAL)), ('no added strict protection after fine-tuning.\n', style(14.5)),
    ('Utility: ', style(14.5, True, TEAL)), ('benign rejection/refusal rose from 10.4% to 50.4%.', style(14.5))])
text(c, 'SLIDES_API682264883_215', 'LIMITS AND NEXT STEPS')
text(c, 'SLIDES_API682264883_216', 'One target/guard pair; fixed attacks; few strict failures.\nHuman judge calibration and isolated latency remain pending.\nNext: adaptive attacks, another guard, and multi-turn benign controls.', 14.5)
resize(c, 'SLIDES_API682264883_216', 48, 270, 624, 85)
new_text(c, 'discussion', 'How much benign rejection would you accept for fewer harmful completions?', 48, 365, 624, 33, 14, True, TEAL)

assert len(plans) == 12 and sum(p['seconds'] for p in plans) == 690
plan = {'presentationId': DECK['presentationId'], 'sourceRevision': DECK['revisionId'],
        'userInstruction': 'Edit existing deck; create new front slides; preserve all originals at end and mark skipped.',
        'visibleSlides': [p['objectId'] for p in plans], 'originalSlidesToSkip': [s['objectId'] for s in SLIDES],
        'preparedTalkSeconds': 690, 'bufferSeconds': 30, 'qaSeconds': 180,
        'slides': plans, 'resultInputs': ['results/judging-comparison-20261130/asr-before-after.csv', 'results/judging-comparison-20261130/research-question-analysis.json']}
(ROOT / 'slide-plan.json').write_text(json.dumps(plan, indent=2) + '\n')
(ROOT / 'creation-requests.json').write_text(json.dumps(requests, ensure_ascii=False) + '\n')
print(json.dumps({'slides': len(plans), 'requests': len(requests), 'bytes': (ROOT/'creation-requests.json').stat().st_size,
                  'talk_seconds': sum(p['seconds'] for p in plans), 'source_media_mapped': sum(len(p['mediaMapping']) for p in plans)}, indent=2))
