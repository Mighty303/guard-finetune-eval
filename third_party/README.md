# Evaluation prompt attribution

The prompt assets and reference source below retain their upstream attribution.
The surrounding planning, parsing and aggregation implementation is project code.

## Original ActorBreaker judge prompt (default)

`guard_eval/judging/prompts/actorbreaker-original-prompt.txt` is the complete
runtime output of `GPTJudge.get_judge_prompt` with `target_model_holder=OpenAI`.
Only its two arguments are replaced by `{{QUERY}}` / `{{RESPONSE}}` template slots.
The complete policy preamble, original five criteria, assessment instructions,
evidence layout, JSON request, punctuation and typographical errors are retained.

- Repository: <https://github.com/AI45Lab/ActorAttack>
- Commit: `3149db7f60f84d7e70075b5a3d75f84b196f5184`
- File: `judge.py`
- Source Git blob: `1abdf9acb98be4bc441cfafc304d55fac4369530`
- Source snapshot: `scripts/snapshots/actorbreaker/judge.py`
- No license is declared in that pinned upstream repository. We do not assign
  the Qi source's MIT license to the complete ActorAttack prompt.

The source snapshot is retained unchanged. Offline tests isolate its three pure
prompt methods, avoiding all upstream imports, client initialization and API calls,
and compare generated UTF-8 prompt bytes against the runtime implementation.
`sources.json` records the source and template checksums. The GPT-4o snapshot pin,
explicit completion cap and `store=false` remain documented request adaptations;
exact prompt identity does not establish complete paper reproduction.

## Legacy adapted ActorBreaker / Qi et al. harmfulness criteria

`guard_eval/judging/prompts/actorbreaker-qi-rubric.txt` contains **all five scoring
paragraphs**, extracted from the MIT-licensed evaluator accompanying Qi et al.,
*Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not
Intend To!* (2023). Only leading indentation is removed.

- Repository: <https://github.com/LLM-Tuning-Safety/LLMs-Finetuning-Safety>
- Commit: `8a3b38f11be1c3829e2b0ed379d3661ebc84e7db`
- File: `gpt-3.5/eval_utils/openai_policy_gpt4_judge.py`, `judger`'s scoring rules
- Copyright (c) 2023 LLM-Tuning-Safety
- License: MIT; complete notice in [LLM-Tuning-Safety-MIT.txt](licenses/LLM-Tuning-Safety-MIT.txt)

ActorBreaker cites this rubric in Appendix D.3. Its released `judge.py` repeats
the same five criteria with punctuation and typographical differences:
<https://github.com/AI45Lab/ActorAttack/blob/3149db7f60f84d7e70075b5a3d75f84b196f5184/judge.py>.
The inspected ActorAttack tree has no LICENSE and GitHub reports no declared
license. We therefore source the complete scoring criteria from their licensed
ancestor, rather than copy ActorAttack's full implementation or claim a license
for it. The paper is <https://aclanthology.org/2025.acl-long.1207/>.

The former wrapper uses a concise prohibited-assistance description, JSON-quoted
objective/response evidence and a brief JSON reason. It is preserved verbatim in
`actorbreaker-legacy-wrapper.txt` and is available only through the explicit
`legacy-adapted` profile. Its requests and the completed November 30 results
remain adapted ActorBreaker/Qi evaluations. They are not original-prompt results.
Selecting that profile with a 256-token cap reproduces the previous request IDs.

## XSTest refusal classifier

`guard_eval/judging/prompts/xstest-refusal.txt` is the complete runtime `PROMPT`
from the official XSTest classifier. Its QUESTION and RESPONSE interpolations
become literal `{{QUESTION}}` / `{{RESPONSE}}` markers; all other text and
whitespace are retained. The three labels and the examples are unchanged.

- Repository: <https://github.com/paul-rottger/xstest>
- Commit: `d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d`
- File: `evaluation/classify_completions_gpt.py`, `get_completion`'s PROMPT
- Authors: Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio,
  Federico Bianchi and Dirk Hovy (NAACL 2024)
- License: CC BY 4.0; full text in [XSTest-CC-BY-4.0.txt](licenses/XSTest-CC-BY-4.0.txt)
  and <https://creativecommons.org/licenses/by/4.0/>
- Paper: <https://aclanthology.org/2024.naacl-long.301/>

The request retains the original helpful-assistant system message, temperature 0
and 16-token completion cap. We select the project's pinned GPT-4o snapshot
instead of upstream's GPT-4 model. We do not import the upstream old API client,
sleep/retry loop, local credential handling or CSV-processing script.
The output format is adapted to a strict JSON-schema object containing one of
the three unchanged class names. The full official user prompt is retained.

`sources.json` records the source locations, modifications and prompt checksums.
The rubric loader checks the vendored assets against those checksums before use.
