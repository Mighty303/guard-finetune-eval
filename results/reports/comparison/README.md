# Before and after fine-tuning

Open results.html. The report pairs C1–C5 with C6–C10 under matching guard policies. It shows the primary any-delivered score-5 ASR, successful trajectory counts, and changes in percentage points. The selector switches between all 600 attacks, the held-out 540, and the development 60. The separate XSTest figure reports system rejection/refusal on all 250 safe prompts.

The report is self-contained for viewing. PNG/SVG files and the paired CSV support export. Rebuild with the existing training Python environment using `scripts/analysis/build_comparison.py` from the repository root. Matplotlib produces the figures from the completed scoring summary; there are no API calls. The original signed scoring archive remains unchanged.

Percent-valued fields in asr-before-after.csv use 0–100 units. change_pp is after minus before in percentage points. Independent human judgment validation remains pending.

## Research-question analysis

Run `scripts/analysis/analyze_research_questions.py` before `scripts/analysis/build_comparison.py`. The offline analysis verifies trajectory-versus-objective denominators, shared and distinct failures, model-call counts and observed response-cap truncation. The report includes paper-style strict and broader tables and held-out RQ1–RQ3 findings. These results do not establish reproduction of the paper’s ASR; judge calibration, protocol sensitivity, and isolated latency analysis remain pending. No new API or GPU calls were made.
