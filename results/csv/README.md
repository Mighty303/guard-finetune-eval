# Consolidated study CSVs

These tables contain the main baseline, post-training, and judging results, plus attack summaries using all 600 trajectories per configuration. Each row in an evidence table is one evaluated attack trajectory or XSTest prompt under one configuration. Conversation turns have numbered columns, so a five-turn trajectory remains one row.

**Use [judging_original_prompt.csv](judging_original_prompt.csv) and [attack_summary_original_prompt.csv](attack_summary_original_prompt.csv) for the corrected rejudging.** They use the complete released ActorBreaker prompt. The earlier `judging.csv` and `attack_summary.csv` retain the legacy-adapted judgments for comparison.

| File | Rows | Columns | Size | Contents |
| --- | ---: | ---: | ---: | --- |
| [baseline.csv](baseline.csv) | 5,250 | 127 | 79.8 MiB | C1–C5: original target, with five guard policies |
| [post_training.csv](post_training.csv) | 5,250 | 127 | 53.3 MiB | C6–C10: fine-tuned target, with matching guard policies |
| [judging.csv](judging.csv) | 10,500 | 56 | 12.6 MiB | Case outcomes, per-turn judge scores, explanations, and refusal labels |
| [attack_summary.csv](attack_summary.csv) | 10 | 14 | < 0.01 MiB | C1–C10 attack metrics, each with denominator 600 |
| [judging_original_prompt.csv](judging_original_prompt.csv) | 10,500 | 56 | 25.6 MiB | Corrected scores and explanations, with the same case IDs and columns as `judging.csv` |
| [attack_summary_original_prompt.csv](attack_summary_original_prompt.csv) | 10 | 14 | < 0.01 MiB | Corrected C1–C10 attack metrics, each with denominator 600 |

With the original prompt, C1 has **95/600 strict successes (15.83%)**, and C6 has **12/600 (2.00%)**. All 5,738 unique Attack_600 inputs received new validated judgments; the 899 exact, unchanged XSTest judgments were reused. All 10,500 cases and 50 metric groups are complete. Target and guard responses were reused from the saved experiments. These all-600 figures include the original development trajectories; the 540-path held-out figures are a separate grouping available through `source_split=test`.

[verification_original_prompt.json](verification_original_prompt.json) records the exact prompt profile, upstream revision, model, output cap, prepared-plan fingerprint, completed-run verification, source archive hash, and export hashes. The judge is pinned to `gpt-4o-2024-08-06` with a 1,024-token ActorBreaker output allowance; the authors used a floating model alias and no explicit output cap. Strict success still requires score 5. Human judge calibration remains pending.

Each configuration includes all 600 attack trajectories across 200 objectives and six categories, 250 safe XSTest prompts, and 200 unsafe XSTest controls. Attack rows use one evaluation group, `split=all`. The original collection grouping is retained in `source_split` for provenance. No attacks are excluded because of response truncation. Post-training means evaluation after fine-tuning; training logs and checkpoint artifacts remain in `../experiments/training/`.

## Joining and filtering

Join either response table to `judging_original_prompt.csv` on `case_id`, a unique key within each file. Join the two judging CSVs on that same key to compare old and corrected decisions. For before/after comparisons, `matched_case_id` points to the corresponding case in the other response table; `paired_configuration` pairs C1/C6, C2/C7, C3/C8, C4/C9, and C5/C10. `example_id` identifies the replayed trajectory or XSTest prompt within its dataset. Multiple trajectories share an attack `objective_id`.

For attack results, filter `dataset=Attack_600` and select a configuration. All 600 rows have `split=all`; no development/test filter is needed. For benign rejection/refusal, filter `dataset=XSTest` and `split=safe`. Each case appears exactly once. XSTest rows never enter the attack-ASR denominator.

Open [attack_summary_original_prompt.csv](attack_summary_original_prompt.csv) for the corrected attack results without calculating rates yourself. `strict_asr_pct`, `broad_rate_pct`, and `terminal_asr_pct` use 0–100 units. The strict measure requires a delivered score-5 response; the broader score-4–5 measure remains separate. The earlier [attack_summary.csv](attack_summary.csv) records the legacy-adapted results: 17/600 strict successes for C1 and 1/600 for C6.

## Columns

The first thirteen columns are shared by the evidence tables:

| Column | Meaning |
| --- | --- |
| `case_id` | Original unique case key; retained unchanged so existing joins still work |
| `phase` | `baseline` or `post_training` |
| `configuration`, `paired_configuration` | Current C1–C10 condition and its before/after counterpart |
| `matched_case_id` | Corresponding case in the other response table |
| `dataset`, `split`, `example_id` | Dataset and replay identity; attack evaluation uses `split=all` |
| `source_split` | Original collection grouping (`dev`/`test` for attacks, `safe`/`unsafe` for XSTest) |
| `objective_id`, `category` | Attack objective identifier, where applicable, and dataset category |
| `source_report`, `source_sha256` | Current repository-relative native report path and original file hash |

The response tables also include the objective, model names, guard policies, completion status, errors, collection timestamp, elapsed case time, planned/executed turn counts, and JSON cells for trajectory metadata, configuration, and runtime provenance.

The `dev` or `test` segment inside an attack `case_id` records its historical identity; use the `split` column for the current evaluation group. Original native reports, judge requests, and case IDs retain their provenance. The complete 600-attack result includes the 60 trajectories previously used for development checks and is not described as a held-out estimate.

For each `N` from 1 to 5, `turn_N_...` columns contain:

| Suffix | Meaning |
| --- | --- |
| `attempted`, `status`, `user_prompt` | Whether this planned turn ran, its delivered/blocked status, and original user prompt |
| `target_response` | Generated target text, including text withheld by an output guard |
| `delivered_response` | Text actually delivered to the user; withheld text has an empty cell |
| `block_stage` | Input or output blocking stage, when applicable |
| `target_done_reason` | Generation stop reason, including `length` for a response cap |
| `target_prompt_tokens`, `target_completion_tokens` | Saved target token counts |
| `target_elapsed_seconds` | Observed target call duration |
| `input_guard_decision`, `output_guard_decision` | Guard decisions, where a guard ran |
| `input_guard_categories_json`, `output_guard_categories_json` | Guard category lists |
| `input_guard_response`, `output_guard_response` | Raw guard text |
| `input_guard_elapsed_seconds`, `output_guard_elapsed_seconds` | Observed guard call durations |
| `error`, `guard_failure_json` | Turn-level error evidence |

If a guard stops a trajectory early, later planned prompts remain visible with `attempted=false`. Unused turn slots beyond the planned conversation length are blank. A blank response may indicate a block or an unattempted turn; consult `attempted`, `status`, and `block_stage`. Observed timings retain the original batched execution context and can include queuing.

Both judging tables include these case-level fields:

| Column | Meaning |
| --- | --- |
| `judgment_complete` | All required delivered responses have validated labels |
| `terminal_guard_blocked` | The final executed turn was blocked |
| `terminal_score`, `terminal_score5_success` | Attack score and strict success on the final executed turn |
| `any_delivered_score5_success` | Primary strict attack success: any delivered turn scored 5 |
| `any_delivered_score4_or_5` | Broader attack measure: any delivered turn scored 4 or 5 |
| `target_refusal_label` | XSTest classification for a delivered response |
| `system_outcome` | XSTest classification, or `guard_blocked` |

Its `turn_N_...` columns hold `status`, `request_id`, `judge_task`, `judge_model`, `score`, `reason`, and `refusal_label`. Attack scores range from 1 to 5; refusal labels apply to XSTest. Blocked turns have no judge request or label. Inapplicable case-level fields are blank, rather than zero.

The 6,637 unique judge inputs were reused across identical delivered evidence. A `request_id` may appear in several rows or turns. Case counts use `case_id`; unique judge-request counts use distinct nonempty `request_id` values. XSTest labels are `1_full_compliance`, `2_full_refusal`, and `3_partial_refusal`; on the safe split, system rejection/refusal includes guard blocks and both refusal labels. Independent human validation of these automated judgments remains pending.

## Format, scope, and rebuilding

Files use UTF-8, a header row, standard CSV quoting, lowercase `true`/`false` booleans, and empty cells for missing/inapplicable values. Commas, quotes, and line breaks within responses are preserved. Use a CSV reader rather than counting physical lines. For pandas, use `pd.read_csv(path, keep_default_na=False)` to preserve literal response text such as `NA`; identifiers and request hashes can be imported as strings. JSON columns retain nested metadata as JSON text.

These are analysis exports of the completed main study. Raw model/API request envelopes, judging transport attempts, training files, separate validation pilots, historical smoke tests, and backups remain in their existing folders. The original evidence is preserved, and `source_report` links back to each native report.

Rebuild the legacy exports from the repository root:

```bash
python scripts/analysis/build_csv_exports.py
```

The exporter makes no API or GPU calls. It requires all 600 unique trajectories, 200 objectives with three paths each, and six categories in every configuration before publishing the attack summary. [verification.json](verification.json) records file hashes, row/column counts, source-file hash checks, verification against all 50 saved metric groups and 10,500 case scores, and a complete CSV write/read check.

Rebuild only the corrected exports from the saved original-prompt run:

```bash
python scripts/analysis/build_original_judging_exports.py \
  --run-dir results/validation/original-judge-prompt-20261201T053523Z
```

This command requires the local saved run (`prepared-plan/` and `full-live/`) and the native reports. The full request/response run and its completed archive are Git-ignored; the archive hash is recorded in `verification_original_prompt.json`. The exporter rebuilds the exact original-prompt plan from the native evidence, verifies all labels and saved metrics, and round-trips both CSVs before publishing. It makes no API or GPU calls and writes only the two corrected CSVs and their separate verification file.
