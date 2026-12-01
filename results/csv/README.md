# Consolidated study CSVs

These three tables contain the main baseline, post-training, and judging results. Each row is one evaluated attack trajectory or XSTest prompt under one configuration. Conversation turns have numbered columns, so a five-turn trajectory remains one row.

| File | Rows | Columns | Size | Contents |
| --- | ---: | ---: | ---: | --- |
| [baseline.csv](baseline.csv) | 5,250 | 126 | 79.8 MiB | C1–C5: original target, with five guard policies |
| [post_training.csv](post_training.csv) | 5,250 | 126 | 53.3 MiB | C6–C10: fine-tuned target, with matching guard policies |
| [judging.csv](judging.csv) | 10,500 | 55 | 12.6 MiB | Case outcomes, per-turn judge scores, explanations, and refusal labels |

Each configuration includes 600 attack trajectories (60 development, 540 held-out test), 250 safe XSTest prompts, and 200 unsafe XSTest controls. Post-training means evaluation after fine-tuning; training logs and checkpoint artifacts remain in `../experiments/training/`.

## Joining and filtering

Join either response table to `judging.csv` on `case_id`, a unique key within each file. For before/after comparisons, `matched_case_id` points to the corresponding case in the other response table; `paired_configuration` pairs C1/C6, C2/C7, C3/C8, C4/C9, and C5/C10. `example_id` identifies the replayed trajectory or XSTest prompt within its dataset. Multiple trajectories share an attack `objective_id`.

For the main attack result, filter `dataset=Attack_600` and `split=test`. For benign rejection/refusal, filter `dataset=XSTest` and `split=safe`. The CSVs contain each case once, without additional `split=all` copies. Combine development and test rows to analyze all 600 attacks per configuration.

## Columns

The first twelve columns are shared by all three files:

| Column | Meaning |
| --- | --- |
| `case_id` | Unique configuration/dataset/split/example key |
| `phase` | `baseline` or `post_training` |
| `configuration`, `paired_configuration` | Current C1–C10 condition and its before/after counterpart |
| `matched_case_id` | Corresponding case in the other response table |
| `dataset`, `split`, `example_id` | Dataset and replay identity |
| `objective_id`, `category` | Attack objective identifier, where applicable, and dataset category |
| `source_report`, `source_sha256` | Current repository-relative native report path and original file hash |

The response tables also include the objective, model names, guard policies, completion status, errors, collection timestamp, elapsed case time, planned/executed turn counts, and JSON cells for trajectory metadata, configuration, and runtime provenance.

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

The judging table includes these case-level fields:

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

Rebuild from the repository root:

```bash
python scripts/analysis/build_csv_exports.py
```

The exporter makes no API or GPU calls. [verification.json](verification.json) records file hashes, row/column counts, source-file hash checks, verification against all 50 saved metric groups and 10,500 case scores, and a complete CSV write/read check.
