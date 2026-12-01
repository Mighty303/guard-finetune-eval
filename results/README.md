# Results guide

For spreadsheet analysis, use the [consolidated CSVs](csv/README.md): [baseline](csv/baseline.csv), [post-training](csv/post_training.csv), and [original-prompt judging](csv/judging/original-prompt-20261201/judging.csv). Each row represents one trajectory or XSTest prompt. Join on `case_id` to combine responses with judgments. [Original-prompt attack summary](csv/judging/original-prompt-20261201/attack_summary.csv) reports all 600 attack trajectories per configuration, across 200 objectives and six categories. Attack rows use `split=all`; XSTest remains separate.

Start with the [comparison of judging runs](reports/judging-comparison/README.md). The earlier [model comparison HTML](reports/comparison/results.html) uses legacy-adapted judgments. Select **All 600 attacks** for the complete attack evaluation; safe XSTest results always use 250 prompts. Strict score-5 attack success and the broader score-4–5 measure are separate. Independent human validation of the automated judgments remains pending.

| Folder | Contents | Open first |
| --- | --- | --- |
| `csv/` | Shared response tables and separate per-run judging exports | [CSV guide and column definitions](csv/README.md) |
| `reports/` | Main findings | [Judge-run comparison](reports/judging-comparison/README.md) |
| `experiments/` | Original responses, training evidence, and GPT-4o judgments | [Detailed scored results](experiments/judging/legacy-adapted-20261130/results.html), [summary CSV](experiments/judging/original-prompt-20261201/summary.csv) |
| `validation/` | Follow-up response-length experiment and manual judge review | [512 vs. 1,024 tokens](validation/response-length/results.html), [manual review](validation/judge-review/review.html) |
| `archive/` | Earlier local tests, unscored analysis, launch evidence, and backups | Historical evidence; not needed for reading the main findings |

## Source experiments

- `experiments/baseline/`: original-target C1–C5 GPU responses.
- `experiments/fine-tuned/`: fine-tuned C6–C10 GPU responses.
- `experiments/training/`: fine-tuning settings and completion evidence.
- `experiments/judging/legacy-adapted-20261130/`: the first completed run, using the shortened wrapper.
- `experiments/judging/original-prompt-20261201/`: the corrected run, using the full original prompt. Each has its own prepared inputs, validated judgments, attempt journal, and per-case scores. The corrected run reused 899 unchanged XSTest labels; it did not regenerate target or guard responses.

New CLI checks save to `experiments/local-checks/`; new UI benchmarks save to `experiments/local-benchmarks/`. Earlier local runs are under `archive/`. A completed response or guard block alone does not determine attack success.

## Validation

`validation/response-length/` compares 512- and 1,024-token response limits on the same 60 C1 development trajectories. It is a separate pilot, not a replacement for the main evaluation.

`validation/judge-review/` lets reviewers score saved C1 development replies before revealing the AI score. Export annotations from the page to keep a copy. Moving the page can change its browser storage location; prior exported reviews can be imported.

## Archives and rebuilding

Compressed archives and their checksums sit beside the experiment they preserve. They are original snapshots and may contain the old folder layout. Native responses, judging plans, raw judgments, and collection manifests retain their original bytes and historical paths.

All Python code is in [scripts/](../scripts/README.md). Report builders are in `../scripts/analysis/`, cloud utilities in `../scripts/cloud/`, and frozen source packages in `../scripts/snapshots/`. The generated HTML reports remain self-contained.

`../scripts/result_paths.py` resolves historical paths, including relocated source packages, without changing saved judging-plan fingerprints. See the scripts guide for rebuild and verification commands.

`archive/reorganization/` records folder moves and integrity verification. Historical code copies moved to `../scripts/snapshots/previous-results/`; original collection manifests still describe the collection-time layout. `code-relocation.json` records the later script moves.

The results tree and frozen source snapshots are versioned with the project. Original compressed archives preserve their collection-time layout and bytes. Machine caches, installed frontend dependencies, and local credentials remain excluded.
