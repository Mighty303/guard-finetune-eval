# Scripts

Python code lives here. Generated reports, saved responses, judgments, and verification records live in `../results/`.

| Location | Purpose |
| --- | --- |
| Existing top-level scripts | Dataset preparation, local experiment checks, and the testing server |
| `analysis/` | Offline report builders and result verification |
| `analysis/templates/` | Source HTML and JavaScript used by the report builders |
| `analysis/browser/` | Browser checks for the generated reports |
| `cloud/` | Saved GPU launch, training, monitoring, export, and recovery utilities |
| `snapshots/` | Frozen source packages used by completed experiments and older script versions |
| `result_paths.py`, `result_code_paths.json` | Resolve historical paths without changing saved records or their fingerprints |

Run the following from the repository root using a Python environment with Matplotlib and NumPy:

```bash
python scripts/analysis/analyze_research_questions.py
python scripts/analysis/build_comparison.py
python scripts/analysis/compare_response_lengths.py
python scripts/analysis/build_judge_review.py
```

Verify the completed judging run without rewriting exports:

```bash
python scripts/analysis/verify_judging.py --verify-only
```

These commands use saved evidence and make no API or GPU calls. They require the results and source snapshots included in this repository.

Rebuild the consolidated CSVs and attack summary with Python's standard library from the repository root:

```bash
python scripts/analysis/build_csv_exports.py
```

This writes the shared `results/csv/baseline.csv` and `post_training.csv`, plus the legacy run's `judging.csv`, `attack_summary.csv`, and `verification.json` under `results/csv/judging/legacy-adapted-20261130/`. The root verification file covers only the shared tables.

Rebuild the corrected run and the comparison separately:

```bash
python scripts/analysis/build_original_judging_exports.py
python scripts/analysis/compare_judging_runs.py
```

The corrected exporter reads `results/experiments/judging/original-prompt-20261201/` and writes its three files under `results/csv/judging/original-prompt-20261201/`. Both attack summaries use all 600 trajectories per configuration; `source_split` preserves the original collection grouping. Each exporter verifies source evidence, recomputes scores and metrics, and round-trips the CSV cells. The comparison goes under `results/reports/judging-comparison/` and verifies that both runs cover identical saved responses, including exact reuse of XSTest rows. These commands make no API or GPU calls. See the [CSV guide](../results/csv/README.md).

The existing model-comparison, judge-review, response-length and legacy verification scripts explicitly read `LEGACY_JUDGING`; they do not silently switch to corrected scores. `result_paths.py` resolves old journal paths to the separated folders and frozen code.

`prepare_pilot_judging.py` prepares judging inputs; it is not needed to view or rebuild the completed pilot report. Cloud utilities retain their original remote-workload assumptions; moving them does not launch or resume any workload.
