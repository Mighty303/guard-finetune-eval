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

This writes `results/csv/baseline.csv`, `post_training.csv`, `judging.csv`, `attack_summary.csv`, and `verification.json`. Attack rows use `split=all`, with all 600 trajectories per configuration; `source_split` preserves the original collection grouping. The summary reports attack metrics with denominator 600 and excludes XSTest. The exporter verifies source hashes, recomputes the saved scores and metrics, and checks every CSV cell through a write/read round trip before replacing the exports. See the [CSV guide](../results/csv/README.md) for row definitions and joins. Use `--output-dir PATH` to write a separate copy.

`prepare_pilot_judging.py` prepares judging inputs; it is not needed to view or rebuild the completed pilot report. Cloud utilities retain their original remote-workload assumptions; moving them does not launch or resume any workload.
