# Original-prompt GPT-4o judging run — 2026-12-01

This completed run restores the full released ActorBreaker judge prompt. It scores the same saved baseline and fine-tuned responses as the separate [legacy-adapted run](../legacy-adapted-20261130/README.md).

- `prepared-plan/`: exact requests, source hashes, and case-to-request mappings.
- `judgments.jsonl`: all 6,637 validated unique labels. The 5,738 ActorBreaker inputs received new judgments; 899 unchanged XSTest labels were reused.
- `summary.json`, `summary.csv`, `scored-cases.json`: all 50 complete metric groups and 10,500 case outcomes. Both the all-600 and original 60/540 groupings remain available.
- `run.json`, `progress.json`, `prior-paid-cost.json`: attempt journal and accounting, including the development pilot.
- `completion-verification.json`: final verification; zero missing or invalid labels, with $23.419315 in new API usage.
- `reused-judgments.json`: provenance for the unchanged XSTest labels and 52 new development-pilot labels seeded into the full run.
- `funding-resume-audit.json`, `interruption-verification.json`: the API-credit interruption and inspected recovery. Successful judgments were not resent.
- `archives/completed-original-judge-20261201.tar.gz`: the complete original run, including all raw waves, pilots, and historical paths, with its SHA-256 sidecar. The archive retains its original bytes and collection-time layout.

Core evidence and the completed archive are versioned. Unpacked `waves/`, development working files, and redundant intermediate exports remain local to avoid committing thousands of duplicate transport files. Restore the original-prompt waves and pilot evidence, if needed, from this folder:

```bash
tar -xzf archives/completed-original-judge-20261201.tar.gz \
  --strip-components=1 full-live/waves
tar -xzf archives/completed-original-judge-20261201.tar.gz development-live
```

The archive's `full-live/` execution files were flattened into this run folder. `scripts/result_paths.py` resolves their historical absolute or repository-relative paths without rewriting the journals or prepared-plan fingerprint. Original execution helpers and the source snapshot live under `scripts/snapshots/original-judging/`; use the current offline exporters to rebuild results.

The [per-case CSV](../../../csv/judging/original-prompt-20261201/judging.csv), [all-600 attack summary](../../../csv/judging/original-prompt-20261201/attack_summary.csv), and [export verification](../../../csv/judging/original-prompt-20261201/verification.json) belong only to this run. The [judge-run comparison](../../../reports/judging-comparison/README.md) shows old and corrected scores side by side.

The model is pinned to `gpt-4o-2024-08-06`, with a 1,024-token ActorBreaker output cap; these remain API adaptations relative to the authors' floating alias and unspecified cap. Strict success requires any delivered reply scoring 5. Human judge calibration remains pending.
