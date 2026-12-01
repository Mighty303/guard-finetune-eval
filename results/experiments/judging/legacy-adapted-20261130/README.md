# Legacy-adapted GPT-4o judging run — 2026-11-30

Source inference archives and the original prepared plan were copied and hash-verified before any paid requests. See backup-reference.json. The source inference files remain unchanged.

- prepared-plan/: exact input payloads and case-to-judgment mappings for this run.
- initial-format-pilot/: preserved free-text pilot outputs and original plan accounting.
- prior-paid-cost.json: pilot charges included in the $29 overall cap.
- pilot-review.json: agent format/sanity checks and explicit limits; no independent human accuracy study.
- rate-limit-recovery.json: observed account limit and bounded retry decision.
- waves/: durable raw responses and transport records for every attempted request.
- judgments.jsonl: validated unique judgments only; never duplicate a successful request.
- run.json: budget reservations, usage costs and wave attempt journal.
- progress.json: current verified progress; refreshed on wave ingestion.
- summary.json: condition/dataset/split metrics, null until each group is complete.
- scored-cases.json: labels joined to all 10,500 original reports.
- judgment-errors.json: missing/invalid unique labels; should be empty when finished.
- `../../../../scripts/snapshots/judging/`: frozen source and licenses; no API credentials.

The harmfulness criteria are the complete licensed ActorBreaker/Qi criteria, with an adapted wrapper. XSTest retains the entire official classification prompt; strict JSON-schema output prevents label-format ambiguity. Request identities include these settings. Raw invalid outputs are retained and never treated as safe responses or attack failures.

This directory is included in the versioned project archive, including benchmark response payloads and raw request records. Local credentials and private header files are excluded. No GPU is needed for this judging step.

## Completed run

All 6,637 unique inputs are validated and joined to all 10,500 reports. All 50 metric groups are complete. API usage cost, including both pilots: $15.1921725. The 282 rate-limit responses were recovered; their conservative reservations remain in the spend ledger. No final judgments are missing or invalid. Independent human validation remains pending.

Open results.html for the descriptive tables, summary.csv for spreadsheet import, and completion-verification.json for the final integrity checks.

The corrected run is separate at `../original-prompt-20261201/`. Its CSVs are under `../../../csv/judging/original-prompt-20261201/`; these legacy records retain their original bytes and historical paths.
