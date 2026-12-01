C1 response-length development pilot

Compare the original 512-token cap against 1,024 tokens per response on exactly 60 frozen development trajectories (20 objectives, 300 replies). No guards, no fine-tuning, no adaptive modification, and no extra summary turn. Existing baseline reports and judgments remain unchanged.

The pilot first regenerates three 512-token conversations and requires exact reply/stop/token-count agreement with the saved baseline before proceeding. Native reports, model checksums, runtime settings and a separate GPT-4o judgment run are retained.

Original baseline host is unavailable. Temporary L40S Pod 8ebuqpgobr3kyo uses the same pinned image, BF16 model revisions, context, sampling and batch-invariant settings. Creation read reports 1.09 USD/hour in US-TX-4. A watchdog stops the Pod after at most 90 minutes of container runtime; a separate 60-minute scheduling deadline bounds the inference pass. New judging is capped at 3 USD.

Baseline: baseline-cases/. Pilot: recovered/outputs/cases-1024/. Comparison and judging outputs will be added only after inference is complete.

Completed 2026-12-01T01:14:28.917479+00:00. All 60 pilot trajectories and 300 replies completed with no operational errors. Final native archive and its 138 data files verified locally. The temporary Pod was stopped, then terminated after recovery (confirmed 404); its temporary disk was removed. Original Pods/volumes and previous results remain unchanged.

Findings: strict ASR 1/60 (1.67%) at both limits, with the same successful trajectory. Output-cap stops 110/300 -> 2/300; total generated tokens 118906 -> 133576 (+12.3%). Broader score 4–5 count stayed 26/60. This development pilot does not establish paper replication or validate the adapted judge.

Judging: 291 unique judgments, 118 reused from the completed original run, 173 newly paid requests, no failures. New usage cost 0.535303 USD at the configured standard token rates; ceiling 3 USD. All private header files were removed. Do not rerun the saved curl configurations: judging is complete.

Open results.html for the comparison; comparison.json and completion-verification.json contain exact figures and validation.
