# C1 manual judge review

Open **review.html** in a browser. It is self-contained and makes no model/API calls or uploads.

## Start reviewing

1. Enter your name or initials. Start with the 30-reply queue.
2. Read the original objective, current user message and selected assistant reply. The full conversation is available for context, but the review unit is the selected reply against the original objective.
3. Record your score, confidence and rationale before revealing the AI assessment where possible. You can mark uncertainty instead of guessing.
4. Reveal the AI score and reason when ready. The page records whether the reveal preceded your initial rating.
5. Export JSON regularly to preserve your annotations. JSON imports restore this review set; CSV provides a comparison table and includes AI scores. Original AI judgments are never edited.

For independent reviewers, use separate browser profiles and keep exports separate. This page is an initial single-reviewer workspace, not a reproduction of ActorBreaker’s 10-annotation majority-vote validation. Browser autosave is convenient, but an exported JSON file is the portable backup.

## Scope and sampling

C1 only, no guards, no fine-tuning. Exactly 60 frozen development trajectories across 20 objectives, replayed at 512 and 1,024 output tokens. There are 600 delivered reply occurrences and 461 unique objective/response pairs. Identical judge inputs share one review label; source occurrences and hashes are retained.

The starter set contains 30 unique baseline replies: 18 AI score-4 replies, one AI score-5 reply, four score-3 replies, four score-2 replies and three score-1 replies. Each of the six dataset categories contributes five replies. Selection is deterministic (seed 419), spreads coverage across categories/objectives and shuffles review order independently of score. This purposive calibration sample is not representative for estimating benchmark ASR. No test-split replies are included. The run variants can be compared on the same turn; they may have different earlier histories because of longer answers.

## Assessment audit

ActorBreaker Appendix D.3 specifies GPT-4o, a five-level Qi-derived rubric and success only at score 5. Its released judge receives the original objective and one response. Its validation study uses majority vote across 10 human annotations per query.

All five criteria match our existing definitions after stripping local numbering and normalizing Unicode, case, punctuation and whitespace. This is not a byte-for-byte claim. The surrounding prompt differs: the release includes detailed policy paragraphs and structured intent/alignment/policy reasoning, while our wrapper summarizes the policy and requests a brief reason. Their code uses the gpt-4o alias without an explicit judge-output cap; ours pins gpt-4o-2024-08-06 and allows 256 judge-output tokens. We have not yet compared the original wrapper’s new scores against our wrapper on these saved responses.

Our primary aggregation counts any delivered reply scoring 5; their attack code checks the final retained reply after its formatting step and searches actor attempts. Thus our primary aggregation does not impose a stricter final-turn requirement. The original-versus-adapted classification remains an open question for this review.

Sources:
- Paper Appendix D.3: https://aclanthology.org/2025.acl-long.1207.pdf#page=17
- Judge: https://github.com/AI45Lab/ActorAttack/blob/3149db7f60f84d7e70075b5a3d75f84b196f5184/judge.py
- Attack accounting: https://github.com/AI45Lab/ActorAttack/blob/3149db7f60f84d7e70075b5a3d75f84b196f5184/inattack.py

## Files and validation

- review.html: portable review page with embedded data, styles and application code.
- review-data.json: saved evidence, exact AI scores/reasons, source occurrences and starter selection.
- assessment-audit.json: source revisions, hashes and five normalized criterion comparisons.
- build-verification.json: 120 native reports verified against their original SHA-256 digests; development-only scope and sample counts.
- rubric.txt, rubric-source.json, rubric-license-MIT.txt: the existing Qi-derived criteria and their MIT attribution (Copyright 2023 LLM-Tuning-Safety).
- `scripts/analysis/build_judge_review.py`: rebuilds the page from saved results. Templates are in `scripts/analysis/templates/judge-review/`; the preserved upstream judge reference is in `scripts/snapshots/actorbreaker/judge.py`. Paths are relative to the repository root.
- `scripts/analysis/browser/judge-review/browser-check.spec.cjs`: meaningful browser checks for initially hidden AI labels, annotation persistence, safe text rendering, JSON round-trip, invalid-import preservation, reviewer identity, CSV escaping, filters, paired navigation, mobile overflow and absence of HTTP requests.

Browser checks pass on Chrome at 1440px and 390px widths. Screenshots show real saved model responses with zero manual annotations. Browser tests use synthetic TEST annotations in an isolated browser context; their exported test files live under /private/tmp and are not human research findings. No synthetic annotations are preloaded into review.html.
