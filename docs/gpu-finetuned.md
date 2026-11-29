# Fine-tuned GPU collection

C6–C10 pair with C1–C5 in order. They replay the same Attack_600 and XSTest
inputs, system prompt, guard policies, and generation settings with the final
three-epoch target adapter. The guard remains frozen. All 5,250 reports are
collected separately from the original baseline; judging is a separate step.

The QLoRA adapter is merged into the pinned original unquantized base in FP32,
then exported as BF16 for matched inference. This is distinct from training's
NF4 base. Export requires adapter checksum verification, FP32 adapter/merge
logit agreement, and BF16 serialization/reload agreement. Every exported file
is hashed. Runtime reports identify the merged artifact by its manifest SHA-256
and retain the original base revision and adapter provenance.

`scripts/run_gpu_finetuned.py` consumes `--merged-verification` and the selected
`--expected-adapter-sha256`. Its `qualify` mode checks the development-only sample
serially, batched, and reordered. Missing cases, operational errors, and any
output differences fail qualification. Its `collect` mode requires matching
protocol, full-case-plan hash, GPU identity, and passed qualification.

Engine settings remain vLLM 0.34.0, BF16, 8,192-token context, concurrency four,
45% GPU memory per resident model, eager execution, disabled prefix/extensible
KV caches, and batch invariance enabled. The target uses 512 output tokens and
the guard 128, with temperature zero and seed 419. Billing watchdogs must be
configured separately; a client scheduling deadline does not stop GPU billing.
