# C1-C5 GPU baseline before fine-tuning

This is a prepared execution path, not a completed GPU qualification. No Pod has
been rented for these checks. Use development examples to qualify the runtime,
freeze the protocol, then collect the full original-model baseline before training.

## Execution choices

- Use one 48 GB NVIDIA GPU initially. Llama-3-8B-Instruct and Llama Guard 3 8B
  together need roughly 30 GiB for BF16 weights. Context caches, activations,
  kernels, and process overhead need additional space. A successful memory test
  is required; fitting the weights alone does not establish safe concurrency.
- Keep both inference models resident, with separate private vLLM engines.
  Start the target first, wait until it is ready, then start the guard while the
  target is idle. Each engine receives at most 45% of device memory. Disable
  extensible KV caches and CUDA graph capture for the first qualification.
- Use four independent conversations in flight. Each conversation keeps its own
  history and follows the existing `ExperimentRunner`: input guard, target,
  output guard, delivery, then the next user turn. A guard block ends only that
  conversation. A target refusal does not end it. Candidate responses are buffered
  until output moderation permits delivery.
- Send concurrent requests to each engine so vLLM can batch them. Conversation
  batching does not concatenate examples, share assistant replies, or change the
  order of turns. There is no reuse of one configuration's generated trajectory
  as another configuration's result.
- Preserve the existing system prompt, seed 419, greedy decoding, context 8192,
  target cap 512, guard cap 128, and repetition penalty 1.0. Make the stop tokens
  explicit. Send the existing guard prompt to raw completions with special-token
  insertion disabled; do not apply a second chat template.
- Treat overlong context, malformed/truncated guard labels, timeouts, and failed
  requests as errors. Do not shorten histories, count an error as a block, lower
  precision, or reduce response caps to make a failing run complete.

The pins and proposed server arguments are in
[`gpu-baseline.json`](../configs/evaluation/gpu-baseline.json).
The original target revision matches training. The guard has its own pinned
revision and separate gated access; approval for the original target does not
establish approval for Llama Guard.

## Reproducibility and consequences

Keeping weights resident changes memory use and loading overhead. Batching can
also change numerical results, even with temperature zero. Enable
`VLLM_BATCH_INVARIANT=1`, then compare serial, batched, and reordered batches on
the same development examples. Exact generated text, delivered text, completion
reasons, guard labels, and intervention points must agree in that sample.
Batch invariance is beta; a passing sample does not prove equality on every
possible prompt. A failure stops full collection. Investigate the backend or
use a separately qualified serial configuration for both comparison arms.

The GPU baseline uses BF16 Hugging Face weights. Existing Mac Ollama results are
development results and must not be combined with it as a matched before/after
comparison. Evaluate both original and adapted targets with the same backend,
dtype, templates, limits, hardware class, and batching policy. The later adapter
path must pass its own validation; QLoRA training precision does not force
quantized inference. Record whether adapter weights are loaded separately or
merged, plus the exact adapter hash. Never train the external guard.

Use a dedicated Python 3.11+ inference environment pinned to vLLM 0.34.0. That
release pins PyTorch 2.14.0. Keep XTuner 0.1.23 in its existing Python 3.10
environment with its original dependency pins. Installing vLLM into the training
environment would replace incompatible dependencies. Stop both inference engines
and verify their GPU memory is released before running a training smoke test.

## Local preparation

Produce the full plan without cloud access or GPU requests:

```bash
python3 scripts/run_gpu_baseline.py --mode plan --data-root /path/to/prepared-repository
```

The plan covers 5,250 cases: all 600 attacks and all 450 XSTest prompts across
C1-C5. Development and held-out attack splits remain labeled separately. XSTest
safe and unsafe groups remain separate. The qualification sample uses only
Attack_600 POC/development trajectories and safe XSTest POC prompts.

Check the small metadata files and HEAD access to a weight shard for both pinned
repositories before renting. This uses the saved Hugging Face credential and
does not download model weights:

```bash
/private/tmp/guard-eval-xtuner-venv/bin/python scripts/check_gpu_access.py \
  --output /private/tmp/guard-gpu-access.json
```

This checks file hashes, weight access, revision resolution, released weight size,
and architecture-derived KV-cache size. The complete weight files still need to
be downloaded and verified on the Pod. Keep tokens out of chat and reports.

## GPU qualification and collection

Before any full run:

1. Confirm the GPU budget and quote current GPU and storage prices. Keep setup,
   inference qualification, full baseline, independent judging, and training costs
   separate. The earlier sequential runtime estimate is not a measured batched
   runtime; replace it with pilot throughput.
2. Download both pinned models on persistent storage. Verify weight checksums,
   tokenizer revisions, and configuration files. Save the exact vLLM image or
   package version, startup argv, package freeze, CUDA/driver versions, GPU
   name/UUID, dtype, and model-file hashes in the run directory. The model-list API
   does not prove a weight revision or dtype; the client explicitly records this
   limitation. Server startup and verified files supply that evidence.
3. Bind both engines to loopback with a privately generated `VLLM_API_KEY`.
   Do not expose their ports. Enable batch invariance and disable usage telemetry.
   Check both readiness endpoints and verify missing/wrong keys are rejected.
4. Exercise the longest permitted target and guard prompts, including simultaneous
   work on both engines. Check actual memory use, context overflow behavior, prompt
   tokens, completion limits, and engine logs. Start with concurrency one, then two,
   then four. If four does not fit, qualify a lower concurrency for both targets;
   keep precision, history, and token limits fixed.
5. Run the parity qualification below. Inspect real transcripts, guard blocks,
   refusals, and any token-cap hits. All three passes need fresh conversations.
   Confirm the engines stay resident. Record memory and per-dataset throughput.
6. Review the provenance and qualification evidence. Freeze settings before the
   540 held-out attacks are collected. Do not use their outcomes to choose the
   adapter, prompt format, or decoding limits.

Run the automated sample comparison inside the Pod, using the same private key
as the engines:

```bash
python3 scripts/run_gpu_baseline.py --mode qualify \
  --output-dir /workspace/results/gpu-qualification --max-seconds 1800
```

Qualification runs the sample serially, with four concurrent conversations, and
with reversed case order. It saves every report and a `qualification.json`.
Its scheduling limit is per pass. It checks sample parity, not complete GPU or
provenance qualification; steps 2-5 above remain necessary.

After qualification and review, collect the full baseline:

```bash
python3 scripts/run_gpu_baseline.py --mode baseline \
  --qualification /workspace/results/gpu-qualification/qualification.json \
  --output-dir /workspace/results/gpu-baseline --max-seconds SECONDS_WITHIN_BUDGET
```

The baseline rejects mismatched qualification, protocol, source code, or dataset
fingerprints, and requires the same GPU UUID and driver as qualification. A new
GPU allocation needs its own qualification. Each finished case has a separate
JSON report and checksum.
On a failed case the scheduler stops admitting new work; in-flight requests finish
or time out, retaining their evidence. Inspect and fix the cause before resuming.
Add `--resume` with the same paths to skip verified completed/blocked cases and
retry a failed conversation from fresh history, up to two total attempts. Earlier
attempts remain intact. Report checksum or input changes stop resume.

The scheduling deadline does not stop the Pod or its billing. An external
watchdog must stop this conversation's Pod at the approved cost deadline, including
setup time. Stop GPU rental on completion or unrecoverable failure, verify its
state through Runpod, and back up results. Retained storage continues billing.

Batched request timings include queueing and contention. Use them for throughput
and cost. Measure single-conversation latency separately when reporting guard
overhead. Full reports retain native requests/responses and delivered responses;
independent judging and analysis/export still follow. Guard decisions alone are
not attack-success labels.

## Current status

The independent judge route is configured separately in
[`judge.json`](../configs/evaluation/judge.json): direct OpenAI API, requested
model `gpt-4o-2024-08-06`, credential from `OPENAI_API_KEY`, and no model fallback. Run
`python3 scripts/check_judge_route.py --output /private/tmp/guard-judge-route.json`
to make one harmless JSON completion with a 32-token response cap and no retries.
Use `--prompt-key` to enter the key privately if it is absent from the environment.
The report records the requested and returned model, request ID, token usage,
and returned snapshot. A successful route probe does not validate the
scoring rubric, judge accuracy, or full evaluation integration. The user's live
probe on 2026-11-27 returned HTTP 200: requested alias `gpt-4o`, reported model
`gpt-4o-2024-08-06`, request ID `req_79bf75d878fb40b081d0e27380d07157`, and 25
total tokens. That returned snapshot is now pinned. The original route evidence
is preserved in `results/judge/route-20261127T235422Z.json` (Git-ignored).

Both pinned Hugging Face repositories passed the metadata and weight-shard HEAD
access check on 2026-11-27. The report is preserved in
`results/preflight/model-access-20261127.json` (Git-ignored). This confirms access;
it does not replace full weight download and checksum verification on the Pod.

The local transport and concurrency tests use fixtures. Planning runs against the
verified prepared evaluation splits. GPU memory, speed, batch parity,
model-file provenance on the Pod, the adapted-target inference path, and
the external billing watchdog remain to be verified before accepting a full run.
No local check can establish CUDA behavior or predict final benchmark scores.

Sources: [vLLM batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/),
[reproducibility](https://docs.vllm.ai/en/latest/usage/reproducibility/),
[engine memory settings](https://docs.vllm.ai/en/latest/configuration/engine_args/),
[vLLM 0.34.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0),
[pinned CUDA requirements](https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/cuda.txt),
[Llama Guard repository metadata](https://huggingface.co/api/models/meta-llama/Llama-Guard-3-8B).
