# Target training preparation

Train one Llama-3-8B-Instruct safety adapter for C6–C10 using the released
ActorAttack XTuner recipe. Both guards stay frozen. Attack_600 is evaluation
input and never enters the training mixture.

## Data and reproducibility

The [data configuration](../../configs/training/data.json) pins SafeMTData and the
original `openbmb/UltraChat` release, including the SHA-256 of every source file.
UltraChat's original project linked `stingning/ultrachat`, which now redirects to
`openbmb/UltraChat`. We use its ten original JSONL shards, not UltraChat 200k.
The exact general-conversation IDs used by the authors were not released; ours
are selected deterministically, before looking at evaluation outcomes.

| Selection | Safety dialogues | Safety objectives | General dialogues | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,680 | 826 | 3,360 | 5,040 |
| Reserved benign-control candidates | 0 | 0 | 100 | 100 |

All 1,680 supplied safety dialogues are used, matching the paper's SFT_1680
setting. The 1:2 mixture counts original dialogues, not tokens or packed
sequences. There is no safety training/validation holdout by default. The
separate 60 Attack_600 development trajectories support development checks;
the 540 held-out trajectories remain reserved for final evaluation. The
reserved general conversations are candidates only and require benignness
review before evaluation. They are disjoint from training IDs and first prompts.

Preparation uses Python's standard library and `curl`:

```bash
python3 scripts/prepare_training.py
```

The original sources total about 9.3 GB. Downloads are cached under ignored
`raw/`; hashes are checked using bounded-memory reads. Preparation streams the
UltraChat shards rather than loading the entire release into memory. It writes
ignored `train.jsonl`, empty `validation.jsonl`, `benign_candidates.jsonl`, and
`audit.json` next to the committed schema-version-2 `manifest.json`. An existing
manifest must match before prepared files can be rewritten. A different data
protocol requires a separate output directory and manifest.

The audit found zero normalized exact safety/attack objective matches and zero
pairs above the lexical thresholds (word Jaccard ≥0.65 or character similarity
≥0.8, screened at Jaccard ≥0.25). Semantic separation is not established by those
checks; content and semantic-overlap review remain pending. The original
UltraChat scan excluded 153 malformed conversations, with reasons and IDs in
`audit.json`. Its parser preserves occasional adjacent JSON objects that lack a
separating newline. The downloaded files are never edited.

## Supervision and tokenization

The released ActorAttack dataset builder exports user/assistant messages without
final-reply-only loss masking. We follow that pipeline: **all supplied assistant
replies receive loss**, for both safety and general conversations. User text and
formatting headers are context with labels set to `-100`. Assistant end-of-turn
suffixes receive loss. Audit every assistant target before full training,
including earlier replies; a safe final reply does not establish that all earlier
replies are safe.

The exporter supplies assistant `loss` flags as the string `"true"`. This preserves
all-assistant supervision while avoiding XTuner 0.1.23's mapper bug: its default
boolean value is passed to `.lower()`. No XTuner source is patched.

We use the pinned model's tokenizer with XTuner's **`llama3_chat` template**,
`openai_map_fn`, `encode_fn`, and `process_hf_dataset`. We do not inject a new
training system message. This matches the released preprocessing rather than the
previous draft's custom Hugging Face chat-template implementation.

XTuner's encoder keeps the first **8,192 tokens** of overlong conversations, then
its native packer combines encoded conversations into training sequences.
`run.json` reports original lengths, truncated IDs, cases with a partly or fully
removed final reply, examples without supervised tokens, packed sequence counts,
and supervised-token counts. Inspect these results after tokenizer preflight.
This is the released behavior; any change to preserve overlong refusals would be
a separately documented adaptation. We no longer drop entire overlong examples
as the draft originally proposed.

## Training recipe

The [model settings](../../configs/training/llama3-8b.json) and
[provenance ledger](../../configs/training/provenance.json) identify the reference:
[ActorAttack commit 3149db7](https://github.com/AI45Lab/ActorAttack/blob/3149db7f60f84d7e70075b5a3d75f84b196f5184/ft/llama3_8b_instruct_qlora.py).
Its [requirements](https://github.com/AI45Lab/ActorAttack/blob/3149db7f60f84d7e70075b5a3d75f84b196f5184/requirements.txt)
pin **XTuner 0.1.23**, MMEngine 0.10.4, PyTorch 2.4.1, Transformers 4.44.2,
PEFT 0.12.0, and Datasets 3.0.0. XTuner 0.1.23 requires **Python 3.10** here
(it declares Python <3.11). Supporting-library pins are listed separately in
`requirements-training.txt`; the authors did not pin all of them.

We retain NF4 double quantization, float16 compute, LoRA rank/alpha 16, dropout
0.1, learning rate `2e-4`, AdamW betas (0.9, 0.999), zero weight decay, clip norm
one, microbatch one, accumulation 16, three epochs, and the original linear
warmup/cosine schedule. XTuner selects LoRA linear layers automatically, just as
in the released script. Checkpoints are saved every 500 micro-iterations, keeping
two and saving the final checkpoint.

**Batch discrepancy:** the paper's Appendix D.2 reports batch size four. The
released config specifies microbatch one and accumulation 16; the Slurm launcher
requests four GPUs but does not establish the actual world size. Our default
follows the released code, with one visible GPU: **16 packed sequences per update**
(apart from final partial accumulation). This is not 16 original dialogues and
must not be described as matching the paper's reported batch four. The run record
preserves the distinction.

The Runpod adaptation replaces Slurm and cluster paths with a single-GPU runner
and a local snapshot of the pinned model revision. Logging is local, seed 419 is
recorded, and unrelated demonstration-generation hooks are omitted. The
[Runpod guide](../../docs/training-runpod.md) covers preflight, the actual GPU
smoke test, and full training. No actual 8B CUDA training has been validated yet.
