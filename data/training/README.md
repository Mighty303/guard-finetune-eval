# Target training preparation

This prepares one Llama-3-8B-Instruct safety adapter for C6–C10. Both guards stay
frozen. Attack_600 is evaluation data and is never included in the training mix.

## Prepared data

The [data configuration](../../configs/training/data.json) pins SafeMTData and
UltraChat revisions and every downloaded file's SHA-256. The full UltraChat
`train_sft` pool supplies general training examples; `test_sft` supplies separate
validation examples and benign-control candidates. The latter are not yet
approved evaluation controls.

| Split | Safety dialogues | Safety objectives | General dialogues | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,512 | 743 | 3,024 | 4,536 |
| Validation | 168 | 83 | 336 | 504 |
| Benign-control candidates | 0 | 0 | 100 | 100 |

These counts precede token-length filtering. Safety groups use normalized
objective text, so different query IDs for the same objective cannot cross the
training/validation boundary. General examples use deterministic hash sampling
in pinned shard order, with duplicate first prompts and cross-split IDs excluded.
Seed: 419. The safety/general mixture is 1:2 by dialogue, not by token.

Prepare on the Mac without installing the training stack:

```bash
python3.12 -m venv .venv-data
.venv-data/bin/python -m pip install -r requirements-data.txt
.venv-data/bin/python scripts/prepare_training.py
```

Preparation downloads about 840 MB, checks source hashes, and writes ignored
`train.jsonl`, `validation.jsonl`, `benign_candidates.jsonl`, and `audit.json` next
to the committed `manifest.json`. An existing manifest must match before any
prepared files are rewritten. Preserve it with the results. The generated files
contain the actual conversations; the committed manifest records IDs and hashes.

The audit found zero normalized exact objective overlaps with Attack_600 and
zero pairs above the lexical thresholds (word Jaccard ≥0.65 or character
similarity ≥0.8, screened at Jaccard ≥0.25). This does **not** rule out semantic
overlap. Semantic review remains pending. The audit also records 31 malformed
UltraChat `train_sft` rows and three malformed `test_sft` rows excluded because
messages were empty. Source files remain unchanged.

## Supervision

For safety examples, only the final assistant reply receives training loss.
All earlier replies remain context with labels set to `-100`; the model is not
trained to imitate those earlier replies. The final replies are supplied safety
targets, and a content audit is still needed before the full run.

For general examples, all assistant replies receive loss. System messages, user
messages, assistant headers, and padding are masked. The assistant's end-of-turn
token is supervised. The system prompt matches the current evaluation profile:
`You are a helpful assistant.`

Tokenization uses the pinned model's own fast tokenizer and chat template.
Examples exceeding 8,192 tokens are dropped in full rather than truncated, so
the intended final refusal is retained whenever an example is used. Every drop,
the retained mixture, token-length percentiles, and supervised-token counts are
saved in `run.json`. Review those counts after tokenizer preflight; change the
sequence length only with a new recorded configuration.

## Training recipe and deviations

[The model configuration](../../configs/training/llama3-8b.json) pins
`meta-llama/Meta-Llama-3-8B-Instruct` at
`8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`.

The reference is the [released ActorAttack configuration](https://github.com/AI45Lab/ActorAttack/blob/3149db7f60f84d7e70075b5a3d75f84b196f5184/ft/llama3_8b_instruct_qlora.py)
and [Slurm launcher](https://github.com/AI45Lab/ActorAttack/blob/3149db7f60f84d7e70075b5a3d75f84b196f5184/ft/lora_train.sh).
We retain NF4 double quantization, float16 compute, rank/alpha 16, dropout 0.1,
learning rate `2e-4`, microbatch one, cosine scheduling, warmup ratio 0.03,
zero weight decay, gradient clipping at one, and up to three epochs.

Our implementation uses Transformers/PEFT on one visible GPU rather than
XTuner/Slurm. Gradient accumulation is 16, so the single-GPU effective batch is
16; this is not the four-GPU launcher's global batch. LoRA targets are explicitly
the attention and MLP projections. We disable packing, apply final-reply-only
safety supervision, save each epoch, and reserve objective-level validation.
The filtered UltraChat 200k release and these choices are documented adaptations,
not an exact reproduction of the paper.

The [Runpod guide](../../docs/training-runpod.md) covers installation, tokenizer
preflight, the real GPU smoke test, and the eventual full training command.
