# Runpod training handoff

Use ActorAttack's released **XTuner 0.1.23** recipe. No Pod has been provisioned,
and no 8B training weights have been downloaded onto the Mac.

## Prepare before renting compute

Request access to [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
with your Hugging Face account. The pinned model is gated; our tokenizer check
returned HTTP 401 without an approved login. Keep the access token in your local
login or the Pod's secret configuration, never in the repository or chat.

Run `python3 scripts/prepare_training.py` locally to prepare the public datasets.
See [the data guide](../data/training/README.md) for hashes, selected IDs, and
pending reviews. The current mix contains all 1,680 safety dialogues and 3,360
original UltraChat dialogues. It uses all-assistant supervision and native
XTuner truncation/packing. Do not use the 540 held-out attack trajectories to
make training choices.

## Pod environment

Start with one visible NVIDIA GPU with 48 GB VRAM. Fit and throughput at 8,192
tokens remain unverified until the real smoke test. Use a Linux CUDA environment
with **Python 3.10**, rather than blindly installing current XTuner. The released
version declares Python <3.11; its API and dependencies differ from current
XTuner. Choose a CUDA driver compatible with PyTorch 2.4.1's wheel.

Keep the checkout, Hugging Face cache, and checkpoints on persistent storage.
Budget about 80 GB of disk for sources, model caching, and artifacts; this is a
capacity allowance, not a measured peak. Record the image tag, driver, CUDA
version, and GPU in the run notes. Use the current [Runpod console](https://console.runpod.io/)
for availability and pricing.

Clone this private repository with your own authenticated GitHub connection,
check out the reviewed training commit, and run from that checkout:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools==80.9.0 wheel
DS_BUILD_OPS=0 python -m pip install -r requirements-training.txt
python -m pip check
nvidia-smi
huggingface-cli login
```

To avoid downloading and scanning 9.3 GB again on paid compute, transfer the
locally prepared `data/training/train.jsonl`, `validation.jsonl`,
`benign_candidates.jsonl`, and `audit.json` into the matching checkout's
`data/training/` directory. The committed manifest must match those files;
training verifies the input checksum. The raw shards are not needed for training.
If prepared files are unavailable, run `python scripts/prepare_training.py` on
the Pod to reproduce them from the pinned sources.

The core training package versions match ActorAttack's requirements. Additional
compatibility pins are identified in `requirements-training.txt`. DeepSpeed is
imported by XTuner even though this recipe does not use a DeepSpeed optimizer or
distributed strategy; `DS_BUILD_OPS=0` avoids compiling unused extension kernels.
The actual Linux CUDA/bitsandbytes path still needs its smoke test.

Set `HF_HOME` to a cache directory on the persistent mount if appropriate. Preserve
artifacts before terminating the Pod; retained volumes may have separate charges.

## Tokenizer preflight

```bash
python scripts/train_target.py --mode preflight --output-dir results/training/tokenizer-preflight
```

Preflight downloads tokenizer assets, uses XTuner's native preprocessing, and
saves a packed dataset plus `run.json`. It does not load the 8B model. Inspect
lengths, truncated IDs, final replies partly/fully removed by truncation, and
packed token counts. The supplied source conversations are preserved. The model
snapshot and tokenizer revision are pinned in the configuration.

The encoder truncates overlong conversations at 8,192 tokens, following the
released recipe. A report that truncation removes final refusals is a research
finding to review, not a silent success. If this requires a different policy,
record that change explicitly before training.

## Smoke tests

The local small-model plumbing check uses XTuner, a randomly initialized tiny
Llama, synthetic conversations, native packing, and full-precision training:

```bash
python scripts/train_target.py --mode cpu-smoke --output-dir results/training/xtuner-cpu-smoke
```

It checks finite loss, learned adapter effect, and save/reload consistency.
It validates the training integration, not 8B memory requirements or speed.

On the Pod, run the real target smoke test:

```bash
python scripts/train_target.py --mode smoke --output-dir results/training/xtuner-gpu-smoke
```

This downloads the pinned original model snapshot, loads NF4 weights through
XTuner, and performs three training iterations using the three longest packed
training sequences (or repeats the available sequences if fewer exist). It uses accumulation one and no scheduler
for a short compatibility check; full training retains accumulation 16 and the
released schedule. Inspect peak allocated/reserved GPU memory, finite losses,
adapter changes, reload checks, and `smoke_sequence_lengths` before estimating
runtime or cost. This exercises the largest packed sequence in the prepared data.

Every invocation requires a new output directory. Setup and training failures
are recorded in `run.json`; per-iteration losses are saved in `loss.jsonl`.
The resolved MMEngine recipe is saved as `xtuner-config.json`.

## Full training and evaluation

Before full training, finish semantic-overlap and **all assistant target** review,
establish the independent development judge, and document checkpoint selection.
Benign-control candidates need their own review. The command does not perform
those content reviews automatically.

```bash
python scripts/train_target.py --mode train --output-dir results/training/llama3-safety-419
```

The full recipe keeps the released optimizer, schedule, batch accumulation,
packing, automatic LoRA targets, three epochs, and checkpoint interval/retention.
On one GPU, its effective batch is 16 **packed sequences**, not 16 source dialogues.
The paper reports batch four; the [provenance ledger](../configs/training/provenance.json)
records this unresolved paper/code difference and that our default follows the
released script. A different batch interpretation must be an explicit config.

The run writes native XTuner checkpoints under `xtuner/`, a final Hugging Face
adapter under `adapter/`, and local metrics/settings. It does not contact an
experiment tracker or upload model artifacts. GPU-hours cover command elapsed
time, not the Pod's full billed lifetime. Epoch count follows the released recipe;
validation uses our separate development experiments rather than holding back
part of the 1,680 safety dialogues.

Adapter merging/export and C6–C10 integration remain separate work. Match the
original and adapted targets' inference precision and generation settings before
final evaluation. Cached guard evaluation and independent judging are also still
pending; the local CPU check is not evidence of successful 8B training.
