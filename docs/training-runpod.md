# Runpod training handoff

The code and public datasets can be prepared before renting a GPU. No Pod has
been provisioned and no 8B training weights have been downloaded locally.

## Before starting a Pod

Request access to [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
using your own Hugging Face account. An Ollama installation does not grant access
to the original Hugging Face training weights. Access requires an approved
account and an authenticated download; see [Hugging Face's gated model guide](https://huggingface.co/docs/hub/models-gated).
Keep tokens in the local login or Runpod secret configuration.

Prepare the datasets using [the training data guide](../data/training/README.md).
The original evaluation results remain local. Do not use the 540 held-out attack
trajectories for training choices or checkpoint selection.

The local CPU smoke test uses a randomly initialized tiny Llama and synthetic
conversations. It checks finite loss, adapter changes, loss masking, padding, and
save/reload consistency. It does not establish that the 8B run fits or estimate
its speed. To repeat it after installing the training requirements:

```bash
python scripts/train_target.py --mode cpu-smoke --output-dir results/training/cpu-smoke
```

## Pod environment

Use a single visible NVIDIA GPU with 48 GB VRAM as the initial memory budget.
Fit at 8,192 tokens remains unverified until the smoke test. Choose a maintained
Linux CUDA/PyTorch template with Python 3.12 and persistent storage for the
checkout, Hugging Face cache, and checkpoints. Allow about 80 GB of persistent
disk for model caching and artifacts; this is a capacity budget, not a measured
peak. Record the selected image tag, GPU, driver, and CUDA versions in the run
notes. [Runpod templates](https://docs.runpod.io/pods/templates/overview) define the
container environment; use the console's current availability and pricing.

Clone this private repository using your own authenticated GitHub connection and
check out the reviewed training branch/commit. From the checkout:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt
python -m pip check
nvidia-smi
hf auth login
python scripts/prepare_training.py
```

The requirements pin PyTorch 2.8.0, Transformers 4.57.6, PEFT 0.18.1,
Accelerate 1.12.0, PyArrow 23.0.1, and Linux bitsandbytes 0.48.2. The Mac CPU
check uses the first five; CUDA/bitsandbytes compatibility must be checked on
the selected Pod. See the [bitsandbytes installation requirements](https://huggingface.co/docs/bitsandbytes/v0.48.2/en/installation).

Keep the Hugging Face cache on persistent storage, for example by setting
`HF_HOME` to a directory on your mounted volume. Preserve the output folders
before terminating the Pod; retained volumes can have separate storage charges.

## Preflight and GPU smoke test

```bash
python scripts/train_target.py --mode preflight --output-dir results/training/tokenizer-preflight
python scripts/train_target.py --mode smoke --output-dir results/training/gpu-smoke
```

Preflight downloads only tokenizer assets and scans both prepared splits. Inspect
`run.json` for lengths, dropped IDs, and the retained safety/general mix. This
step needs gated-model access but does not load the 8B model.

The real smoke test loads the pinned 8B model in NF4 and performs three optimizer
steps, including the longest retained training sequence and both supervision
policies. It records peak allocated/reserved GPU memory, finite loss, actual
adapter effect, and save/reload consistency. It uses accumulation one to keep
the check short; full training uses accumulation 16. Check the measured memory
and runtime before estimating the cost of three full epochs. Every invocation
requires a new output directory, and failures after setup are recorded in
`run.json`.

## Full training, after readiness checks

Finish semantic-overlap and safety-target review, establish an independent judge
on development results, and freeze the checkpoint-selection rule before the full
training run. Benign-control candidates need their own content review. These
reviews are not automatically performed by the training command.

```bash
python scripts/train_target.py --mode train --output-dir results/training/llama3-safety-419
```

The command saves an adapter each epoch and a final `adapter/`, without uploading
anything to Hugging Face or an experiment tracker. Select the checkpoint using
the documented development safety/utility rule; do not assume the final epoch
is best. `run.json` records model revision, resolved settings, input-manifest hash,
software versions, GPU, timing, memory, metrics, and failure details. Its GPU-hour
field covers this command's elapsed time, not the Pod's complete billable life.

Before final evaluation, implement adapter merging/export and C6–C10 checkpoint
integration, then verify the original and adapted targets use matched inference
precision and generation settings. Training uses original Hugging Face weights;
the current Ollama Q4_0 model is an inference artifact, not the training input.
Cached guard evaluation and independent judging remain separate work.
