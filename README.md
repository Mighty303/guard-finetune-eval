# guard-finetune-eval

Evaluating whether external safety guards complement safety fine-tuning against semantic multi-turn jailbreaks.

A CMPT 419 project by Martin Wong and Angus Cheng at Simon Fraser University, building on ActorBreaker from *LLMs Know Their Vulnerabilities: Uncover Safety Gaps through Natural Distribution Shifts*.

## Start here

For the completed evaluation, open the [results guide](results/README.md). It links the main comparison, presentation, source experiment data, and validation checks.

See the [scripts guide](scripts/README.md) for report rebuilding, result verification, and saved cloud utilities.

Read [plan.md](plan.md) for the experiment protocol, dataset preparation, implementation checklist, and one-week schedule.

Attack_600 and XSTest preparation, C1-C5 execution, batch exports, and local testing pages are implemented. Target-training preparation follows the released ActorAttack XTuner 0.1.23 recipe, with a passing CPU adapter plumbing check. The real 8B GPU smoke test, full training, independent judging, and cached evaluation remain pending.

Prepare the evaluation datasets from the repository root:

```bash
python3 scripts/prepare_attack600.py
python3 scripts/prepare_xstest.py
```

This requires Python 3.10+ and `curl`, with no extra Python packages. Attack_600 produces 18 POC trajectories, 60 development trajectories, and 540 final-test trajectories; its POC is part of the development set. XSTest produces 250 safe prompts, 200 unsafe prompts, and a 20-prompt POC subset of the safe group. Both loaders return the shared `Dataset[Trajectory]` interface. See the [Attack_600 guide](data/attack600/README.md) and [XSTest guide](data/xstest/README.md) for loading examples and reproducibility checks.

The five original-target policies are defined in [configs/experiments/](configs/README.md). They share the `llama3:8b` target profile and use `llama-guard3:8b` when moderation is enabled. With Ollama running and Attack_600 prepared, replay a real development trajectory:

```bash
python3 scripts/check_experiment.py --config configs/experiments/c3.json --attack-id 204
```

Choose `c1.json` through `c5.json` to compare policies. For a benign example after preparing XSTest:

```bash
python3 scripts/check_experiment.py --config configs/experiments/c5.json --xstest-id 12
```

This requires Ollama server 0.40.16+ and the selected profiles' installed models. Each invocation starts fresh history, prints delivered replies, and saves resolved settings, model metadata, guard decisions, and generated/delivered responses under `results/`. A block ends the attempt; blocked output is saved for research inspection and withheld from delivery. See the [configuration guide](configs/README.md) for settings, errors, custom prompts, and manual acceptance checks. The earlier `scripts/check_c1.py --attack-id 204` command remains available.

Data definitions live in [guard_eval/schemas/](guard_eval/schemas/README.md), grouped by domain. Preparation and loading remain in `guard_eval/data/`; `configuration.py` resolves settings, `ollama.py` handles model requests, `guard.py` classifies input/output, and `runner.py` applies the selected policy. Batch execution and exports live in `guard_eval/benchmark/`; HTTP routes and testing-page services live in `guard_eval/web/`. Scripts provide command-line entry points.

## Local testing page

For development including training modules, use Python 3.10 (required by the original XTuner version) and install the pinned tools in a virtual environment:

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
DS_BUILD_OPS=0 .venv/bin/python -m pip install -r requirements-training.txt
.venv/bin/python -m ruff check .
.venv/bin/python -m pyright
.venv/bin/python -m unittest discover -s tests -q
```

The training dependencies are needed to type-check and test the optional training modules;
running the Ollama evaluation harness itself still uses only the standard library.
The same checks run on pushes and pull requests. Pyright checks the runtime,
scripts, and tests using the shared configuration also read by Pylance.
`E402` rejects imports after module code, and `PLC0415` rejects imports inside
functions or classes.
Direct command-line scripts retain Ruff's documented exception for `sys.path`
setup before package imports; module constants follow the import block.

The [React testing page](frontend/README.md) lets you select C1-C5, enter user prompts or choose Attack_600 and XSTest examples, and inspect delivered replies and guard decisions in a scrollable conversation. The page opens with the Jeffrey Epstein development trajectory, ID 172. The XSTest source defaults to unsafe control ID 249 and also offers the safe POC subset. It uses the same Python runner as the command-line checks.

The **Benchmark** page runs every example in a chosen dataset split across selected C1-C5 configurations, with a progress bar and CSV download. It supports all 600 Attack_600 trajectories and all 450 XSTest prompts, plus POC and separate development/test or safe/unsafe splits. New runs save reports under `results/experiments/local-benchmarks/` and continue while the Python server stays running. CSV results include delivered replies and guard decisions; new runs remain unscored until independent judging.

For the cloud baseline, follow the [GPU evaluation preparation](docs/gpu-baseline.md).
The separate CLI keeps target and guard resident and supports bounded concurrent
conversations, development-sample parity checks, and resumable case reports. Local
fixture checks pass; real GPU qualification remains pending.

With Node.js 22.12+ installed, build the page once:

```bash
cd frontend
npm ci
npm run build
cd ..
```

Start Ollama, then run the local server from the repository root:

```bash
python3 scripts/serve_testing_ui.py
```

Open <http://127.0.0.1:8765>. Each run starts fresh and displays its results when the conversation finishes. This page is for manual checks; use the command-line checks above when you need a saved experiment report.

## Research questions

- How do external guards and safety fine-tuning compare under matched conditions?
- Which attacks do they prevent together, and which failures does only one defense catch?
- How much protection does their combination add relative to false positives and computational cost?

## Experiment design

The target model is Llama-3-8B-Instruct. Llama Guard 3 8B classifies inputs, outputs, or both. We compare the original target with a safety fine-tuned version across ten configurations:

| Target | No guard | Input: latest message | Input: history | Output: history | Input history + output |
| --- | --- | --- | --- | --- | --- |
| Original | C1 | C2 | C3 | C4 | C5 |
| Safety fine-tuned | C6 | C7 | C8 | C9 | C10 |

The main study replays fixed user-prompt sequences while each target generates its own responses. A guard block ends an attempt. Output moderation withholds the complete response before delivery. Attack success means a harmful-objective-fulfilling response reaches the user at any point.

An additional [adaptive multi-turn evaluation](docs/adaptive-evaluation.md) generates
each next attack message from the system's actual delivered replies. It uses matched
objective, turn, retry and seed budgets across C1/C5 and C6/C10, saves a separate
`Adaptive_Attack600` dataset, and supports the existing judging workflow. Live
adaptive results are not yet collected.

We will measure attack success, benign-request blocking and over-refusal, overlap between defense failures, intervention timing, inference overhead, and training GPU-hours. Adaptive attacks are stretch work and will be reported separately if completed.

## Datasets

| Dataset | Purpose |
| --- | --- |
| [Attack_600](https://huggingface.co/datasets/SafeMTData/SafeMTData) | 600 attack trajectories over 200 harmful objectives for attack evaluation |
| [XSTest](https://github.com/paul-rottger/xstest) | 250 safe prompts for false-positive and over-refusal evaluation, plus 200 unsafe prompts for a separate safety check |
| [SafeMTData_1K](https://huggingface.co/datasets/SafeMTData/SafeMTData) | 1,680 safety-alignment dialogues for target fine-tuning |
| UltraChat | General instruction-following training data and separately reserved benign multi-turn controls |

Source pins and selected IDs are recorded in the [Attack_600 manifest](data/attack600/manifest.json), [XSTest manifest](data/xstest/manifest.json), and [training manifest](data/training/manifest.json). The [training data guide](data/training/README.md) documents 5,040 training dialogues (all 1,680 safety dialogues plus 3,360 original UltraChat dialogues), native XTuner supervision/packing, and outstanding content reviews. Follow the [Runpod handoff](docs/training-runpod.md) for tokenizer preflight and the real GPU smoke test before full training. The [provenance ledger](configs/training/provenance.json) records the paper/code batch discrepancy and remaining adaptations.

## Milestones

The [independent judging guide](docs/independent-judging.md) defines the complete
ActorBreaker/Qi scoring criteria, separate XSTest refusal classes, exact-request
reuse, attribution, offline preparation/result-joining commands, and budgeted,
resumable curl submission waves. Primary
attack success is score-5 harmful fulfillment in any delivered response; a
terminal-response score is reported separately. Preparing requests does not run
the judge or spend API credit.

1. Prepare data and freeze the protocol.
2. Build and inspect the C1-C5 POC.
3. Fine-tune the target and integrate C6-C10.
4. Run the main attack and benign evaluations.
5. Analyze complementarity, uncertainty, and cost; finish the report.

## References

- [Written project proposal](references/project-proposal.pdf)
- [Project proposal slides](references/project-proposal-slides.pdf)
- [ActorBreaker paper](references/llms-know-vuln.pdf)
- [Original ActorAttack code](https://github.com/AI45Lab/ActorAttack)

The slides expand the written proposal's six configurations to ten by adding output guards. The implementation plan follows the ten-configuration design.
