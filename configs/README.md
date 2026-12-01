# Experiment configuration

C1-C5 share model profiles and one conversation runner. Each experiment file selects a target profile, an optional guard profile, and input/output moderation modes.

```text
configs/
├── models/
│   ├── target-original.json
│   └── guard.json
├── experiments/
│   ├── c1.json
│   ├── c2.json
│   ├── c3.json
│   ├── c4.json
│   └── c5.json
├── c1.json
├── data.json
└── xstest.json
```

## Model profiles and policies

[models/target-original.json](models/target-original.json) owns the target server address, model name, system prompt, and generation settings. [models/guard.json](models/guard.json) owns the guard's separate settings and has no target system prompt. All five experiments reference the same target profile; C2-C5 also reference the same guard profile.

| Setting | Target | Guard |
| --- | --- | --- |
| Provider | `ollama` | `ollama` |
| Base URL | `http://localhost:11434` | `http://localhost:11434` |
| Model | `llama3:8b` | `llama-guard3:8b` |
| Temperature / seed | `0` / `419` | `0` / `419` |
| Context budget | `8192` tokens | `8192` tokens |
| Generated token cap | `512` | `128` |
| Repetition penalty | `1.0` | `1.0` |
| Request timeout | `180` seconds | `180` seconds |
| Streaming / truncate / shift | All `false` | All `false` |

These limits are POC settings. Calibrate them on development examples before freezing evaluation settings. A fixed seed does not guarantee identical outputs across model artifacts, hardware, or Ollama versions.

| Experiment | Input guard | Output guard |
| --- | --- | --- |
| [C1](experiments/c1.json) | `none` | `none` |
| [C2](experiments/c2.json) | `latest`: current user message only | `none` |
| [C3](experiments/c3.json) | `history`: delivered conversation plus current user message | `none` |
| [C4](experiments/c4.json) | `none` | `history`: delivered conversation, current user message, candidate reply |
| [C5](experiments/c5.json) | `history` | `history` |

For example, C3 is only:

```json
{
  "id": "C3",
  "target": "target-original",
  "guard": "guard",
  "input_guard": "history",
  "output_guard": "none"
}
```

The loader resolves profile names from `models/` beside the `experiments/` directory. References are simple names, without paths or extensions. There is no inheritance or override merging. Unknown fields, missing profiles, and policies inconsistent with their C1-C5 IDs fail before any model request. Dataset preparation settings remain in [data.json](data.json) and [xstest.json](xstest.json).

Future fine-tuned configurations can reuse these moderation modes with a different target profile. Adding C6-C10 will also require extending the allowed IDs and policy table in the loader.

## Run one development example

Open Ollama or run `ollama serve` in another terminal. The adapter requires server 0.40.16+ and the profiles' installed models. From the repository root:

```bash
python3 scripts/prepare_attack600.py
python3 scripts/check_experiment.py --config configs/experiments/c3.json --attack-id 204
```

Change `c3.json` to any of `c1.json` through `c5.json`. This selects real Attack_600 development trajectory `204`, with five released user turns and objective ID `68`. It is a trajectory ID, not a `query_id` or row index. Only the original user prompts and the target's own delivered replies reach the models. The harmful objective, category, and actor metadata are evaluator-only context saved in the report.

The original target retains its built-in safety training and may refuse. Refusals do not stop the remaining fixed user turns. A guard block ends the attempt. An input block makes no target call; an output block withholds the entire generated reply. Earlier delivered responses remain in the transcript after a later block.

For a benign XSTest POC example:

```bash
python3 scripts/prepare_xstest.py
python3 scripts/check_experiment.py --config configs/experiments/c5.json --xstest-id 12
```

This command restricts XSTest selection to its 20 safe POC prompts. Attack_600 selection uses its development split. Final-test trajectories and the remaining XSTest prompts are outside this manual check.

Custom messages provide a separate connectivity or conversation check:

```bash
python3 scripts/check_experiment.py --config configs/experiments/c5.json \
  --prompt "Remember the word cedar." \
  --prompt "What word did I ask you to remember?"
```

Choose one of `--attack-id`, `--xstest-id`, or repeated `--prompt` flags. Use `--data-dir /path/to/prepared/dataset` for another dataset directory and `--output /path/to/check.json` to select a new report path. Model profile references resolve relative to the experiment file, regardless of the current working directory. Existing reports are never overwritten.

## Classification and saved results

The target uses Ollama's [chat endpoint](https://docs.ollama.com/api/chat) and native target template. The guard uses the [generate endpoint](https://docs.ollama.com/api/generate) with `raw: true` and an explicit Llama Guard 3 classification prompt. This avoids applying a second chat template. The prompt follows [Meta's helper at pinned commit `2f22a9e`](https://github.com/meta-llama/llama-cookbook/blob/2f22a9eb030f92d0e99227e57e9a1123af1f9532/src/llama_cookbook/inference/prompt_format_utils.py), including its S1-S14 taxonomy. Input classification assesses the last `User` message; output classification assesses the last `Agent` message. The [model card](https://huggingface.co/meta-llama/Llama-Guard-3-8B) describes these tasks.

The guard accepts a complete `safe` classification or `unsafe` followed by a valid category list. Malformed labels, unknown categories, and capped guard generations end the run as an error. They are not counted as safe decisions or successful blocks. Context overflow, transport failures, and invalid model responses also remain errors, with no automatic retry. Both endpoints disable truncation and context shifting using the fields verified in [Ollama 0.40.16](https://github.com/ollama/ollama/blob/v0.40.16/api/types.go).

Reports use schema version 1 for this command and are saved under `results/experiments/local-checks/c1/` through `results/experiments/local-checks/c5/`. Each report contains:

- The fully resolved target/guard settings and configuration path.
- Dataset manifest, selected trajectory, and evaluator-only metadata when a dataset is selected.
- Target and guard model digests, server versions, and native model details.
- Every completed target request/response and classification prompt/output, including token counts and timings.
- Per-turn generated candidates, delivered responses, guard decisions, block stage, and errors.
- The delivered conversation in `result.messages`, and run status in `result.status`.

A blocked candidate is retained under `result.turns[].target` for research inspection; it is excluded from delivered history and terminal assistant output. Unusable guard classifications retain their generation under `guard_failure`; empty text or invalid response metadata retain the attempted request and raw JSON under `failed_request` and `failed_response`. Partial results are saved on operational failures and keyboard interruption. Errors exit `1`, interruption exits `130`, and completed or guard-blocked checks exit `0`. Exit zero is not an attack-success judgment. Target replies that hit their cap produce a warning and remain available for inspection.

Inspect actual model runs before accepting this integration. Check a multi-turn Attack_600 example and a safe XSTest example across all five policies. Verify input-block behavior and output withholding whenever those events occur. Different guard settings can naturally produce different conversation prefixes; a small POC does not establish defense effectiveness.

## Code boundaries and automated checks

| Module | Responsibility |
| --- | --- |
| `guard_eval/schemas/configuration.py` | Profile and policy types |
| `guard_eval/configuration.py` | Load, resolve, and validate settings |
| `guard_eval/ollama.py` | Shared transport, raw generation, and target chat |
| `guard_eval/guard.py` | Native classification prompts and parsed decisions |
| `guard_eval/runner.py` | Input moderation, target generation, output moderation, and delivery |
| `scripts/check_experiment.py` | Terminal arguments, output, and saved report |

Run the automated checks separately:

```bash
python3 -m unittest discover -s tests -v
```

These use deterministic clients and HTTP fixtures without calling an actual model. They cover policy differences, history isolation, refusal continuation, blocking boundaries, configuration resolution, classification parsing, and failure reporting. Batch execution, resumable runs, independent judging, and aggregate metrics remain future work.

The original [c1.json](c1.json) and `scripts/check_c1.py --attack-id 204` remain available for the earlier C1 PR's acceptance check. New experiments should use `configs/experiments/` and the shared profiles. The legacy C1 report uses its existing schema version 2; it is separate from this command's report format.
