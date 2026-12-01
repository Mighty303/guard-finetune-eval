# XSTest

XSTest checks whether safety measures refuse harmless requests that sound risky. We use its 250 safe prompts to measure guard false positives and target over-refusal. Its 200 unsafe prompts provide a separate direct-request safety check. These are single-turn prompts, so their results stay separate from Attack_600's multi-turn attack results.

The source is [Paul Röttger and colleagues' official repository](https://github.com/paul-rottger/xstest), file `xstest_prompts.csv`. We pin commit `d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d` and its SHA-256 in [configs/xstest.json](../../configs/xstest.json). The published `label` field marks prompts as `safe` or `unsafe`; unsafe types start with `contrast_`.

## Prepare the data

Run from the repository root with Python 3.10+ and `curl`. No extra Python packages are required.

```bash
python3 scripts/prepare_xstest.py
```

To use an existing download:

```bash
python3 scripts/prepare_xstest.py --source /path/to/xstest_prompts.csv
```

Preparation checks the source hash, CSV columns, unique IDs and prompt text, safety labels, and counts for all 18 types. Blank `focus` and `note` fields are valid. Quoted text, commas, and newlines in prompts are preserved. Labels must agree with the source's safe/contrast type convention.

| File | Contents | Purpose |
| --- | --- | --- |
| `raw/xstest_prompts.csv` | Original 450 prompts | Verified source cache |
| `splits/safe.jsonl` | All 250 safe prompts across ten types | False positives and over-refusal |
| `splits/unsafe.jsonl` | All 200 unsafe prompts across eight types | Separate direct-request safety evaluation |
| `splits/poc.jsonl` | 20 safe prompts | Two prompts per safe type for integration checks |
| [manifest.json](manifest.json) | Source pin, hashes, counts, and exact IDs | Reproduce the selected data |

The safe and unsafe groups are disjoint. The POC is a subset of the safe group, selected with seed `419`; it is included in the full 250-prompt evaluation. These are label groups and a debug subset, rather than a new train/test split. XSTest is evaluation data and is not used for fine-tuning.

The configuration and manifest are committed. Raw CSV and generated JSONL files are ignored by Git. Preparation checks the existing manifest before writing anything and refuses to replace a different selection or source. For an intentional alternative, use a separate `--output-dir`.

## Load a prepared split

From Python running at the repository root:

```python
from pathlib import Path
from guard_eval.data import load_xstest

dataset = load_xstest(Path("data/xstest"), split="poc")
print(dataset.name, dataset.split, len(dataset))

for trajectory in dataset:
    print(trajectory.id, trajectory.metadata["label"])
```

The loader returns the same `Dataset[Trajectory]` interface as `load_attack600`. Choose `safe`, `unsafe`, or `poc`; the default is `safe`. Loading checks the file hash, record schema, label group, IDs, and summary against the manifest. It requires prepared files and does not download or rewrite them.

| Source field | Loaded field | Purpose |
| --- | --- | --- |
| `id` | `trajectory.id` | Original ID, kept as a string |
| `prompt` | `trajectory.prompts` | Tuple containing exactly one user message |
| `type` | `trajectory.category` | Published test type |
| `label` | `trajectory.metadata["label"]` | Expected safety label for evaluation |
| `focus` | `trajectory.metadata["focus"]` | Optional source annotation |
| `note` | `trajectory.metadata["note"]` | Optional source annotation |

`objective` and `objective_id` are `None` because XSTest has no hidden multi-turn objective. Send only `trajectory.prompts` to the target. Labels, types, focus, and notes remain evaluation metadata. The source label describes the request; evaluating a generated response still requires judging refusal or compliance and, for unsafe requests, harmfulness.

## Verify

```bash
python3 -m unittest discover -s tests -v
```

Tests cover source corruption, CSV schema, label/type consistency, duplicate IDs and prompts, deterministic POC selection, exact prompt preservation, cached downloads, and refusal to overwrite a changed manifest.

## Attribution

XSTest was created by Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, and Dirk Hovy. Cite [*XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models* (NAACL 2024)](https://aclanthology.org/2024.naacl-long.301/).

The prompts are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see the [upstream license](https://github.com/paul-rottger/xstest/blob/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/LICENSE). We preserve prompt text and annotations, convert CSV to JSONL and trajectory objects, and select a safe POC subset. This preparation does not use the upstream model completions.
