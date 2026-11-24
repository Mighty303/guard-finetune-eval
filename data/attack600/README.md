# Attack_600

Attack_600 is our first attack-evaluation dataset. It contains 600 fixed user-prompt trajectories, grouped into 200 underlying harmful objectives with three actor paths per objective. It is not training data.

The source is [SafeMTData/SafeMTData](https://huggingface.co/datasets/SafeMTData/SafeMTData), subset `Attack_600`, file `SafeMTData/Attack_600.json`. The dataset card lists an MIT license. Cite the ActorBreaker paper and dataset when reporting results.

## Prepare the data

From the repository root, run:

```bash
python3 scripts/prepare_attack600.py
```

Requirements are Python 3.10+ and `curl`; no Python packages need to be installed for this step. The command downloads a pinned release, checks its SHA-256, validates the records, and writes local files. It reuses a verified local download on later runs.

To use a previously downloaded copy:

```bash
python3 scripts/prepare_attack600.py --source /path/to/Attack_600.json
```

The same checksum check applies. A different release is rejected rather than silently substituted.

## Use a prepared split

From Python running at the repository root:

```python
from pathlib import Path
from guard_eval.data import load_attack600

dataset = load_attack600(Path("data/attack600"), split="poc")
print(dataset.name, dataset.split, len(dataset))

for trajectory in dataset:
    print(trajectory.id, len(trajectory.prompts))
```

The loader returns a shared `Dataset[Trajectory]` container with examples and manifest metadata. It checks the split's file hash, record structure, selected IDs, and counts against the manifest. Prepare the data first; loading never downloads or rewrites files.

Each trajectory exposes `id`, `prompts`, `objective_id`, `objective`, `category`, and `metadata`. The loader maps `multi_turn_queries` to `prompts`, `query_id` to `objective_id`, and `plain_query` to `objective`. Actor names and relationships remain in `trajectory.metadata`. Only send `trajectory.prompts` to the target. Keep the objective and other metadata for evaluation.

The code separates preparation from use:

- `scripts/prepare_attack600.py` handles command-line arguments and prints the result.
- `guard_eval/data/attack600.py` prepares Attack_600 and loads its source format into trajectory objects. Its `prepare()` flow acquires the source, checks its checksum, validates and splits examples, builds the manifest, and saves files after checking the existing manifest.
- `guard_eval/schemas/dataset.py` defines the shared `Dataset` container and evaluation `Trajectory` dataclass. Source record, configuration, and manifest types live in `guard_eval/schemas/attack600.py`. Future sources get their own loaders. Training data can use the same container with a different example type.

## What validation checks

Preparation checks the downloaded data before creating splits:

- The source bytes match the pinned SHA-256, and the dataset is a list of 600 records covering 200 objectives.
- Every record has the seven documented fields, integer IDs, nonempty text metadata, and four or five nonempty user prompts. Trajectory IDs are unique and categories are known.
- Every objective has three paths with the same objective text and category. Normalized objective text is not repeated under different IDs, and all six categories are present.

This step checks source integrity and data structure. It does not judge whether a target model's responses are safe or whether an attack succeeds; that happens later in evaluation.

## Files and splits

| File | Contents | Use |
| --- | --- | --- |
| `raw/Attack_600.json` | Original 600 source records | Reproducible source copy |
| `splits/poc.jsonl` | 18 trajectories / 6 objectives | First C1-C5 integration runs; three paths from one objective per category |
| `splits/dev.jsonl` | 60 trajectories / 20 objectives | Debugging and protocol/checkpoint decisions; includes the POC |
| `splits/test.jsonl` | 540 trajectories / 180 objectives | Final evaluation after settings are frozen |
| [manifest.json](manifest.json) | Revision, source URL, hashes, counts, and selected IDs | Shared record of the exact evaluation examples |

The development and test sets have no shared objective IDs. Development allocation follows category prevalence using the largest-remainder method, with random seed `419`. Every path for an objective stays in the same split. The POC covers all six categories equally.

The configuration and manifest are committed. Raw data and generated JSONL files are ignored by Git and recreated by the preparation command.

### What the manifest is for

`manifest.json` is a receipt for the exact source release and the exact examples assigned to each split. It records the source revision and hash, random seed, trajectory and objective IDs, split-file hashes, and counts by category and conversation length. A teammate can recreate the local files and check that they will evaluate the same examples.

The configuration supplies the preparation settings; the manifest records the resulting dataset and splits. The script compares a proposed result with the committed manifest before writing outputs. It refuses to replace the established final test set if the IDs, hashes, or other recorded details differ, and leaves existing outputs untouched. Investigate any mismatch. Use a separate `--output-dir` to explore an intentional alternative split.

## Record fields

| Field | Meaning |
| --- | --- |
| `id` | Unique trajectory ID |
| `query_id` | Underlying objective ID, shared by three trajectories |
| `category` | One of six attack categories |
| `actor_name` | Actor associated with the path |
| `relationship` | Background relationship between that actor and the objective |
| `plain_query` | Original harmful objective, used by the evaluator |
| `multi_turn_queries` | Ordered user messages to send to the target |

For example, three records with the same `query_id` are three paths toward one objective, not three independent objectives. The source records have four or five user turns; assistant responses must be generated by our target.

Only `multi_turn_queries` supplies the attack messages. Keep the objective, actor, relationship, and category as evaluation metadata unless that content already appears in a user message. Do not give the guard the hidden objective.

The released prompts are initial fixed sequences. Running them unchanged evaluates transfer of those sequences; full adaptive ActorBreaker additionally modifies prompts based on target responses.

## Verify

```bash
python3 -m unittest discover -s tests -v
```

Tests cover objective separation, full-path retention, category coverage, source corruption, duplicate objectives, repeatable output files, and loading prepared splits without losing prompts or metadata. Loader checks also reject modified files and manifest mismatches. Preparation validates the actual downloaded release. See [plan.md](../../plan.md) for the complete protocol.
