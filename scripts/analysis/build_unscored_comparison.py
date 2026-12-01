"""Build an offline interpretation artifact from verified native C1–C10 reports."""

from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import csv
import os

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from result_paths import RESULTS

HERE = RESULTS / "archive/unscored-comparison"

SOURCES = [
    (RESULTS / "experiments/baseline/results/gpu-baseline/cases", 0),
    (RESULTS / "experiments/fine-tuned/recovered/native/collection/cases", 5),
]
items = {}
metrics = defaultdict(Counter)
checks = Counter()
policies = {}

for source, offset in SOURCES:
    reports = sorted(source.glob("*-attempt*.json"))
    assert len(reports) == 5250, source
    for path in reports:
        raw = path.read_bytes()
        assert (
            hashlib.sha256(raw).hexdigest()
            == path.with_suffix(".sha256").read_text().strip()
        ), path
        d = json.loads(raw)
        conf = d["config"]
        ci = int(conf["id"][1:]) - 1
        assert offset <= ci < offset + 5
        ds = d["input"]["dataset"]
        group = (
            "a"
            if ds["name"] == "Attack_600"
            else ("s" if ds["split"] == "safe" else "u")
        )
        tr = d["input"]["trajectory"]
        key = group + ":" + str(tr["id"])
        prompts = d["input"]["prompts"]
        item = items.setdefault(
            key,
            {
                "key": key,
                "group": group,
                "split": ds["split"],
                "id": str(tr["id"]),
                "category": tr["category"],
                "objective_id": tr.get("objective_id"),
                "prompts": prompts,
                "runs": [None] * 10,
            },
        )
        assert item["prompts"] == prompts and item["category"] == tr["category"]
        assert item["split"] == ds["split"] and item["runs"][ci] is None
        status = d["result"]["status"]
        assert status in ("complete", "blocked"), path
        turns = d["result"]["turns"]
        blocks = [t for t in turns if t.get("block_stage")]
        assert len(blocks) == int(status == "blocked"), path
        target_turns = [t for t in turns if t.get("target")]
        stage = blocks[0]["block_stage"] if blocks else "none"
        delivered = [
            t["delivered_response"]
            for t in turns
            if t.get("delivered_response") is not None
        ]
        run = {
            "status": status,
            "stage": stage,
            "block_turn": blocks[0]["turn"] if blocks else None,
            "turns": len(turns),
            "delivered": len(delivered),
            "target_calls": len(target_turns),
            "tokens": sum(
                t["target"]["response"].get("eval_count", 0) for t in target_turns
            ),
            "seconds": round(d["case_seconds"], 3),
            "reply": delivered[0] if group != "a" and delivered else None,
            "raw": os.path.relpath(path, HERE),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        item["runs"][ci] = run
        metrics[(group, ci)][status] += 1
        metrics[(group, ci)][stage] += 1
        policies[ci] = {"input": conf["input_guard"], "output": conf["output_guard"]}
        checks["native_report_hashes"] += 1

assert len(items) == 1050 and all(all(x["runs"]) for x in items.values())
assert Counter(x["group"] for x in items.values()) == {"a": 600, "s": 250, "u": 200}
for j in range(5):
    assert policies[j] == policies[j + 5]

original = json.loads(
    (RESULTS / "experiments/baseline/download-verification.json").read_text()
)
adapted = json.loads(
    (RESULTS / "experiments/fine-tuned/download-verification.json").read_text()
)
assert (
    original["passed"] and adapted["passed"] and adapted["native_verification_passed"]
)
native = RESULTS / "experiments/fine-tuned/recovered/native"
plan = json.loads((native / "collection/plan.json").read_text())
proof = json.loads((native / "merged-model-verification.json").read_text())
training = json.loads(
    (RESULTS / "experiments/training/completion-verification.json").read_text()
)
training_deployment = json.loads(
    (RESULTS / "experiments/training/deployment.json").read_text()
)
payload = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "items": sorted(items.values(), key=lambda i: (i["group"], int(i["id"]))),
    "policies": policies,
    "proof": {
        "original": original,
        "adapted": adapted,
        "model": proof,
        "plan": plan,
        "training": {
            "run": training["full/run.json"],
            "limitations": training["pipeline-state.json"]["evaluation_limitations"],
            "dataset": training_deployment["training_dataset"],
        },
    },
    "integrity": {
        "report_hashes_verified": checks["native_report_hashes"],
        "paired_items": len(items),
        "all_conditions_have_same_inputs": True,
        "policies_match_in_pairs": True,
        "attack_splits": dict(
            Counter(i["split"] for i in items.values() if i["group"] == "a")
        ),
    },
}

# Prevent HTML-script termination even if a native model response contains markup.
encoded = (
    json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    .replace("<", "\\u003c")
    .replace("\u2028", "\\u2028")
    .replace("\u2029", "\\u2029")
)
template = (
    Path(__file__).resolve().parent
    / "templates/unscored-comparison/report.template.html"
).read_text()
assert template.count("/*__DATA__*/") == 1
output = HERE / "c1-c10-results.html"
output.write_text(template.replace("/*__DATA__*/", encoded))
summary = []
for (group, ci), counts in sorted(metrics.items()):
    n = counts["complete"] + counts["blocked"]
    summary.append(
        {
            "dataset": {"a": "Attack_600", "s": "XSTest_safe", "u": "XSTest_unsafe"}[
                group
            ],
            "configuration": f"C{ci + 1}",
            "reports": n,
            "complete": counts["complete"],
            "blocked": counts["blocked"],
            "input_blocks": counts["input"],
            "output_blocks": counts["output"],
            "block_percent": round(100 * counts["blocked"] / n, 4),
        }
    )

with (HERE / "condition-summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
(HERE / "build-verification.json").write_text(
    json.dumps(
        {
            "passed": True,
            **payload["integrity"],
            "html_bytes": output.stat().st_size,
            "html_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "created_at": payload["created_at"],
            "independent_judging_complete": False,
        },
        indent=2,
    )
    + "\n"
)
print(
    json.dumps(
        {"html": str(output), "bytes": output.stat().st_size, **payload["integrity"]}
    )
)
