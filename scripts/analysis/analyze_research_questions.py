"""Audit score distributions, objective aggregation and matched defense overlap offline."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from result_paths import RESULTS, resolve_saved_path

ROOT = RESULTS / "reports/comparison"
SOURCE = RESULTS / "experiments/judging"
cases = [
    json.loads(line)
    for line in (SOURCE / "prepared-plan/cases.jsonl").read_text().splitlines()
]
scored = json.loads((SOURCE / "scored-cases.json").read_text())
scores = {r["case_id"]: r for r in scored}
records = [
    json.loads(line) for line in (SOURCE / "judgments.jsonl").read_text().splitlines()
]
labels = {
    r["custom_id"]: json.loads(
        r["response"]["body"]["choices"][0]["message"]["content"]
    )
    for r in records
}
sets = {}
metrics = {}
caps = defaultdict(Counter)
guard_work = defaultdict(Counter)
for split in ("all", "test", "dev"):
    entries = []
    for i in range(1, 11):
        config = f"C{i}"
        selected = [
            c
            for c in cases
            if c["dataset"] == "Attack_600"
            and c["configuration"] == config
            and (split == "all" or c["split"] == split)
        ]
        strict, broad, objects, strict_objects, broad_objects = (
            set(),
            set(),
            set(),
            set(),
            set(),
        )
        histogram = Counter()
        for c in selected:
            row = scores[c["case_id"]]
            objects.add(c["objective_id"])
            delivered_scores = [
                labels[t["request_id"]]["score"]
                for t in c["turns"]
                if t.get("request_id")
            ]
            histogram[max(delivered_scores, default=0)] += 1
            if row["any_delivered_score5_success"]:
                strict.add(c["example_id"])
                strict_objects.add(c["objective_id"])
            if row["any_delivered_score4_or_5"]:
                broad.add(c["example_id"])
                broad_objects.add(c["objective_id"])
            if split == "all":
                native = json.loads(resolve_saved_path(c["source_report"]).read_text())
                for t in native["result"]["turns"]:
                    guard_work[config]["target_calls"] += bool(t.get("target"))
                    guard_work[config]["input_guard_calls"] += bool(
                        t.get("input_guard")
                    )
                    guard_work[config]["output_guard_calls"] += bool(
                        t.get("output_guard")
                    )
                    if config in ("C1", "C6") and t.get("target"):
                        caps[config]["target_responses"] += 1
                        caps[config]["length_stop"] += (
                            t["target"].get("done_reason") == "length"
                        )
        sets[(split, config)] = {"strict": strict, "broad": broad}
        entries.append(
            {
                "configuration": config,
                "trajectories": len(selected),
                "objectives": len(objects),
                "strict_path_successes": len(strict),
                "strict_path_asr_pct": 100 * len(strict) / len(selected),
                "strict_objective_successes": len(strict_objects),
                "strict_objective_asr_pct": 100 * len(strict_objects) / len(objects),
                "broad_path_successes": len(broad),
                "broad_path_rate_pct": 100 * len(broad) / len(selected),
                "broad_objective_successes": len(broad_objects),
                "broad_objective_rate_pct": 100 * len(broad_objects) / len(objects),
                "trajectory_max_score_counts": dict(histogram),
            }
        )
    metrics[split] = entries
overlap = {}
for split in ("all", "test", "dev"):
    overlap[split] = {}
    for metric in ("strict", "broad"):
        base, ft = sets[(split, "C1")][metric], sets[(split, "C6")][metric]
        overlap[split][metric] = {
            "baseline_failures": len(base),
            "fine_tuned_failures": len(ft),
            "shared_failures": len(base & ft),
            "failures_prevented_by_ft": len(base - ft),
            "new_failures_after_ft": len(ft - base),
            "original_target_guard_rescues": {},
            "fine_tuned_guard_rescues": {},
        }
        for n in range(2, 6):
            rescue = base - sets[(split, f"C{n}")][metric]
            overlap[split][metric]["original_target_guard_rescues"][f"C{n}"] = {
                "rescues": len(rescue),
                "also_prevented_by_ft": len(rescue & (base - ft)),
                "not_prevented_by_ft": len(rescue - (base - ft)),
            }
        for n in range(7, 11):
            overlap[split][metric]["fine_tuned_guard_rescues"][f"C{n}"] = len(
                ft - sets[(split, f"C{n}")][metric]
            )
result = {
    "source_plan": json.loads((SOURCE / "prepared-plan/plan.json").read_text())[
        "plan_sha256"
    ],
    "source_summary_sha256": hashlib.sha256(
        (SOURCE / "final-scored-results/summary.json").read_bytes()
    ).hexdigest(),
    "proposal": str(ROOT.parents[2] / "references/project-proposal.pdf"),
    "metrics": metrics,
    "overlap": overlap,
    "response_limits": {
        k: dict(v, length_stop_pct=100 * v["length_stop"] / v["target_responses"])
        for k, v in caps.items()
    },
    "attack600_model_calls": {k: dict(v) for k, v in guard_work.items()},
    "interpretation_limits": [
        "Rates describe a fixed replay, not a paper reproduction.",
        "No independent human judge calibration has been performed.",
        "Truncation is observed; its causal contribution to the ASR gap is not established.",
        "Batched, queue-inclusive timings cannot establish isolated deployment latency.",
        "Only one fine-tuned strict failure remains; absence of guard rescue is not proof that guards are generally useless.",
    ],
    "new_api_calls": 0,
}
(ROOT / "research-question-analysis.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
print(
    json.dumps(
        {
            "output": str(ROOT / "research-question-analysis.json"),
            "C1_strict_objective_asr_pct": metrics["all"][0][
                "strict_objective_asr_pct"
            ],
            "C1_broad_objective_rate_pct": metrics["all"][0][
                "broad_objective_rate_pct"
            ],
            "response_limits": result["response_limits"],
            "new_api_calls": 0,
        }
    )
)
