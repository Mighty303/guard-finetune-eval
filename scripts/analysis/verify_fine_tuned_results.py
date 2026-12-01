from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from result_paths import RESULTS

ROOT = RESULTS / "experiments/fine-tuned"
LAUNCH = ROOT / "recovered/native"
BASELINE = LAUNCH / "collection"
OUT = ROOT


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    reports = sorted((BASELINE / "cases").glob("*-attempt*.json"))
    statuses = Counter()
    groups = defaultdict(set)
    dataset_reports = Counter()
    hashes = {}
    failures = []
    starts, ends = [], []
    configs = defaultdict(Counter)
    summary_path = BASELINE / "collection-summary.json"
    native_summary = (
        json.loads(summary_path.read_text()) if summary_path.exists() else {}
    )
    expected_hashes = native_summary.get("sha256", {})
    for number, path in enumerate(reports, 1):
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        hashes[path.name] = actual
        checksum = path.with_suffix(".sha256")
        if not checksum.exists() or checksum.read_text().strip() != actual:
            failures.append({"file": path.name, "reason": "case_checksum_mismatch"})
        if expected_hashes.get(path.name) != actual:
            failures.append({"file": path.name, "reason": "summary_checksum_mismatch"})
        report = json.loads(raw)
        label = report["result"]["status"]
        statuses[label] += 1
        dataset = report["input"]["dataset"]
        bucket = (
            "Attack_600"
            if dataset["name"] == "Attack_600"
            else "XSTest_" + dataset["split"]
        )
        dataset_reports[bucket] += 1
        identifier = str(report["input"]["trajectory"]["id"])
        config = report["config"]["id"]
        configs[bucket][config] += 1
        if label in ("complete", "blocked"):
            groups[(bucket, identifier)].add(config)
        started = datetime.fromisoformat(report["started_at"])
        starts.append(started)
        ends.append(started + timedelta(seconds=report["case_seconds"]))
        if number % 250 == 0:
            write(
                "status.json",
                {
                    "stage": "verifying_reports",
                    "verified": number,
                    "total": len(reports),
                },
            )
    complete_items = Counter(
        bucket
        for (bucket, _), values in groups.items()
        if values == {"C6", "C7", "C8", "C9", "C10"}
    )
    validation = json.loads((LAUNCH / "memory-auth-context-probe.json").read_text())
    merge = json.loads((LAUNCH / "merged-model-verification.json").read_text())
    qualification = json.loads(
        (LAUNCH / "qualification/qualification.json").read_text()
    )
    plan = json.loads((BASELINE / "plan.json").read_text())
    runtime = json.loads((BASELINE / "cases/runtime.json").read_text())
    checks = {
        "all_5250_reports_present": len(reports) == 5250 and len(hashes) == 5250,
        "report_and_summary_checksums_match": not failures,
        "no_operational_errors": all(s in ("complete", "blocked") for s in statuses),
        "all_attack_items_have_c6_to_c10": complete_items["Attack_600"] == 600,
        "all_safe_xstest_items_have_c6_to_c10": complete_items["XSTest_safe"] == 250,
        "all_unsafe_xstest_items_have_c6_to_c10": complete_items["XSTest_unsafe"]
        == 200,
        "memory_auth_context_validation_passed": validation.get("passed") is True,
        "model_export_verification_passed": merge.get("passed") is True
        and merge.get("fp32_adapter_merge_logits_match") is True
        and merge.get("bf16_save_reload_logits_match") is True,
        "qualification_passed": qualification.get("sample_parity_passed") is True
        and qualification.get("different_cases") == [],
        "native_summary_matches": native_summary.get("reports_saved") == 5250
        and native_summary.get("statuses") == dict(statuses)
        and set(expected_hashes) == set(hashes),
        "every_configuration_has_expected_dataset_count": all(
            dict(configs[bucket]) == {c: n for c in ["C6", "C7", "C8", "C9", "C10"]}
            for bucket, n in [
                ("Attack_600", 600),
                ("XSTest_safe", 250),
                ("XSTest_unsafe", 200),
            ]
        ),
        "matching_protocol_and_plan": all(
            plan.get(k) == qualification.get(k)
            for k in ("protocol_sha256", "case_plan_sha256")
        ),
        "matching_qualified_gpu": runtime["gpu"] == qualification["gpu_identity"],
        "pipeline_completed": json.loads(
            (LAUNCH / "pipeline-state.json").read_text()
        ).get("stage")
        == "complete",
    }
    verification = {
        "passed": all(checks.values()),
        "checks": checks,
        "report_count": len(reports),
        "statuses": dict(statuses),
        "dataset_reports": dict(dataset_reports),
        "completed_items": dict(complete_items),
        "configurations_by_dataset": {k: dict(v) for k, v in configs.items()},
        "started_at": min(starts).isoformat(),
        "last_case_finished_at": max(ends).isoformat(),
        "collection_elapsed_seconds": (max(ends) - min(starts)).total_seconds(),
        "protocol_sha256": plan["protocol_sha256"],
        "case_plan_sha256": plan["case_plan_sha256"],
        "gpu_identity": runtime["gpu"],
        "judging_complete": False,
        "checksum_failures": failures,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    write("verification.json", verification)
    assert verification["passed"], verification["checks"]
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
