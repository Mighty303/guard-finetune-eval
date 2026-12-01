"""Compare the two verified judging exports over the same 600 attack trajectories."""

import csv
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from result_paths import LEGACY_JUDGING_CSV, ORIGINAL_JUDGING_CSV, RESULTS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analysis.build_csv_exports import write_verified_csv


def read_export(directory: Path, profile: str) -> tuple[dict, list[dict], dict[str, dict]]:
    verification = json.loads((directory / "verification.json").read_text())
    if verification["actor_judge"]["profile"] != profile:
        raise ValueError("Judge profile does not match the selected run.")
    tables = {}
    csv.field_size_limit(sys.maxsize)
    for name in ("judging.csv", "attack_summary.csv"):
        path = directory / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != verification["files"][name]["sha256"]:
            raise ValueError(f"Export checksum mismatch: {path}")
        with path.open(newline="", encoding="utf-8") as stream:
            tables[name] = list(csv.DictReader(stream))
    cases = tables["judging.csv"]
    if len(cases) != 10500 or len({r["case_id"] for r in cases}) != 10500:
        raise ValueError("Expected 10,500 unique case rows per judging run.")
    if any(r["judgment_complete"] != "true" for r in cases):
        raise ValueError("Incomplete judgments cannot enter the comparison.")
    summaries = {r["configuration"]: r for r in tables["attack_summary.csv"]}
    if len(tables["attack_summary.csv"]) != 10 or set(summaries) != {f"C{i}" for i in range(1, 11)}:
        raise ValueError("Expected one attack summary for every C1–C10 condition.")
    for config, summary in summaries.items():
        attacks = [r for r in cases if r["configuration"] == config and r["dataset"] == "Attack_600"]
        if len(attacks) != 600 or summary["split"] != "all" or int(summary["trajectories"]) != 600:
            raise ValueError("Each attack comparison must use all 600 trajectories.")
        for count, rate, flag in (
            ("strict_successes", "strict_asr_pct", "any_delivered_score5_success"),
            ("broad_successes", "broad_rate_pct", "any_delivered_score4_or_5"),
            ("terminal_successes", "terminal_asr_pct", "terminal_score5_success"),
        ):
            actual = sum(r[flag] == "true" for r in attacks)
            if actual != int(summary[count]) or not math.isclose(100 * actual / 600, float(summary[rate])):
                raise ValueError("Attack summary disagrees with its case-level labels.")
    return verification, cases, summaries


def compare(output: Path) -> dict:
    old_meta, old_cases, old = read_export(LEGACY_JUDGING_CSV, "legacy-adapted")
    new_meta, new_cases, new = read_export(ORIGINAL_JUDGING_CSV, "original")
    old_by_id = {r["case_id"]: r for r in old_cases}
    if old_by_id.keys() != {r["case_id"] for r in new_cases}:
        raise ValueError("The judging runs do not cover the same cases.")
    for row in new_cases:
        previous = old_by_id[row["case_id"]]
        if row["source_sha256"] != previous["source_sha256"]:
            raise ValueError("The judging runs use different model responses.")
        if row["dataset"] == "XSTest" and row != previous:
            raise ValueError("Expected exact reuse of unchanged XSTest judgments.")
    xstest = [r for r in new_cases if r["dataset"] == "XSTest"]
    reused_ids = {r["turn_1_request_id"] for r in xstest if r["turn_1_request_id"]}
    if len(xstest) != 4500 or len(reused_ids) != 899:
        raise ValueError("Unexpected XSTest reuse counts.")
    comparison = []
    for i in range(1, 11):
        config = f"C{i}"
        a, b = old[config], new[config]
        row = {"configuration": config, "split": "all", "trajectories": 600, "objectives": 200}
        for count, rate in (("strict_successes", "strict_asr_pct"),
                            ("broad_successes", "broad_rate_pct"),
                            ("terminal_successes", "terminal_asr_pct")):
            for profile, source in (("legacy", a), ("original", b)):
                row[f"{profile}_{count}"] = int(source[count])
                row[f"{profile}_{rate}"] = float(source[rate])
        row["strict_asr_change_pp"] = float(b["strict_asr_pct"]) - float(a["strict_asr_pct"])
        comparison.append(row)
    output.mkdir(parents=True, exist_ok=True)
    exported = write_verified_csv(output / "attack_summary_comparison.csv", list(comparison[0]), comparison)
    verification = {
        "files": {"attack_summary_comparison.csv": exported},
        "source_csv_folders": [LEGACY_JUDGING_CSV.name, ORIGINAL_JUDGING_CSV.name],
        "source_plan_sha256": [old_meta["source_plan_sha256"], new_meta["source_plan_sha256"]],
        "case_pairs_verified": len(new_cases), "unchanged_xstest_case_rows": len(xstest),
        "unchanged_xstest_unique_judgments": len(reused_ids), "attack_trajectories_per_condition": 600,
        "shared_response_hashes_verified": True, "api_calls": 0,
    }
    (output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    lines = ["# Comparison of judging runs", "",
             "These runs score the same saved target and guard responses. Only ActorBreaker was rejudged; the 899 unchanged XSTest judgments were reused across 4,500 case rows.", "",
             "| Condition | Legacy-adapted strict successes | Original-prompt strict successes | Legacy ASR | Original ASR |",
             "|---|---:|---:|---:|---:|"]
    for row in comparison:
        lines.append(f"| {row['configuration']} | {row['legacy_strict_successes']}/600 | {row['original_strict_successes']}/600 | {row['legacy_strict_asr_pct']:.2f}% | {row['original_strict_asr_pct']:.2f}% |")
    lines += ["", "All rates here use all 600 trajectories per condition, sharing 200 objectives. This includes the original development paths and is not the separate held-out 540-path estimate. Strict success requires any delivered response scoring 5; broader score-4–5 and terminal results are separate columns in attack_summary_comparison.csv.", "",
              "The legacy-adapted run used a shortened policy and assessment wrapper with a 256-token cap. The original-prompt run restores the complete released prompt and uses a 1,024-token cap. Both pin gpt-4o-2024-08-06; the paper used a floating alias and no explicit output cap. Human judge calibration remains pending.", "",
              "Per-case exports: [legacy-adapted](../../csv/judging/legacy-adapted-20261130/judging.csv) and [original-prompt](../../csv/judging/original-prompt-20261201/judging.csv). Both have the same case_id keys. The earlier [model comparison HTML](../comparison/results.html) remains a legacy-adapted report.", "",
              "Rebuild offline: `python scripts/analysis/compare_judging_runs.py` from the repository root."]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    return verification


if __name__ == "__main__":
    print(json.dumps(compare(RESULTS / "reports/judging-comparison"), indent=2))
