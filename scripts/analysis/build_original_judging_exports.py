"""Export the completed original-prompt rejudging without replacing legacy CSVs."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from result_paths import RESULTS, resolve_saved_path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from guard_eval.judging.planning import build_plan, plan_fingerprint
from guard_eval.judging.results import decode_results, summarize
from guard_eval.judging.rubrics import JudgeSettings, actor_prompt_metadata
from scripts.analysis.build_csv_exports import (
    IDENTITY, JUDGING_TURN, SCORES, attack_summary, columns, identity,
    judging_row, read_jsonl, write_verified_csv,
)


@dataclass
class VerifiedRun:
    plan: dict
    cases: list[dict]
    requests: dict[str, dict]
    labels: dict[str, dict]
    scores: dict[str, dict]
    groups: list[dict]
    completion: dict


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_verified_run(source: Path) -> VerifiedRun:
    prepared, live = source / "prepared-plan", source / "full-live"
    plan = read_json(prepared / "plan.json")
    completion = read_json(live / "completion-verification.json")
    requests, cases = read_jsonl(prepared / "requests.jsonl"), read_jsonl(prepared / "cases.jsonl")
    fingerprint = plan_fingerprint(requests, cases)
    if fingerprint != plan["plan_sha256"] or fingerprint != completion["plan_sha256"]:
        raise ValueError("Prepared plan fingerprint mismatch.")
    settings = JudgeSettings(actor_max_tokens=plan["actor_judge"]["max_completion_tokens"])
    if plan["actor_judge"] != actor_prompt_metadata(settings):
        raise ValueError("Expected the complete original ActorBreaker prompt profile.")
    if not completion["complete"] or completion["judgment_errors_or_missing"]:
        raise ValueError("The source judging run is incomplete.")
    # Rebuild from the native reports: verifies sidecars, delivered evidence,
    # exact original-prompt request bodies, guard blocks and turn mappings.
    directories = list(dict.fromkeys(resolve_saved_path(c["source_report"]).parent for c in cases))
    rebuilt, _, _ = build_plan(directories, settings)
    if rebuilt["plan_sha256"] != fingerprint:
        raise ValueError("Native evidence does not reproduce the saved judging plan.")
    labels, errors = decode_results(requests, read_jsonl(live / "judgments.jsonl"))
    if errors:
        raise ValueError(f"Missing or invalid judgments: {len(errors)}")
    groups, scored = summarize(cases, labels)
    if groups != read_json(live / "summary.json") or scored != read_json(live / "scored-cases.json"):
        raise ValueError("Recomputed judgments differ from the saved results.")
    if not all(g["judging_complete"] for g in groups):
        raise ValueError("Incomplete metric groups.")
    return VerifiedRun(plan, cases, {r["custom_id"]: r for r in requests}, labels,
                       {r["case_id"]: r for r in scored}, groups, completion)


def export(source: Path, output: Path) -> dict:
    run = load_verified_run(source)
    case_ids = {c["case_id"] for c in run.cases}
    expected = {(f"C{i}", dataset, split): count for i in range(1, 11)
                for dataset, split, count in (("Attack_600", "all", 600),
                                               ("XSTest", "safe", 250), ("XSTest", "unsafe", 200))}
    observed = Counter((c["configuration"], c["dataset"], identity(c)["split"]) for c in run.cases)
    if (len(case_ids) != len(run.cases) or observed != expected
            or any(identity(c)["matched_case_id"] not in case_ids for c in run.cases)):
        raise ValueError("Expected all 10,500 unique paired study cases.")
    summary = attack_summary(run.cases, run.scores)
    for row in summary:
        saved = next(g for g in run.groups if (g["configuration"], g["dataset"], g["split"])
                     == (row["configuration"], "Attack_600", "all"))
        for field, metric in (("strict_asr_pct", "any_delivered_score5_asr"),
                              ("broad_rate_pct", "any_delivered_score4_or_5_rate"),
                              ("terminal_asr_pct", "terminal_score5_asr")):
            if abs(row[field] - 100 * saved[metric]) > 1e-10:
                raise ValueError("All-600 summary does not match the source results.")
    cases = sorted(run.cases, key=lambda c: (int(c["configuration"][1:]), c["dataset"],
                                           identity(c)["split"], int(c["example_id"])))
    evidence = [judging_row(c, run.scores[c["case_id"]], run.labels, run.requests) for c in cases]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".original-csv-", dir=output) as directory:
        temporary = Path(directory)
        files = {}
        for name, fields, rows in (
            ("judging_original_prompt.csv", columns(IDENTITY + SCORES, JUDGING_TURN, 5), evidence),
            ("attack_summary_original_prompt.csv", list(summary[0]), summary),
        ):
            files[name] = write_verified_csv(temporary / name, fields, rows)
        archive = read_json(source / "full-live/archive-verification.json")
        verification = {
            "schema_version": 1, "files": files,
            "source_plan_sha256": run.plan["plan_sha256"],
            "actor_judge": run.plan["actor_judge"], "judge_model": run.plan["judge_model"],
            "attack_evaluation_split": "all", "attack_trajectories_per_configuration": 600,
            "attack_objectives_per_configuration": 200, "attack_categories_per_configuration": 6,
            "source_splits_retained": True, "native_reports_sha256_verified": len(run.cases),
            "unique_validated_judgments": len(run.labels), "metric_groups_verified": len(run.groups),
            "case_ids_unique_and_paired": True, "all_csv_cells_round_trip_verified": True,
            "source_archive": {"name": Path(archive["archive"]).name,
                               "sha256": archive["sha256"], "bytes": archive["bytes"]},
            "run_verification": run.completion,
            "api_calls": 0,
        }
        for name in files:
            (temporary / name).replace(output / name)
        (output / "verification_original_prompt.json").write_text(
            json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    return verification


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="Saved run containing prepared-plan/ and full-live/.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "csv")
    args = parser.parse_args()
    print(json.dumps(export(args.run_dir, args.output_dir), indent=2))
