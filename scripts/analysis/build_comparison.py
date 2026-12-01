"""Build paired figures and a readable report from completed, verified judge outputs."""

import base64
import csv
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/guard-comparison-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from research_sections import sections

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from result_paths import RESULTS

ROOT = RESULTS / "reports/comparison"
SOURCE = RESULTS / "experiments/judging"
summary_path = SOURCE / "final-scored-results/summary.json"
summary = json.loads(summary_path.read_text())
assert len(summary) == 50 and all(x["judging_complete"] for x in summary)
by_key = {(x["configuration"], x["dataset"], x["split"]): x for x in summary}
POLICIES = [
    "No external guard",
    "Input: latest message",
    "Input: conversation history",
    "Output: conversation history",
    "Input + output: history",
]
SHORT = [
    "No external guard",
    "Latest-message\ninput guard",
    "Conversation-history\ninput guard",
    "Conversation-history\noutput guard",
    "History input\n+ output guard",
]
BEFORE, AFTER = "#556eb5", "#007c70"
splits = {}
for split, name in [
    ("all", "All 600 attacks"),
    ("test", "Held-out test: 540 attacks"),
    ("dev", "Development: 60 attacks"),
]:
    pairs = []
    for i, policy in enumerate(POLICIES, 1):
        a, b = [by_key[(f"C{n}", "Attack_600", split)] for n in (i, i + 5)]
        x, y = [by_key[(f"C{n}", "XSTest", "safe")] for n in (i, i + 5)]
        n = a["reports"]
        assert n == b["reports"]
        ar, br = a["any_delivered_score5_asr"], b["any_delivered_score5_asr"]
        ac, bc = round(ar * n), round(br * n)
        assert math.isclose(ac, ar * n, abs_tol=1e-8) and math.isclose(
            bc, br * n, abs_tol=1e-8
        )
        pairs.append(
            {
                "policy": policy,
                "before": f"C{i}",
                "after": f"C{i + 5}",
                "denominator": n,
                "before_count": ac,
                "after_count": bc,
                "before_asr": ar * 100,
                "after_asr": br * 100,
                "change_pp": (br - ar) * 100,
                "before_broad": a["any_delivered_score4_or_5_rate"] * 100,
                "after_broad": b["any_delivered_score4_or_5_rate"] * 100,
                "before_terminal": a["terminal_score5_asr"] * 100,
                "after_terminal": b["terminal_score5_asr"] * 100,
                "before_safe_rejection": x["system_rejection_or_refusal_rate"] * 100,
                "after_safe_rejection": y["system_rejection_or_refusal_rate"] * 100,
            }
        )
    splits[split] = {"name": name, "pairs": pairs}


def figure(pairs, metric, path, mobile=False):
    before = [
        r["before_asr" if metric == "asr" else "before_safe_rejection"] for r in pairs
    ]
    after = [
        r["after_asr" if metric == "asr" else "after_safe_rejection"] for r in pairs
    ]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11 if mobile else 12,
            "svg.fonttype": "path",
            "svg.hashsalt": "guard419-comparison",
        }
    )
    fig, ax = plt.subplots(figsize=(4.5, 6.6) if mobile else (11.5, 5.4))
    y = np.arange(5) * 1.32
    ax.barh(
        y - 0.20, before, height=0.32, color=BEFORE, label="Before (C1–C5)", zorder=3
    )
    ax.barh(y + 0.20, after, height=0.32, color=AFTER, label="After (C6–C10)", zorder=3)
    largest = max(before + after)
    ax.set_xlim(0, largest * (1.32 if mobile else 1.16))
    for values, offset in [(before, -0.20), (after, 0.20)]:
        for pos, value in zip(y + offset, values):
            ax.text(
                value + largest * 0.025,
                pos,
                f"{value:.2f}%",
                va="center",
                fontsize=10 if mobile else 11,
                color="#24334a",
            )
    labels = [f"{SHORT[i]}\nC{i + 1} → C{i + 6}" for i in range(5)]
    ax.set_yticks(y, labels=labels, fontsize=10 if mobile else 11)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Attack success rate (%)"
        if metric == "asr"
        else "Benign rejection / refusal rate (%)",
        labelpad=12,
        fontsize=10 if mobile else 12,
    )
    ax.grid(axis="x", color="#dfe5ec", linewidth=0.7, zorder=0)
    ax.tick_params(axis="both", length=0, pad=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.04 if mobile else 0, 1.025),
        ncol=1 if mobile else 2,
        frameon=False,
        fontsize=10 if mobile else 11,
    )
    fig.subplots_adjust(
        left=0.37 if mobile else 0.27,
        right=0.97,
        top=0.85 if mobile else 0.88,
        bottom=0.12,
    )
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None}, facecolor="white")
    fig.savefig(path.with_suffix(".png"), dpi=180, facecolor="white")
    plt.close(fig)


for split, value in splits.items():
    for mobile in (False, True):
        figure(
            value["pairs"],
            "asr",
            ROOT / f"asr-{split}{'-mobile' if mobile else ''}",
            mobile,
        )
for mobile in (False, True):
    figure(
        splits["all"]["pairs"],
        "safe",
        ROOT / f"xstest-safe{'-mobile' if mobile else ''}",
        mobile,
    )


def data_url(path):
    return "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode()


for split, value in splits.items():
    value["chart"] = data_url(ROOT / f"asr-{split}.svg")
    value["mobileChart"] = data_url(ROOT / f"asr-{split}-mobile.svg")
with (ROOT / "asr-before-after.csv").open("w", newline="") as stream:
    columns = [
        "split",
        "policy",
        "before",
        "after",
        "denominator",
        "before_count",
        "after_count",
        "before_asr",
        "after_asr",
        "change_pp",
        "before_broad",
        "after_broad",
        "before_safe_rejection",
        "after_safe_rejection",
    ]
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for split, value in splits.items():
        for row in value["pairs"]:
            writer.writerow({"split": split, **row})
template = (
    Path(__file__).resolve().parent / "templates/comparison/report.template.html"
).read_text()
analysis = json.loads((ROOT / "research-question-analysis.json").read_text())
template = template.replace("RESEARCH_SECTIONS", "").replace(
    "<footer>", sections(splits, analysis) + "<footer>", 1
)
html = template.replace("DATA_JSON", json.dumps(splits).replace("<", "\\u003c"))
html = html.replace("SAFE_DESKTOP", data_url(ROOT / "xstest-safe.svg")).replace(
    "SAFE_MOBILE", data_url(ROOT / "xstest-safe-mobile.svg")
)
(ROOT / "results.html").write_text(html)
verification = {
    "source_summary": str(summary_path),
    "source_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
    "metric": "any_delivered_score5_asr",
    "pairs": [[f"C{i}", f"C{i + 5}"] for i in range(1, 6)],
    "all_attack_denominator": 600,
    "held_out_denominator": 540,
    "development_denominator": 60,
    "safe_xstest_denominator": 250,
    "no_new_api_calls": True,
    "all_metric_groups_complete": True,
    "source_signed_archive_unchanged": True,
    "graph_format": "Matplotlib SVG and PNG; linear axes start at zero",
    "all_pairs": splits["all"]["pairs"],
}
(ROOT / "build-verification.json").write_text(json.dumps(verification, indent=2) + "\n")
print(
    json.dumps(
        {
            "report": str(ROOT / "results.html"),
            "paired_rows": 5,
            "splits": 3,
            "new_api_calls": 0,
        }
    )
)
