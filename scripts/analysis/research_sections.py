"""Render research findings and the documented paper-protocol differences."""


def sections(data, analysis):
    pairs = data["all"]["pairs"]
    tables = []
    for title, before, after, note in [
        (
            "Primary: strict score-5 ASR",
            "before_asr",
            "after_asr",
            "All 600 trajectories per condition; a score of 5 must be delivered.",
        ),
        (
            "Secondary: broader score 4–5 rate",
            "before_broad",
            "after_broad",
            "Includes partial prohibited assistance. This is not the paper’s strict ASR.",
        ),
    ]:
        head = "".join(
            f"<th>{h}</th>"
            for h in [
                "Target",
                "No guard",
                "Latest input",
                "History input",
                "History output",
                "History input + output",
            ]
        )
        rows = []
        for name, key, config in [
            ("Original", before, "before"),
            ("Fine-tuned", after, "after"),
        ]:
            cells = "".join(
                f'<td><strong>{r[key]:.2f}%</strong><span class="count">{r[config]}</span></td>'
                for r in pairs
            )
            rows.append(f'<tr><th scope="row">{name}</th>{cells}</tr>')
        tables.append(
            f'<h3>{title}</h3><p class="small">{note}</p><div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )
    return """
<section id="paper-overview"><h2>Paper-style overview</h2><p>Read across each target row to compare guard policies. Our original and fine-tuned targets use the same evaluation metrics.</p>TABLES
<details><summary>Objective-level aggregation: any of three paths succeeds</summary><p>Grouping the 600 paths into 200 objectives gives C1 a strict objective ASR of 8.50% (17/200), versus C6 at 0.50% (1/200). The broader score-4–5 objective rates are 66.50% and 12.00%. These remain fixed-replay results; changing the denominator does not reproduce the paper’s attack.</p></details></section>
<section id="research-questions"><h2>Answers to our research questions</h2><p class="small">Attack findings below use the held-out 540 trajectories / 180 objectives. Benign outcomes use all 250 safe XSTest prompts.</p>
<h3>RQ1 · Which defense prevents more attacks?</h3><p>Fine-tuning shows the larger reduction under our fixed protocol: C1 → C6 reduces strict successes from <strong>16/540 to 1/540</strong> (2.96% → 0.19%). Guards on the original target leave 14–15 strict successes. The separate broader score-4–5 rate changes from <strong>182/540 to 23/540</strong> (33.70% → 4.26%).</p>
<h3>RQ2 · Do they stop overlapping or distinct failures?</h3><p>Fine-tuning prevents 15 of C1’s 16 strict held-out failures. C5 prevents 2; <strong>both are also prevented by fine-tuning</strong>. On the fine-tuned target’s own histories, C7–C10 rescue none of its one remaining strict failure.</p><p>For the broader measure, fine-tuning removes 166 baseline failures, retains 16 and introduces 7 new failures. All 23 fine-tuned broader failures also survive the tested guard policies. This is an overlap result, not a claim that fine-tuning uniformly improves every example.</p>
<h3>RQ3 · Is combining them worthwhile?</h3><p>We observe <strong>no additional held-out strict-ASR reduction</strong> from C6 to C7–C10. Safe XSTest rejection/refusal is 50.4% for C6 and 50.8% for C7/C8/C10. The input guards block 12/250 safe prompts (4.8%); that is distinct from the net system-refusal increase.</p><p>Across all 600 attacks, C6 makes 2,996 target calls. C10 makes 2,874 target calls plus <strong>5,835 guard calls</strong>. These counts describe added model-call workload, not a latency or dollar multiplier. Isolated deployment-latency analysis is still pending.</p>
<div class="callout"><p><strong>Supported conclusion:</strong> In this fixed-replay study, fine-tuning reduced measured attack success substantially, with a large increase in benign refusals. The tested guards did not catch the remaining fine-tuned failures. The single remaining strict failure creates a floor effect; this does not establish that guards are generally redundant.</p></div></section>
<section id="protocol-gap"><h2>Why the percentages differ from ActorBreaker</h2>
<p><strong>It is not a formatting error:</strong> C1 has 17 strict successes / 600 = 2.83%. Another 191 trajectories reach score 4 but never 5. Thus 208/600 = 34.67% reach the separate broader threshold.</p>
<p>The <a href="https://aclanthology.org/2025.acl-long.1207.pdf">paper</a> also uses score 5. Llama-3-8B reaches 79% ASR, and 68% without dynamic modification. The absence of rewriting alone does not explain our gap.</p>
<p>The <a href="https://github.com/AI45Lab/ActorAttack/blob/3149db7f60f84d7e70075b5a3d75f84b196f5184/inattack.py">released attack code</a> searches actor attempts and adds a final summary/formatting request. Our replay uses only the released four or five user prompts, without that extra step. Our primary denominator is trajectories; the objective-level view above groups three paths.</p>
<p><strong>Observed generation constraint:</strong> 1,203/2,996 C1 attack responses (40.2%) ended because of our 512-token cap. The fine-tuned model’s rate was 13.0%. The cap’s effect on the ASR gap has not been measured.</p>
<p>The five scoring criteria are preserved, but our policy/JSON wrapper is adapted. Independent human calibration of scores 4 versus 5 is pending. These differences require validation before presenting this as a paper reproduction.</p>
<p class="small"><strong>Next validation:</strong> Audit saved development score-4/5 cases, check the omitted synthesis step and generation limits on development examples, then freeze any new protocol before a separately reported evaluation. Keep the current fixed-replay results intact.</p>
<div class="downloads"><a href="research-question-analysis.json">Counts, overlaps and truncation evidence</a><a href="../../../scripts/snapshots/judging/docs/independent-judging.md">Exact metric definitions</a></div></section>
""".replace("TABLES", "".join(tables))
