"""Score saved predictions and render an auditable results appendix."""

import random
from math import nan

from feedback import extract_answer

CONDITIONS = {
    "draft": "Base draft",
    "generic_review": "Generic review",
    "checker_only": "Checker feedback",
    "round1": "Round 1 adapter",
    "round2_random": "Random continuation",
    "round2_targeted": "Targeted round 2",
}


def score(rows):
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Predictions must contain unique question IDs.")
    expected = [extract_answer(row["reference"]) for row in rows]
    if None in expected:
        raise ValueError("A reference answer could not be parsed.")
    conditions = rows[0]["outputs"]
    flags, malformed = {}, {}
    for name in conditions:
        answers = [extract_answer(row["outputs"][name]) for row in rows]
        flags[name] = [actual == gold for actual, gold in zip(answers, expected, strict=True)]
        malformed[name] = answers.count(None)
    return flags, malformed


def summarize(baseline, flags, malformed):
    scenarios = list(zip(baseline, flags, strict=True))
    initial_correct = sum(baseline)
    return {
        "total": len(flags), "correct": sum(flags), "malformed": malformed,
        "repaired": sum(not before and after for before, after in scenarios),
        "regressed": sum(before and not after for before, after in scenarios),
        "initial_correct": initial_correct,
        "initial_wrong": len(flags) - initial_correct,
    }


def paired_interval(candidate, control, draws=5000):
    differences = [a - b for a, b in zip(candidate, control, strict=True)]
    rng = random.Random(42)
    n = len(differences)
    samples = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(draws))
    return sum(differences) / n, samples[int(0.025 * draws)], samples[int(0.975 * draws) - 1]


def rate(count, total):
    return f"{count / total:.1%} ({count}/{total})" if total else "N/A (0 eligible)"


def render_chart(root, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [(name, row) for name, row in metrics.items() if name != "draft"]
    positions = list(range(len(rows)))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.barh([i - .18 for i in positions],
            [100 * row["repaired"] / row["initial_wrong"] if row["initial_wrong"]
             else nan for _, row in rows], height=.34, label="Repair rate", color="#197A73")
    ax.barh([i + .18 for i in positions],
            [100 * row["regressed"] / row["initial_correct"] if row["initial_correct"]
             else nan for _, row in rows], height=.34, label="Regression rate", color="#B24A34")
    ax.set_yticks(positions, [CONDITIONS[name] for name, _ in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Percent within the initially wrong or correct group")
    ax.legend(loc="lower right")
    fig.savefig(root / "revisions.png", dpi=160)
    plt.close(fig)


def build_report(root):
    from experiment import read_json, save_json

    manifest = read_json(root / "manifest.json")
    rows = read_json(root / "test_predictions.json")
    if len(rows) != 300 or any(set(row["outputs"]) != set(CONDITIONS) for row in rows):
        raise ValueError("Report requires all six conditions on the 300 held-out questions.")
    flags, malformed = score(rows)
    metrics = {name: summarize(flags["draft"], flags[name], malformed[name]) for name in CONDITIONS}
    comparisons = [
        ("round1", "checker_only"),
        ("round2_targeted", "round2_random"),
    ]
    intervals = {f"{a}_vs_{b}": paired_interval(flags[a], flags[b]) for a, b in comparisons}
    save_json(root / "metrics.json", {"conditions": metrics, "paired_intervals": intervals})

    lines = [
        "# Held-out benchmark results", "",
        f"Model revision: `{manifest['model_revision']}`  ",
        f"Dataset revision: `{manifest['dataset_revision']}`  ",
        f"GPU: {manifest['gpu']}  ",
        f"Training sequence limit: {manifest['seq_length']} tokens", "",
        "| Condition | Exact accuracy | Repairs | Regressions | Malformed answers |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in metrics.items():
        repairs = rate(row['repaired'], row['initial_wrong']) if name != "draft" else "—"
        regressions = rate(row['regressed'], row['initial_correct']) if name != "draft" else "—"
        lines.append(f"| {CONDITIONS[name]} | {rate(row['correct'], row['total'])} | "
                     f"{repairs} | {regressions} | {row['malformed']} |")
    lines.extend(["", "![Repair and regression rates](revisions.png)", "", "## Paired differences", ""])
    for a, b in comparisons:
        delta, low, high = intervals[f"{a}_vs_{b}"]
        lines.append(f"- {CONDITIONS[a]} versus {CONDITIONS[b]}: "
                     f"{delta * 100:+.1f} percentage points "
                     f"(95% paired bootstrap interval {low * 100:+.1f} to {high * 100:+.1f}).")
    lines.extend(["", "## Training resource use", "",
                  "| Run | Examples | Time (s) | Peak allocated (MiB) | Peak reserved (MiB) |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name in ("smoke", "round1", "round2_random", "round2_targeted"):
        path = root / "adapters" / name / "run.json"
        if path.exists():
            run = read_json(path)
            lines.append(f"| {name} | {run['examples']} | {run['seconds']:.1f} | "
                         f"{run['peak_allocated_mib']:.1f} | {run['peak_reserved_mib']:.1f} |")
    counts_path = root / "training" / "eligible_counts.json"
    if counts_path.exists():
        counts = read_json(counts_path)
        lines.extend(["", f"The sequence limit excluded {1024 - counts['initial']} of 1,024 "
                      f"initial-pool rows and {512 - counts['fresh']} of 512 fresh-pool rows."])
    lines.extend(["", "## Example revisions", ""])
    final = flags["round2_targeted"]
    for title, before, after in [("Successful repair", False, True),
                                 ("Correct answer preserved", True, True),
                                 ("Failed revision", False, False)]:
        index = next((i for i, pair in enumerate(zip(flags["draft"], final))
                      if pair == (before, after)), None)
        lines.extend([f"### {title}", ""])
        if index is None:
            lines.extend(["No matching case occurred on this split.", ""])
            continue
        item = rows[index]
        lines.extend([f"Question ID: `{item['id']}`", "", item["question"], ""])
        for label, value in [
            ("Original draft", item["outputs"]["draft"]), ("Checker feedback", item["feedback"]),
            ("Targeted revision", item["outputs"]["round2_targeted"]),
            ("Reference answer", str(extract_answer(item["reference"]))),
        ]:
            lines.extend([f"**{label}**", "", *(f"> {line}" for line in value.splitlines()), ""])
        if after:
            interpretation = ("The revision repaired the original numeric error." if not before
                              else "The revision retained the correct numeric answer.")
        else:
            interpretation = ("The revision still gave a wrong numeric answer."
                              if extract_answer(item["outputs"]["round2_targeted"]) is not None
                              else "The revision omitted a parseable final answer.")
        lines.extend([interpretation, ""])
    render_chart(root, metrics)
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report written to {root / 'RESULTS.md'}.")
