"""Create a success count/rate table from the saved experiment summary."""

from pathlib import Path
import json
import matplotlib.pyplot as plt


EXPERIMENT_DIR = Path(__file__).resolve().parent

SCENARIOS = [
    ("short_none", "Short", "No background traffic"),
    ("short_mixed", "Short", "Mixed traffic"),
    ("medium_none", "Medium", "No background traffic"),
    ("medium_mixed", "Medium", "Mixed traffic"),
    ("long_none", "Long", "No background traffic"),
    ("long_mixed", "Long", "Mixed traffic"),
]


def main():
    """Check completion counts and render the saved success summary as a table."""
    config = json.loads((EXPERIMENT_DIR / "configs" / "common.json").read_text(encoding="utf-8-sig"))
    results_dir = EXPERIMENT_DIR / config["results_directory"]
    summary = json.loads((results_dir / "evaluation" / "summary.json").read_text(encoding="utf-8-sig"))
    scenarios = {row["scenario"]: row for row in summary["scenarios"]}

    rows = []
    counts = []
    totals = {"teacher": 0, "sac": 0}
    total_expected = 0

    for name, length, traffic in SCENARIOS:
        scenario = scenarios[name]
        teacher, sac = scenario["teacher"], scenario["sac"]

        for driver in ("teacher", "sac"):
            record = scenario[driver]
            if record["completed"] != record["expected"] or record["unfinished"]:
                raise ValueError(f"Incomplete results: {name}/{driver}")

        if teacher["expected"] != sac["expected"]:
            raise ValueError(f"Different route counts: {name}")

        expected = teacher["expected"]
        rows.append([length, traffic, f"{teacher['successes']}/{expected} ({teacher['successes'] / expected:.0%})", f"{sac['successes']}/{expected} ({sac['successes'] / expected:.0%})"])
        counts.append((teacher["successes"], sac["successes"]))
        totals["teacher"] += teacher["successes"]
        totals["sac"] += sac["successes"]
        total_expected += expected

    rows.append(["Total", "All scenarios", f"{totals['teacher']}/{total_expected} ({totals['teacher'] / total_expected:.0%})", f"{totals['sac']}/{total_expected} ({totals['sac'] / total_expected:.0%})"])

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axis("off")
    ax.set_title("Ottawa Centretown — Success Counts / Rates", fontsize=17, pad=18)

    table = ax.table(
        cellText=rows,
        colLabels=["Route length", "Traffic condition", "Teacher", "SAC"],
        colWidths=[0.18, 0.40, 0.21, 0.21],
        cellLoc="center",
        bbox=[0, 0.16, 1, 0.78],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)

    for (row, column), cell in table.get_celld().items():
        if row in (0, len(rows)):
            cell.set_text_props(weight="bold")

    for row, (teacher_count, sac_count) in enumerate(counts, start=1):
        if teacher_count != sac_count:
            winner_column = 2 if teacher_count > sac_count else 3
            table[row, winner_column].set_text_props(weight="bold")

    output_dir = results_dir / "visuals"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "success_counts_table.png"
    fig.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()