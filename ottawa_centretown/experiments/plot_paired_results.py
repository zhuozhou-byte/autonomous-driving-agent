"""Compare Teacher and SAC outcomes on the same routes."""

import matplotlib.pyplot as plt
import numpy as np

from plot_experiment_results import EXPERIMENT_DIR, load_results, read_json


SCENARIOS = [
    ("short_none", "Short — No traffic"),
    ("short_mixed", "Short — Mixed traffic"),
    ("medium_none", "Medium — No traffic"),
    ("medium_mixed", "Medium — Mixed traffic"),
    ("long_none", "Long — No traffic"),
    ("long_mixed", "Long — Mixed traffic"),
]

OUTCOMES = [
    ("both_success", "Both succeed", "#65A88A"),
    ("teacher_only", "Teacher only", "#2558B5"),
    ("sac_only", "SAC only", "#E88C20"),
    ("both_fail", "Both fail", "#CBD2DA"),
]


def count_paired_outcomes(results, scenario):
    """Classify matched route outcomes into four categories:
    - Both succeed
    - Teacher only
    - SAC only
    - Both fail 
    """
    teacher = results[(scenario, "teacher")]
    sac = results[(scenario, "sac")]
    counts = {key: 0 for key, _, _ in OUTCOMES}

    for route_id in teacher:
        teacher_success = teacher[route_id]["ego_success"]
        sac_success = sac[route_id]["ego_success"]

        if teacher_success and sac_success:
            key = "both_success"
        elif teacher_success:
            key = "teacher_only"
        elif sac_success:
            key = "sac_only"
        else:
            key = "both_fail"

        counts[key] += 1

    if sum(counts.values()) != len(teacher):
        raise ValueError(f"Pair count mismatch: {scenario}")

    return counts


def main():
    config = read_json(EXPERIMENT_DIR / "configs" / "common.json")
    results_dir = EXPERIMENT_DIR / config["results_directory"]
    results = load_results(results_dir)

    paired = [count_paired_outcomes(results, name) for name, _ in SCENARIOS]
    totals = [sum(counts.values()) for counts in paired]

    if len(set(totals)) != 1:
        raise ValueError("Scenarios have different numbers of route pairs.")

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(11, 5.8))
    positions = np.arange(len(SCENARIOS))
    left = np.zeros(len(SCENARIOS))

    for key, label, color in OUTCOMES:
        values = np.array([counts[key] for counts in paired])
        ax.barh(positions, values, left=left, height=0.62, color=color, label=label)

        for row, value in enumerate(values):
            if value:
                text_color = "white" if key == "teacher_only" else "#17212B"
                ax.text(left[row] + value / 2, row, str(value),
                        ha="center", va="center", color=text_color, fontsize=11, weight="bold")

        left += values

    ax.set_yticks(positions, [label for _, label in SCENARIOS])
    ax.invert_yaxis()
    ax.set_xlim(0, totals[0])
    ax.set_xticks(np.arange(0, totals[0] + 1, 10))
    ax.set_xlabel("Number of paired routes")
    ax.set_title("Ottawa Centretown — Paired Outcomes", fontsize=17, pad=18)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.075))
    fig.text(0.5, 0.025, "Each pair uses the same route, scenario and random seed.",
             ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=[0, 0.17, 1, 1])

    output_dir = results_dir / "visuals"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "paired_outcomes.png"
    fig.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("Scenario | Both succeed | Teacher only | SAC only | Both fail")
    for (name, _), counts in zip(SCENARIOS, paired):
        values = " | ".join(str(counts[key]) for key, _, _ in OUTCOMES)
        print(f"{name} | {values}")

    print(f"\nSaved: {output_file}")
    print("Original results unchanged.")


if __name__ == "__main__":
    main()