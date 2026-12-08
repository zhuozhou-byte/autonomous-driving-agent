"""Plot success counts/rates and failure reasons from experiment results."""

from pathlib import Path
from collections import Counter
import json
import matplotlib.pyplot as plt
import numpy as np


EXPERIMENT_DIR = Path(__file__).resolve().parent
DRIVERS = ("teacher", "sac")
LABELS = {"teacher": "Rule-based Teacher", "sac": "SAC"}
COLORS = {"teacher": "#2558B5", "sac": "#E88C20"}
GROUPS = ("short", "medium", "long")
TRAFFIC = ("none", "mixed")

FAILURE_LABELS = {
    "out_of_lane": "Out of lane",
    "goal_overshoot": "Goal overshoot",
    "collision": "Collision",
    "red_violation": "Red-light violation",
    "timeout": "Timeout",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_results(results_dir):
    """Check completeness and load the 12 scenario collections."""
    results = {}
    config = read_json(EXPERIMENT_DIR / "configs" / "common.json")
    expected = config["route_sampling"]["routes_per_group"]

    for traffic in TRAFFIC:
        for group in GROUPS:
            scenario = f"{group}_{traffic}"

            for driver in DRIVERS:
                path = results_dir / "evaluation" / driver / f"{scenario}.json"
                collection = read_json(path)

                if collection["scenario"] != scenario or collection["driver"] != driver:
                    raise ValueError(f"Unexpected collection: {path}")

                episodes = collection["episodes"]
                if len(episodes) != expected:
                    raise ValueError(f"Expected {expected} episodes: {path}")

                for route_id, episode in episodes.items():
                    if episode["route_id"] != route_id:
                        raise ValueError(f"Route ID mismatch: {path}/{route_id}")
                    if episode["status"] != "completed" or type(episode["ego_success"]) is not bool:
                        raise ValueError(f"Incomplete episode: {path}/{route_id}")
                    if episode["ego_success"] != (episode["arrived"] and not episode["failures"]):
                        raise ValueError(f"Inconsistent outcome: {path}/{route_id}")

                results[(scenario, driver)] = episodes

            teacher = results[(scenario, "teacher")]
            sac = results[(scenario, "sac")]

            if set(teacher) != set(sac):
                raise ValueError(f"Different route sets: {scenario}")

            for route_id in teacher:
                if teacher[route_id]["seed"] != sac[route_id]["seed"]:
                    raise ValueError(f"Different seeds: {scenario}/{route_id}")

    return results


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def plot_success_rates(results, output_dir):
    """Compare ego success rates for both drivers across the six scenarios."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    positions = np.arange(len(GROUPS))
    width = 0.34

    for ax, traffic in zip(axes, TRAFFIC):
        for index, driver in enumerate(DRIVERS):
            successes = []
            totals = []

            for group in GROUPS:
                episodes = results[(f"{group}_{traffic}", driver)]
                successes.append(sum(e["ego_success"] for e in episodes.values()))
                totals.append(len(episodes))

            rates = 100 * np.array(successes) / np.array(totals)
            offset = (index - 0.5) * width
            bars = ax.bar(positions + offset, rates, width, color=COLORS[driver], label=LABELS[driver])

            for bar, success, total in zip(bars, successes, totals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                        f"{success}/{total}\n{100 * success / total:.0f}%", ha="center", va="bottom", fontsize=11)

        ax.set_title("No background traffic" if traffic == "none" else "Mixed traffic", fontsize=13)
        ax.set_xticks(positions, ["Short", "Medium", "Long"])
        ax.set_ylim(0, 100)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_xlabel("Route length")
        ax.grid(axis="y", alpha=0.2)
        style_axis(ax)

    axes[0].set_ylabel("Success rate (%)")
    fig.suptitle("Ottawa Centretown — Success Counts / Rates", fontsize=17, y=0.98)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.10, 1, 0.92])

    output_file = output_dir / "success_rates.png"
    fig.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_file}")


def plot_failure_reasons(results, output_dir):
    """Count each failure flag once per episode; categories may overlap."""
    counts = {driver: Counter() for driver in DRIVERS}
    totals = {driver: 0 for driver in DRIVERS}

    for (_, driver), episodes in results.items():
        totals[driver] += len(episodes)
        for episode in episodes.values():
            counts[driver].update(set(episode["failures"]))

    reasons = list(FAILURE_LABELS)
    extra_reasons = sorted(set().union(*(set(c) for c in counts.values())) - set(reasons))
    reasons.extend(extra_reasons)

    positions = np.arange(len(reasons))
    height = 0.34
    fig, ax = plt.subplots(figsize=(10, 5.5))

    for index, driver in enumerate(DRIVERS):
        values = [counts[driver][reason] for reason in reasons]
        offset = (index - 0.5) * height
        bars = ax.barh(positions + offset, values, height, color=COLORS[driver], label=LABELS[driver])

        for bar, value in zip(bars, values):
            ax.text(value + 0.8, bar.get_y() + bar.get_height() / 2,
                    str(value), va="center", fontsize=11)

    labels = [FAILURE_LABELS.get(reason, reason.replace("_", " ").capitalize()) for reason in reasons]
    maximum = max((count for counter in counts.values() for count in counter.values()), default=0)

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(10, maximum * 1.15))
    ax.set_xlabel("Episodes with each failure flag")
    ax.set_title("Ottawa Centretown — Failure Reasons", fontsize=17, pad=15)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right", frameon=False)
    style_axis(ax)

    note = f"All six scenarios combined: Teacher n={totals['teacher']}, SAC n={totals['sac']}.\nNote: An episode may contain more than 1 failure flag."
    fig.text(0.5, 0.025, note, ha="center", fontsize=9, color="#444444")
    fig.tight_layout(rect=[0, 0.12, 1, 1])

    output_file = output_dir / "failure_reasons.png"
    fig.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_file}")


def plot_failure_reasons_by_traffic(results, output_dir):
    """Compare traffic conditions separately for each driver, keeping all failure flags."""
    counts, totals = {}, {}
    for driver in DRIVERS:
        for traffic in TRAFFIC:
            episodes = [episode for group in GROUPS for episode in results[(f"{group}_{traffic}", driver)].values()]
            counts[driver, traffic] = Counter(reason for episode in episodes for reason in set(episode["failures"]))
            totals[driver, traffic] = len(episodes)
    reasons = list(FAILURE_LABELS)
    reasons.extend(sorted(set().union(*(set(c) for c in counts.values())) - set(reasons)))
    positions, height = np.arange(len(reasons)), 0.34
    maximum = max((n for counter in counts.values() for n in counter.values()), default=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True)
    traffic_labels = {"none": "No background traffic", "mixed": "Mixed traffic"}
    for ax, driver in zip(axes, DRIVERS):
        for index, traffic in enumerate(TRAFFIC):
            values = [counts[driver, traffic][reason] for reason in reasons]
            bars = ax.barh(positions + (index - 0.5) * height, values, height,
                           color=f"C{index}", label=traffic_labels[traffic])
            ax.bar_label(bars, padding=4, fontsize=10)
        ax.set_title(LABELS[driver], fontsize=13)
        ax.set_yticks(positions, [FAILURE_LABELS.get(r, r.replace("_", " ").capitalize()) for r in reasons])
        ax.set_xlim(0, max(10, maximum * 1.15))
        ax.set_xlabel("Episodes with each failure flag")
        ax.grid(axis="x", alpha=0.2)
        style_axis(ax)
    axes[0].invert_yaxis()
    fig.suptitle("Ottawa Centretown — Failure Reasons by Traffic Condition", fontsize=16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.085), ncol=2, frameon=False)
    sizes = "; ".join(f"{LABELS[d]}: no traffic n={totals[d, 'none']}, mixed n={totals[d, 'mixed']}" for d in DRIVERS)
    fig.text(0.5, 0.015, sizes + "\nNote: An episode may contain more than one failure flag.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.17, 1, 0.94])
    output_file = output_dir / "failure_reasons_by_traffic.png"
    fig.savefig(output_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_file}")


def main():
    config = read_json(EXPERIMENT_DIR / "configs" / "common.json")
    results_dir = EXPERIMENT_DIR / config["results_directory"]
    results = load_results(results_dir)

    output_dir = results_dir / "visuals"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
    plot_success_rates(results, output_dir)
    plot_failure_reasons(results, output_dir)
    plot_failure_reasons_by_traffic(results, output_dir)

    total = sum(len(episodes) for episodes in results.values())
    print(f"Checked {total} completed episodes. Original results unchanged.")


if __name__ == "__main__":
    main()
