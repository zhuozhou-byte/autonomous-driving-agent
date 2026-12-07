"""Plot test route coverage and characteristics."""

from pathlib import Path
from collections import Counter
import hashlib
import math
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from ottawa_env import ENVIRONMENT_VERSION, dense, plan_saved_route
from route_sampling import read_json, find_endpoint_candidates, route_is_allowed

EXPERIMENT_DIR = Path(__file__).resolve().parent
MAP_REVIEW_DIR = EXPERIMENT_DIR.parent / "map" / "validation"
COLORS = {"short": "#E88C20", "medium": "#2558B5", "long": "#8753AC"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_routes(config, data):
    """Recheck saved routes without sampling new routes or driving vehicles."""
    map_file = (EXPERIMENT_DIR / config["map_file"]).resolve()
    routes_dir = EXPERIMENT_DIR / config["routes_directory"]
    development_file = routes_dir / "initial_test_routes.json"
    development = read_json(development_file)
    sampling = config["route_sampling"]
    groups = sampling["length_groups_m"]
    routes = data["routes"]

    require(file_hash(map_file) == data["map_sha256"], "Map hash mismatch.")
    require(file_hash(development_file) == data["development_routes_sha256"], "Development route content changed.")
    require(data["environment_version"] == ENVIRONMENT_VERSION, "Environment version mismatch.")
    require(data["sampling_settings"] == sampling, "Sampling settings changed.")
    require(data["scenario"] == config["scenario"], "Scenario settings changed.")
    require(data["seed"] == sampling["formal_seed"], "Sampling seed mismatch.")

    validation = read_json(MAP_REVIEW_DIR / "validation_summary.json")
    require(data["map_sha256"] == validation["network_sha256"], "Map validation mismatch.")

    expected_count = sampling["routes_per_group"] * len(groups)
    require(len(routes) == data["route_count"] == expected_count, "Incorrect route count.")

    counts = Counter(item["group"] for item in routes)
    expected_groups = {group: sampling["routes_per_group"] for group in groups}
    require(dict(counts) == expected_groups, "Incorrect group counts.")

    ids = [item["route_id"] for item in routes]
    sequences = [tuple(item["edges"]) for item in routes]
    development_sequences = {tuple(item["edges"]) for item in development["routes"]}
    require(len(set(ids)) == len(ids), "Duplicate route IDs.")
    require(len(set(sequences)) == len(sequences), "Duplicate road sequences.")
    require(not set(sequences).intersection(development_sequences), "A test route matches a development route.")

    record_file = EXPERIMENT_DIR / config["results_directory"] / "test_route_sampling.json"
    record = read_json(record_file)
    require(record["complete"] is True, "Sampling was incomplete.")
    require(record["accepted_count"] == len(routes), "Accepted count mismatch.")
    require(record["accepted_by_group"] == dict(counts), "Sampling group counts mismatch.")
    require(record["attempts"] == record["accepted_count"] + record["rejected_count"], "Attempt counts do not balance.")
    require(sum(record["rejected_by_reason"].values()) == record["rejected_count"], "Rejection counts do not balance.")

    network = ET.parse(map_file).getroot()
    road_edges = [edge for edge in network.findall("edge") if edge.get("function") != "internal"]
    candidates = find_endpoint_candidates(map_file, road_edges, sampling)
    endpoint_lanes = {item["edge_id"]: set(item["lane_ids"]) for item in candidates}

    source_records = read_json(MAP_REVIEW_DIR / "source_paths.json")
    source_lookup = {(row["from_edge"], row["to_edge"]): row for row in source_records}
    restrictions = read_json(MAP_REVIEW_DIR / "route_constraints.json")["forbidden_way_sequences"]
    original_ways = {}

    for edge in road_edges:
        parameters = {item.get("key"): item.get("value") for item in edge.find("lane").findall("param")}
        original_ways[edge.get("id")] = parameters["origId"].split()

    net = dense.route.read_network(map_file)
    plans = {}

    for index, saved in enumerate(routes, 1):
        route_id = saved["route_id"]
        edges = saved["edges"]
        require(bool(edges), f"{route_id}: empty route.")
        require(edges[0] == saved["start_edge"] and edges[-1] == saved["end_edge"], f"{route_id}: endpoint mismatch.")
        require(saved["start_offset_m"] == 5.0, f"{route_id}: unexpected start offset.")
        require(route_is_allowed(edges, original_ways, source_lookup, restrictions), f"{route_id}: source restriction check failed.")

        plan = plan_saved_route(net, edges, start_offset=saved["start_offset_m"])
        require(list(plan.lane_ids) == saved["lane_ids"], f"{route_id}: lane sequence changed.")
        require(math.isclose(plan.length_m, saved["length_m"], rel_tol=0, abs_tol=1e-6), f"{route_id}: length changed.")
        require(plan.lane_ids[0] in endpoint_lanes.get(edges[0], set()), f"{route_id}: invalid start lane.")
        require(plan.lane_ids[-1] in endpoint_lanes.get(edges[-1], set()), f"{route_id}: invalid end lane.")
        require(len(plan.signals) == saved["signal_links"], f"{route_id}: signal count changed.")
        require(len(plan.lane_changes) == saved["lane_changes"], f"{route_id}: lane-change count changed.")

        lower, upper = groups[saved["group"]]
        require(lower <= plan.length_m < upper, f"{route_id}: incorrect length group.")
        plans[route_id] = plan

        if index % 25 == 0 or index == len(routes):
            print(f"Checked routes: {index}/{len(routes)}", flush=True)

    for group in groups:
        items = [item for item in routes if item["group"] == group]
        lengths = [item["length_m"] for item in items]
        with_signals = sum(item["signal_links"] > 0 for item in items)
        with_changes = sum(item["lane_changes"] > 0 for item in items)
        print(f"{group}: {len(items)} routes | {min(lengths):.2f}-{max(lengths):.2f} m")
        print(f"  With signal links: {with_signals} | With lane changes: {with_changes}")

    background = []
    for edge in road_edges:
        shape = edge.find("lane").get("shape")
        background.append([tuple(map(float, point.split(","))) for point in shape.split()])

    return plans, background


def plot_coverage(routes, plans, background, output_dir, length_groups):
    """Plot all routes in each group using the checked lane paths."""
    groups = tuple(COLORS)
    points = [point for shape in background for point in shape]
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

    for ax, group in zip(axes, groups):
        items = [item for item in routes if item["group"] == group]
        ax.add_collection(LineCollection(background, colors="#D5D9DE", linewidths=0.45))

        for item in items:
            path = plans[item["route_id"]].points
            ax.plot(path[:, 0], path[:, 1], color=COLORS[group], linewidth=1.0, alpha=0.3)
            ax.scatter(*path[0], color="#15803D", s=9, zorder=4)
            ax.scatter(*path[-1], color="#DC2626", marker="s", s=9, zorder=4)

        lower, upper = length_groups[group]
        ax.set_title(f"{group.capitalize()} ({lower}–{upper} m)\n{len(items)} routes")
        ax.set_xlim(xmin - 50, xmax + 50)
        ax.set_ylim(ymin - 50, ymax + 50)
        ax.set_aspect("equal")
        ax.set_axis_off()

    fig.suptitle("Ottawa Centretown — Test Route Coverage")
    fig.text(0.5, 0.035, "Green circles: starts | Red squares: ends | Darker lines indicate overlapping routes.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    output_file = output_dir / "test_route_coverage.png"
    fig.savefig(output_file, dpi=180)
    plt.close(fig)
    print(f"Saved: {output_file}")


def plot_characteristics(routes, output_dir):
    """Compare route lengths, signal links and lane-change counts by group."""
    groups = tuple(COLORS)
    metrics = [
        ("length_m", "Driving path length (m)"),
        ("signal_links", "Signal links on path"),
        ("lane_changes", "Planned lane changes")
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    for ax, (key, title) in zip(axes, metrics):
        values = [[item[key] for item in routes if item["group"] == group] for group in groups]
        boxes = ax.boxplot(values, positions=[1, 2, 3], widths=0.5, patch_artist=True, showfliers=False)

        for index, (group, group_values, box) in enumerate(zip(groups, values, boxes["boxes"]), 1):
            box.set_facecolor(COLORS[group])
            box.set_alpha(0.25)
            offsets = [(i - (len(group_values) - 1) / 2) * 0.004 for i in range(len(group_values))]
            ax.scatter([index + offset for offset in offsets], group_values, s=12, color=COLORS[group], alpha=0.65)

        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([group.capitalize() for group in groups])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Test Route Characteristics — Each Point Represents One Route")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    output_file = output_dir / "test_route_characteristics.png"
    fig.savefig(output_file, dpi=180)
    plt.close(fig)
    print(f"Saved: {output_file}")


def main():
    """Check the fixed routes and plot their coverage and characteristics."""
    config = read_json(EXPERIMENT_DIR / "configs" / "common.json")
    routes_file = EXPERIMENT_DIR / config["routes_directory"] / "test_routes.json"
    output_dir = EXPERIMENT_DIR / config["results_directory"] / "test_route_check"
    data = read_json(routes_file)

    plans, background = check_routes(config, data)
    print("\nStatic checks passed. No routes changed.")

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_coverage(data["routes"], plans, background, output_dir, config["route_sampling"]["length_groups_m"])
    plot_characteristics(data["routes"], output_dir)
    print("No vehicles driven. No driving models loaded.")


if __name__ == "__main__":
    main()