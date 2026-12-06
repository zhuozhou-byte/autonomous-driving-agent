"""Sample test routes with source restrictions and lane-path feasibility checks."""

from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET
import math
import libsumo as sim
import random
from collections import Counter
from ottawa_env import ENVIRONMENT_VERSION, dense, plan_saved_route


EXPERIMENT_DIR = Path(__file__).resolve().parent
CONFIG_FILE = EXPERIMENT_DIR / "configs" / "common.json"
MAP_REVIEW_DIR = (EXPERIMENT_DIR.parent / "map" / "validation")

def read_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)

def allows_passenger(lane):
    """Check whether a lane permits passenger cars."""
    allowed = lane.get("allow")
    forbidden = set(lane.get("disallow", "").split())
    if forbidden.intersection({"passenger", "all"}):
        return False
    return allowed is None or bool(set(allowed.split()).intersection({"passenger", "all"}))


def find_endpoint_candidates(map_file, road_edges, sampling):
    """Filter endpoint lanes by access, length, connectivity and boundary margin."""
    source = read_json(EXPERIMENT_DIR.parent / "map" / "source.json")
    bounds = {key: float(value) for key, value in source["bounds"].items()}

    connectivity = read_json(MAP_REVIEW_DIR / "connectivity.json")
    main_component = set(connectivity["endpoint_component_edges"])

    # Convert the boundary margin from metres to approximate latitude/longitude offsets.
    margin = sampling["boundary_margin_m"]
    middle_latitude = (bounds["minlat"] + bounds["maxlat"]) / 2
    latitude_margin = margin / 111320
    longitude_margin = margin / (111320 * math.cos(math.radians(middle_latitude)))

    west = bounds["minlon"] + longitude_margin
    east = bounds["maxlon"] - longitude_margin
    south = bounds["minlat"] + latitude_margin
    north = bounds["maxlat"] - latitude_margin

    candidates = []
    sim.start(["sumo", "-n", str(map_file), "--no-step-log", "true", "--duration-log.disable", "true"])

    try:
        for edge in road_edges:
            edge_id = edge.get("id")

            if sampling["require_main_connected_component"] and edge_id not in main_component:
                continue

            eligible_lanes = []

            for lane in edge.findall("lane"):
                if not allows_passenger(lane):
                    continue

                if float(lane.get("length")) < sampling["minimum_endpoint_edge_length_m"]:
                    continue

                points = [tuple(map(float, point.split(","))) for point in lane.get("shape").split()]
                coordinates = [sim.simulation.convertGeo(x, y) for x, y in points]

                if not coordinates or not all(west < lon < east and south < lat < north for lon, lat in coordinates):
                    continue

                eligible_lanes.append(lane.get("id"))

            if eligible_lanes:
                candidates.append({"edge_id": edge_id, "lane_ids": eligible_lanes})

    finally:
        sim.close()

    return sorted(candidates, key=lambda item: item["edge_id"])

def route_is_allowed(route, original_ways, source_lookup, restrictions):
    """Check that all turns are verified and no forbidden road sequence is used."""
    sequence = []

    for index, edge_id in enumerate(route):
        sequence.extend(original_ways[edge_id])

        if index + 1 < len(route):
            movement = source_lookup.get((edge_id, route[index + 1]))

            if movement is None or movement["status"] != "verified_source_path":
                return False

            sequence.extend(segment[1] for segment in movement["source_path"])

    compact = [way for index, way in enumerate(sequence) if index == 0 or way != sequence[index - 1]]

    for restriction in restrictions:
        forbidden = restriction["ways"]

        for index in range(len(compact) - len(forbidden) + 1):
            if compact[index:index + len(forbidden)] == forbidden:
                return False

    return True


def sample_test_routes(map_file, road_edges, candidates, sampling, restrictions, development_routes):
    source_records = read_json(MAP_REVIEW_DIR / "source_paths.json")
    source_lookup = {(row["from_edge"], row["to_edge"]): row for row in source_records}
    original_ways = {}

    for edge in road_edges:
        parameters = {item.get("key"): item.get("value") for item in edge.find("lane").findall("param")}
        if not parameters.get("origId"):
            raise RuntimeError(f"Missing original OSM way IDs: {edge.get('id')}")
        original_ways[edge.get("id")] = parameters["origId"].split()

    required = ("enforce_source_restrictions", "exclude_development_routes", "require_feasible_lane_path")
    if not all(sampling.get(key) is True for key in required):
        raise ValueError("Source, development-route and lane-path checks must be enabled.")
    if sampling.get("length_basis") != "driving_path":
        raise ValueError("length_basis must be driving_path.")
    if sampling["allow_duplicate_routes"]:
        raise ValueError("Duplicate test routes must remain disabled.")

    net = dense.route.read_network(map_file)
    pool = sorted(item["edge_id"] for item in candidates)
    endpoint_lanes = {item["edge_id"]: set(item["lane_ids"]) for item in candidates}
    development_sequences = {tuple(item["edges"]) for item in development_routes}
    rng = random.Random(sampling["formal_seed"])
    groups = sampling["length_groups_m"]
    target = sampling["routes_per_group"]
    maximum_attempts = sampling["maximum_attempts"]

    if len(pool) < 2 or target < 1 or maximum_attempts < 1:
        raise ValueError("Invalid candidate pool, route count or attempt limit.")

    counts = {group: 0 for group in groups}
    selected = []
    used_routes = set()
    rejected = Counter()
    examples = {}

    def reject(reason, start, end, detail=""):
        rejected[reason] += 1
        examples.setdefault(reason, [])
        if len(examples[reason]) < 3:
            examples[reason].append({"start_edge": start, "end_edge": end, "detail": detail})

    sim.start(["sumo", "-n", str(map_file), "--no-step-log", "true", "--duration-log.disable", "true"])

    try:
        for attempt in range(1, maximum_attempts + 1):
            start_edge, end_edge = rng.sample(pool, 2)
            route = sim.simulation.findRoute(start_edge, end_edge, vType="DEFAULT_VEHTYPE", routingMode=0)
            edges = tuple(route.edges)

            if not edges:
                reject("no_route", start_edge, end_edge)
                continue
            if edges in development_sequences:
                reject("development_route", start_edge, end_edge)
                continue
            if edges in used_routes:
                reject("duplicate_route", start_edge, end_edge)
                continue
            if not route_is_allowed(edges, original_ways, source_lookup, restrictions):
                reject("source_restriction_or_unverified_movement", start_edge, end_edge)
                continue

            try:
                plan = plan_saved_route(net, edges, start_offset=5.0)
            except ValueError as error:
                reject("lane_path_or_geometry", start_edge, end_edge, str(error))
                continue

            # The actual selected endpoint lanes must satisfy the endpoint filters.
            if plan.lane_ids[0] not in endpoint_lanes[start_edge] or plan.lane_ids[-1] not in endpoint_lanes[end_edge]:
                reject("ineligible_endpoint_lane", start_edge, end_edge)
                continue

            length = float(plan.length_m)
            group = next((name for name, (lower, upper) in groups.items() if lower <= length < upper), None)

            if group is None:
                reject("outside_length_groups", start_edge, end_edge)
                continue
            if counts[group] >= target:
                reject("group_already_full", start_edge, end_edge, group)
                continue

            counts[group] += 1
            used_routes.add(edges)
            selected.append({
                "route_id": f"test_{group}_{counts[group]:02d}",
                "group": group,
                "start_edge": start_edge,
                "end_edge": end_edge,
                "edges": list(edges),
                "lane_ids": list(plan.lane_ids),
                "start_offset_m": 5.0,
                "length_m": length,
                "sumo_length_m": float(route.length),
                "lane_changes": len(plan.lane_changes),
                "signal_links": len(plan.signals)
            })

            if all(count == target for count in counts.values()):
                break
    finally:
        sim.close()

    selected.sort(key=lambda item: (list(groups).index(item["group"]), item["route_id"]))
    report = {
        "complete": all(count == target for count in counts.values()),
        "attempts": attempt,
        "accepted_count": len(selected),
        "accepted_by_group": counts,
        "rejected_count": sum(rejected.values()),
        "rejected_by_reason": dict(sorted(rejected.items())),
        "rejection_examples": examples
    }
    return selected, report

def main():
    """Validate inputs and save a new route set without overwriting existing outputs."""
    config = read_json(CONFIG_FILE)

    map_file = (EXPERIMENT_DIR / config["map_file"]).resolve()
    routes_dir = (EXPERIMENT_DIR / config["routes_directory"]).resolve()
    results_dir = (EXPERIMENT_DIR / config["results_directory"]).resolve()
    test_file = routes_dir / "test_routes.json"
    sampling_file = results_dir / "test_route_sampling.json"
    development_file = routes_dir / "initial_test_routes.json"

    if test_file.exists() or sampling_file.exists():
        raise FileExistsError("Test sampling outputs already exist. Inspect them before generating another set.")

    development_data = read_json(development_file)

    if not map_file.is_file():
        raise FileNotFoundError(f"Map not found: {map_file}")

    for directory in (routes_dir, results_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory}")

    # Ensure the map passed the recorded validation.
    validation = read_json(MAP_REVIEW_DIR / "validation_summary.json")
    map_hash = hashlib.sha256(map_file.read_bytes()).hexdigest()

    if map_hash != validation["network_sha256"]:
        raise RuntimeError(
            "The map differs from the validated version. "
            "Check the map before sampling routes."
        )

    if development_data["map_sha256"] != map_hash:
        raise RuntimeError("The development routes refer to a different map version.")

    network = ET.parse(map_file).getroot()

    # Internal edges describe movements inside junctions.
    road_edges = [
        edge
        for edge in network.findall("edge")
        if edge.get("function") != "internal"
    ]
    signal_programs = network.findall("tlLogic")

    restrictions = read_json(MAP_REVIEW_DIR / "route_constraints.json")["forbidden_way_sequences"]

    print(f"Experiment: {config['experiment_name']}")
    print(f"Map: {map_file}")
    print("Map validation hash: matched")
    print(f"External edges: {len(road_edges)}")
    print(f"Signal programs: {len(signal_programs)}")
    print(f"Forbidden way sequences: {len(restrictions)}")

    sampling = config["route_sampling"]
    print("\nPlanned formal routes:")

    for group, limits in sampling["length_groups_m"].items():
        lower, upper = limits
        count = sampling["routes_per_group"]
        print(
            f"  {group}: {count} routes, "
            f"{lower} <= length < {upper} m"
        )

    candidates = find_endpoint_candidates(map_file, road_edges, sampling)

    if not candidates:
        raise RuntimeError("No eligible endpoint roads found.")

    output_file = routes_dir / "endpoint_candidates.json"
    report = {
        "map_sha256": map_hash,
        "sampling_settings": sampling,
        "edge_count": len(candidates),
        "lane_count": sum(len(item["lane_ids"]) for item in candidates),
        "candidates": candidates
    }

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")

    print(f"\nEligible endpoint edges: {report['edge_count']}")
    print(f"Eligible endpoint lanes: {report['lane_count']}")
    print(f"Saved: {output_file}")
    
    test_routes, sampling_report = sample_test_routes(
        map_file, road_edges, candidates, sampling, restrictions, development_data["routes"]
    )

    metadata = {
        "experiment_name": config["experiment_name"],
        "map_sha256": map_hash,
        "environment_version": ENVIRONMENT_VERSION,
        "adapter_sha256": hashlib.sha256((EXPERIMENT_DIR / "ottawa_env.py").read_bytes()).hexdigest(),
        "sampler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "development_routes_sha256": hashlib.sha256(development_file.read_bytes()).hexdigest(),
        "seed": sampling["formal_seed"],
        "scenario": config["scenario"],
        "sampling_settings": sampling
    }

    sampling_report = {**metadata, **sampling_report}
    with sampling_file.open("x", encoding="utf-8") as file:
        json.dump(sampling_report, file, indent=2)
        file.write("\n")

    if not sampling_report["complete"]:
        raise RuntimeError(f"Could not fill all groups. See {sampling_file}")

    test_report = {
        **metadata,
        "purpose": "Fixed test routes shared by empty and mixed traffic scenarios.",
        "length_definition": "Driving lane-path length, including connectors and lane changes, starting 5 m into the first lane.",
        "route_count": len(test_routes),
        "routes": test_routes
    }

    with test_file.open("x", encoding="utf-8") as file:
        json.dump(test_report, file, indent=2)
        file.write("\n")

    print("\nTest routes:")
    for group in sampling["length_groups_m"]:
        lengths = [item["length_m"] for item in test_routes if item["group"] == group]
        print(f"  {group}: {len(lengths)} routes | {min(lengths):.2f}-{max(lengths):.2f} m")

    print(f"\nSampling attempts: {sampling_report['attempts']}")
    print(f"Rejected candidates: {sampling_report['rejected_count']}")
    for reason, count in sampling_report["rejected_by_reason"].items():
        print(f"  {reason}: {count}")

    print(f"\nSaved: {test_file}")
    print(f"Saved: {sampling_file}")
    print("No driving models loaded. No vehicles driven. Development routes preserved.")

if __name__ == "__main__":
    main()
