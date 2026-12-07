"""Load fixed test scenarios and routes."""

import argparse
import hashlib
import math

from ottawa_env import OttawaEnv, EXPERIMENT_DIR, ENVIRONMENT_VERSION, dense, plan_saved_route, read_json

SCENARIOS = tuple(f"{group}_{traffic}" for group in ("short", "medium", "long") for traffic in ("none", "mixed"))


def require(condition, message):
    if not condition:
        raise ValueError(message)

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scenario(name):
    """Read a scenario and check its route set and experiment settings."""
    require(name in SCENARIOS, f"Unknown scenario: {name}")

    common = read_json(EXPERIMENT_DIR / "configs" / "common.json")
    scenario = read_json(EXPERIMENT_DIR / "configs" / f"{name}.json")
    routes_file = (EXPERIMENT_DIR / scenario["routes_file"]).resolve()
    data = read_json(routes_file)
    map_file = (EXPERIMENT_DIR / common["map_file"]).resolve()

    require(scenario["scenario_name"] == name, "Scenario name does not match its filename.")
    require(name == f"{scenario['route_group']}_{scenario['traffic']}", "Scenario group or traffic mode mismatch.")
    require(scenario["density"] == "moderate", "Expected the fixed moderate traffic setting.")
    require(type(scenario["seed_base"]) is int and scenario["seed_base"] == 61001, "Expected seed_base 61001.")

    expected_routes_file = (EXPERIMENT_DIR / common["routes_directory"] / "test_routes.json").resolve()
    require(routes_file == expected_routes_file, "All scenarios must use the same test_routes.json.")
    require(file_hash(map_file) == data["map_sha256"], "Map hash mismatch.")
    require(data["environment_version"] == ENVIRONMENT_VERSION, "Environment version mismatch.")
    require(data["sampling_settings"] == common["route_sampling"], "Sampling settings changed.")
    require(data["scenario"] == common["scenario"], "Road-rule scenario changed.")
    require(data["seed"] == common["route_sampling"]["formal_seed"], "Route sampling seed mismatch.")

    routes = data["routes"]
    target = common["route_sampling"]["routes_per_group"]
    groups = common["route_sampling"]["length_groups_m"]
    ids = [item["route_id"] for item in routes]

    require(len(routes) == data["route_count"] == target * len(groups), "Incorrect total route count.")
    require(len(ids) == len(set(ids)), "Duplicate route IDs.")

    for group, (lower, upper) in groups.items():
        items = [item for item in routes if item["group"] == group]
        require(len(items) == target, f"Incorrect route count for {group}.")
        require(all(lower <= item["length_m"] < upper for item in items), f"Invalid lengths in {group}.")

    # Assign seeds before selecting a group, using the saved full-list order.
    selected = [
        (item, scenario["seed_base"] + index)
        for index, item in enumerate(routes)
        if item["group"] == scenario["route_group"]
    ]
    return common, scenario, data, selected


class OttawaTestEnv(OttawaEnv):
    """Load a test route and its scenario settings for evaluation."""

    def __init__(self, scenario_name, route_id=None, render=False):
        common, scenario, data, selected = load_scenario(scenario_name)

        if route_id is None:
            route_id = selected[0][0]["route_id"]

        matches = [(item, seed) for item, seed in selected if item["route_id"] == route_id]
        require(len(matches) == 1, f"Route {route_id} does not belong to {scenario_name}.")

        self.saved_route, self.episode_seed = matches[0]
        self.scenario_settings = scenario
        self.test_route_data = data
        map_file = (EXPERIMENT_DIR / common["map_file"]).resolve()

        # Initialize the driving environment (not loading a development route).
        dense.DenseTrafficEnv.__init__(
            self, map_file, render=render, random_routes=False,
            traffic=scenario["traffic"], density=scenario["density"]
        )

        try:
            saved = self.saved_route
            require(saved["start_offset_m"] == 5.0, "Unexpected route start offset.")
            plan = plan_saved_route(self.net, saved["edges"], start_offset=saved["start_offset_m"])

            require(list(plan.edge_ids) == saved["edges"], "Road sequence changed.")
            require(list(plan.lane_ids) == saved["lane_ids"], "Lane sequence changed.")
            require(math.isclose(plan.length_m, saved["length_m"], rel_tol=0, abs_tol=1e-6), "Driving path length changed.")
            require(len(plan.signals) == saved["signal_links"], "Signal-link count changed.")
            require(len(plan.lane_changes) == saved["lane_changes"], "Lane-change count changed.")

            self.set_route(plan)
            self.ottawa_plan = plan
        except Exception:
            self.close()
            raise

    def reset(self, seed=None, options=None):
        """Use the same assigned seed for this route across paired scenarios."""
        if seed is not None and seed != self.episode_seed:
            raise ValueError(f"This route requires seed {self.episode_seed}.")
        return super().reset(seed=self.episode_seed, options=options)


def main():
    """List scenario settings or check one environment reset without driving."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-scenarios", action="store_true")
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--route")
    args = parser.parse_args()

    if args.list_scenarios:
        if args.scenario or args.route:
            parser.error("Use --list-scenarios on its own.")

        for name in SCENARIOS:
            _, scenario, _, selected = load_scenario(name)
            seeds = [seed for _, seed in selected]
            print(f"{name}: {len(selected)} routes | seeds {min(seeds)}-{max(seeds)}")

        print("Configuration checks passed. No environment created.")
        return

    if not args.scenario:
        parser.error("Provide --scenario or --list-scenarios.")

    env = OttawaTestEnv(args.scenario, route_id=args.route)

    try:
        observation, info = env.reset()
        require(env.observation_space.contains(observation), "Initial observation is outside the observation space.")

        print(f"Scenario: {env.scenario_settings['scenario_name']}")
        print(f"Route: {env.saved_route['route_id']}")
        print(f"Seed: {env.episode_seed}")
        print(f"Traffic: {env.traffic}; density: {env.density}")
        print(f"Driving path length: {env.ottawa_plan.length_m:.2f} m")
        print(f"Signal links: {len(env.ottawa_plan.signals)}")
        print(f"Planned lane changes: {len(env.ottawa_plan.lane_changes)}")
        print(f"Observation shape: {observation.shape}")
        print(f"Action space: {env.action_space}")
        print(f"Active background vehicles after reset: {len(env.population.active)}")
        print("Reset check passed. No driving steps, model inference or result files.")
    finally:
        env.close()


if __name__ == "__main__":
    main()