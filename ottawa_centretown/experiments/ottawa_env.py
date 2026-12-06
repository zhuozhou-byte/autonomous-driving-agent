"""
Build fixed Ottawa lane paths and check route feasibility 
or teacher/frozen SAC driving.
"""

from pathlib import Path
import hashlib
import json
import sys

EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EXPERIMENT_DIR.parents[1]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# Import project modules after adding the project root to the search path.
import train_sac_dense_traffic as dense

ENVIRONMENT_VERSION = "ottawa_bounded_reference_v1"
REFERENCE_VEHICLE_WIDTH_M = 1.852
REFERENCE_VEHICLE_LENGTH_M = 4.515


def bounded_reference_position(geometry, station):
    """Scale each bend profile uniformly to fit the lane's vehicle-center margin."""
    np = dense.np
    s = float(np.clip(station, 0.0, geometry.length))
    i = geometry.segment(s)
    center = geometry.points[i] + geometry.directions[i] * (s - geometry.stations[i])
    if not len(geometry.bend_stations):
        return center
    bend = int(np.argmin(abs(geometry.bend_stations - s)))
    bend_station = geometry.bend_stations[bend]
    profile = geometry.bend_offsets[bend]
    support = dense.route.BEND_PREVIEW_STATIONS_M
    # Include half a vehicle length beyond the profile when checking lane widths.
    a = geometry.segment(bend_station + support[0] - REFERENCE_VEHICLE_LENGTH_M / 2)
    b = geometry.segment(bend_station + support[-1] + REFERENCE_VEHICLE_LENGTH_M / 2) + 1
    margin = max(0.0, float(np.min(geometry.plan.segment_widths[a:b]) - REFERENCE_VEHICLE_WIDTH_M) / 2)
    peak = max(abs(value) for value in profile)
    scale = min(1.0, margin / peak) if peak else 1.0
    offset = float(np.interp(s - bend_station, support, profile)) * scale
    normal = np.array([-geometry.directions[i, 1], geometry.directions[i, 0]])
    return center - offset * geometry.bend_signs[bend] * normal


class OttawaNpcGeometry(dense.DenseNpcGeometry):
    """Apply the same geometric reference bound to background vehicles."""
    position_at = bounded_reference_position


class OttawaPopulation(dense.DensePopulation):
    """Keep the original traffic generation and use bounded reference geometry."""
    def geometry(self, plan):
        key = id(plan)
        if key not in self._geometry:
            self._geometry[key] = OttawaNpcGeometry(plan)
        return self._geometry[key]


def read_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)

def plan_saved_route(net, edge_ids, start_offset=5.0):
    """Build a lane path along saved roads using the original lane-change rules."""
    route = dense.route

    if not edge_ids:
        raise ValueError("The saved road sequence is empty.")

    permissions = route._change_restrictions(net)

    def length(lane):
        return route.geomhelper.polyLength(lane.getShape())

    def path_length(pieces):
        total = sum(route.geomhelper.polyLength(shape) for _, shape, _, _ in pieces)
        total += sum(route.dist(a[1][-1], b[1][0]) for a, b in zip(pieces, pieces[1:]))
        return total

    states = {
        lane: (0.0, [])
        for lane in net.getEdge(edge_ids[0]).getLanes()
        if lane.allows("passenger") and length(lane) > start_offset
    }

    for index, edge_id in enumerate(edge_ids):
        next_states = {}
        finishes = []
        last = index == len(edge_ids) - 1

        for entry, (_, history) in states.items():
            low = start_offset if index == 0 else 0.0

            for exit_lane in net.getEdge(edge_id).getLanes():
                if not exit_lane.allows("passenger"):
                    continue

                pieces = route._edge_maneuver(entry, exit_lane, low, length(exit_lane), length, permissions)
                if not pieces:
                    continue

                if last:
                    combined = history + pieces
                    finishes.append((path_length(combined), combined))
                    continue

                for connection in exit_lane.getOutgoing():
                    if connection.getToLane().getEdge().getID() != edge_ids[index + 1]:
                        continue

                    for turn in route._turn_paths(net, connection):
                        target = turn[-1][1]
                        combined = history + pieces[:-1]
                        combined.append((exit_lane, pieces[-1][1], connection, pieces[-1][3]))

                        for position, (_, lane) in enumerate(turn[:-1]):
                            combined.append((lane, lane.getShape(), turn[position + 1][0], None))

                        cost = path_length(combined) + route.dist(combined[-1][1][-1], target.getShape()[0])
                        if target not in next_states or cost < next_states[target][0]:
                            next_states[target] = (cost, combined)

        if last:
            if not finishes:
                raise ValueError(f"No feasible lane path finishes on {edge_id}.")

            plan = route._assemble_pieces(min(finishes, key=lambda item: item[0])[1])
            if list(plan.edge_ids) != list(edge_ids):
                raise RuntimeError("The generated path differs from the saved road sequence.")
            check_driving_geometry(plan)
            return plan

        if not next_states:
            raise ValueError(f"No feasible lane transition: {edge_id} -> {edge_ids[index + 1]}")
        states = next_states


def check_driving_geometry(plan, vehicle_width=1.852):
    """Reject physically incompatible paths before evaluating the current vehicle."""
    if float(min(plan.segment_widths)) < vehicle_width:
        raise ValueError(f"Path contains a lane narrower than the {vehicle_width:.3f} m ego vehicle.")
    vectors = dense.np.diff(plan.points, axis=0)
    lengths = dense.np.linalg.norm(vectors, axis=1)
    if not dense.np.isfinite(plan.points).all() or dense.np.any(lengths <= 1e-6):
        raise ValueError("Path contains non-finite coordinates or zero-length segments.")
    directions = vectors / lengths[:, None]
    if dense.np.any(dense.np.sum(directions[:-1] * directions[1:], axis=1) < -0.5):
        raise ValueError("Path contains a heading reversal greater than 120 degrees.")


class OttawaEnv(dense.DenseTrafficEnv):
    """Use the original environment with a fixed, verified Ottawa route."""
    position_at = bounded_reference_position

    def _get_reset_return(self, info):
        """Check vehicle dimensions and initialize bounded background-traffic geometry."""
        if not dense.np.allclose([self.vehicle.WIDTH, self.vehicle.LENGTH], [REFERENCE_VEHICLE_WIDTH_M, REFERENCE_VEHICLE_LENGTH_M], rtol=0, atol=1e-6):
            raise RuntimeError("Update the reference body dimensions for this vehicle type.")
        if self.population is None:
            self.population = OttawaPopulation(self, self.net, density=self.density)
        return super()._get_reset_return(info)

    def __init__(self, route_id="dev_short_02", render=False, traffic="none", density="moderate"):
        config = read_json(EXPERIMENT_DIR / "configs" / "common.json")
        map_file = (EXPERIMENT_DIR / config["map_file"]).resolve()
        routes_file = EXPERIMENT_DIR / config["routes_directory"] / "initial_test_routes.json"
        route_data = read_json(routes_file)

        if hashlib.sha256(map_file.read_bytes()).hexdigest() != route_data["map_sha256"]:
            raise RuntimeError("The map differs from the version used to generate the routes.")

        matches = [item for item in route_data["routes"] if item["route_id"] == route_id]

        if len(matches) != 1:
            raise ValueError(f"Expected exactly one saved route named {route_id}.")

        self.saved_route = matches[0]

        # Keep the saved route and reuse the original traffic generator.
        super().__init__(map_file, render=render, random_routes=False, traffic=traffic, density=density)

        try:
            plan = plan_saved_route(self.net, self.saved_route["edges"], start_offset=5.0)

            # Never replace the saved route with another path.
            if list(plan.edge_ids) != self.saved_route["edges"]:
                raise RuntimeError("The lane planner selected a different road sequence.")

            self.set_route(plan)
            self.ottawa_plan = plan

        except Exception:
            self.close()
            raise


def check_route_plans():
    """Check saved routes"""
    config = read_json(EXPERIMENT_DIR / "configs" / "common.json")
    map_file = (EXPERIMENT_DIR / config["map_file"]).resolve()
    routes_file = EXPERIMENT_DIR / config["routes_directory"] / "initial_test_routes.json"
    route_data = read_json(routes_file)

    if hashlib.sha256(map_file.read_bytes()).hexdigest() != route_data["map_sha256"]:
        raise RuntimeError("The map differs from the version used to generate the routes.")

    net = dense.route.read_network(map_file)
    passed = 0
    for saved_route in route_data["routes"]:
        route_id = saved_route["route_id"]
        try:
            plan = plan_saved_route(net, saved_route["edges"], start_offset=5.0)
        except ValueError as error:
            print(f"BLOCKED | {route_id} | {error}")
            continue

        passed += 1
        print(f"OK | {route_id} | {plan.length_m:.2f} m | Lane changes: {len(plan.lane_changes)} | Signal links: {len(plan.signals)}")

    print(f"\nLane-path checks passed: {passed}/{len(route_data['routes'])}")
    print("No vehicles run, no models loaded, no files written.")


def main():
    """Run one development route without saving formal evaluation results."""
    driver = "sac"  # Choose "teacher" or "sac".

    if driver not in ("teacher", "sac"):
        raise ValueError(f"Unknown driver: {driver}")

    model = None

    if driver == "sac":
        model_file = PROJECT_DIR / "models" / "sac_dense_traffic.zip"
        model = dense.SAC.load(str(model_file), device="cpu")

    env = OttawaEnv(route_id="dev_short_02", render=False, traffic="mixed", density="moderate")

    try:
        observation, info = env.reset(seed=41001)

        if not env.observation_space.contains(observation):
            raise RuntimeError("Initial observation does not match the observation space.")
        if model is not None:
            if model.observation_space != env.observation_space or model.action_space != env.action_space:
                raise RuntimeError("Model and environment spaces do not match.")

        dt = dense.route.DRIVE_DT_S
        max_steps = int(env.config["horizon"])
        failure_keys = (
            "collision", "out_of_lane", "wrong_way", "red_violation",
            "yellow_violation", "goal_overshoot", "yield_violation",
            "following_violation", "headway_violation"
        )
        failures = set()
        overspeed_seen = False
        terminated = truncated = False

        print(f"Route: {env.saved_route['route_id']}")
        print(f"Driver: {driver}")
        print(f"Traffic: {env.traffic}; density: {env.density}; signals enabled")
        print(f"Driving path length: {env.ottawa_plan.length_m:.2f} m")
        print(f"Maximum simulated time: {max_steps * dt:.1f} s")

        for step in range(1, max_steps + 1):
            if driver == "teacher":
                action = env.teacher_action()
            else:
                action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)

            failures.update(key for key in failure_keys if info.get(key))
            overspeed_seen |= bool(info.get("had_overspeed"))

            if step % 100 == 0 or terminated or truncated:
                remaining = float(info.get("remaining_m", env.length - env.station))
                speed = float(env.vehicle.speed)
                print(f"Time: {step * dt:.1f} s | Remaining: {remaining:.1f} m | Speed: {speed:.2f} m/s", flush=True)

            if terminated or truncated:
                break

        if truncated or not terminated:
            failures.add("timeout")

        if info.get("failed") and not failures:
            failures.add("unspecified_environment_failure")

        arrived = bool(info.get("arrived"))
        print("\nInitial route check:")
        print(f"Arrived: {arrived}")
        print(f"Failures: {sorted(failures)}")
        print(f"Overspeed observed: {overspeed_seen}")
        print(f"Simulated time: {step * dt:.1f} s")
        print(f"Signal links crossed: {info.get('signals_crossed', 0)}")
        print(f"Endpoint distance: {float(info.get('endpoint_distance_m', float('nan'))):.2f} m")
        print(f"Background vehicles spawned: {info.get('spawned', 0)}")
        print(f"Lead vehicles spawned: {info.get('lead_spawned', 0)}")
        print(f"Crossing vehicles spawned: {info.get('cross_spawned', 0)}")
        print(f"Peak active background vehicles: {info.get('peak_active', 0)}")
        npc_issue_keys = ("npc_collision", "npc_red_violation", "npc_yellow_violation", "npc_out_of_lane")
        print(f"Background vehicle issues: {[key for key in npc_issue_keys if info.get(key)]}")
        print("Evaluation only: no training, model saving or result-file writing.")
    finally:
        env.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-routes"]:
        check_route_plans()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Usage: ottawa_env.py [--check-routes]")
