"""Train or drive a SAC agent on random routes through dense city traffic."""

import argparse
import math
from pathlib import Path

import train_sac_city_traffic as city
from metadrive.manager.base_manager import BaseManager

route, traffic, junction = city.route, city.traffic, city.junction
np, torch, SAC = city.np, city.torch, city.SAC
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_FILE = PROJECT_DIR / "models" / "sac_dense_traffic.zip"
DEFAULT_MAP = PROJECT_DIR / "sumo_region.net.xml"
TRAIN_SEED = 523
TRAIN_SEEDS = (120_000, 720_000)
TRAIN_TRAFFIC_MODES = ("mixed", "cross")
TRAIN_DENSITIES = ("moderate", "dense")
ROUTE_LENGTH_M = (300.0, 3000.0)
ENDPOINT_MARGIN_M = 7.0
ROUTE_ATTEMPTS = 200
DEMO_STEPS = 22_000
CORRECTION_STEPS = 8_000
CLONE_UPDATES = 2_000
CORRECTION_UPDATES = 1_000
ONLINE_STEPS = 20_000
BATCH_SIZE = 128
CLONE_LR = 0.0003
ACTOR_LR = 0.000015
ANCHOR_WEIGHT = 50.0
ACTION_NOISE = 0.04
CROSS_ENTRY_TOLERANCE_M = city.CONFLICT_ENTRY_TOLERANCE_M
CROSS_TARGET_GAIN = 0.8


DENSITY_SETTINGS = {
    "moderate": dict(lead_stations=(21.5, 43.0, 68.0), active_limit=9, crossing_count=4,
                     activation_m=75.0, release_s=(2.6, 3.6)),
    "dense": dict(lead_stations=(21.5, 43.0, 68.0, 93.0), active_limit=12, crossing_count=6,
                  activation_m=90.0, release_s=(2.0, 3.0)),
}
DENSE_SPAWN_CLEARANCE_M = 10.0
DENSE_INITIAL_HEADWAY_S = 2.0
DENSE_SPAWN_BUFFER_M = 5.0
DENSE_SPAWN_DECEL_MPS2 = 1.8
DENSE_CROSS_APPROACH_M = 48.0
DENSE_LEAD_SCAN_M = 30
DENSE_STRAIGHT_LOOKAHEAD_M = 9.0
DENSE_SIGNAL_SPAWN_MARGIN_M = 8.0
DENSE_NPC_STOPPED_MPS = 0.2
CROSSING_FLOWS = ("single", "opposing")
DEFAULT_CROSSING_FLOWS = "opposing"
OPPOSING_HEADING_COS = -0.95
OPPOSING_CLEARANCE_M = 0.25
OPPOSING_SAMPLE_M = 1.0
EXIT_QUEUE_TRIGGER_M = (25.0, 65.0)
EXIT_QUEUE_REAR_OFFSET_M = 4.0
EXIT_QUEUE_HOLD_S = (30.0, 45.0)
EXIT_QUEUE_STRAIGHT_ROOM_M = 15.0
EXIT_QUEUE_ENDPOINT_MARGIN_M = 15.0
EXIT_QUEUE_STRAIGHT_COS = 0.995
REROUTE_PREVIEW_M = 110.0
REROUTE_LEAD_MARGIN_M = 25.0
REROUTE_CROSS_MARGIN_M = 45.0
CLOSURE_FIRST_PROGRESS_M = 80.0
CLOSURE_SPACING_M = 350.0
CLOSURE_RETRY_M = 40.0
CLOSURE_SEARCH_M = 350.0
CLOSURE_STOPPED_MPS = 0.3
CLOSURE_WAIT_ZONE_M = 12.0
CLOSURE_QUEUE_HEAD_M = 6.0
CLOSURE_QUEUE_LOOKAHEAD_M = 150.0
CLOSURE_HORIZON_MARGIN_S = 20.0
DEFAULT_CLOSURE_DURATION_S = 120.0
INCIDENT_CRUISE_MPS = 4.0
INCIDENT_MIN_SAVING_S = 8.0


def road_visits(net, geometry):
    if not hasattr(geometry, "_road_visits"):
        visits = []
        for start, end, lane, _ in geometry.plan.lane_spans:
            edge = net.getLane(lane).getEdge().getID()
            junction = next(((entry, node) for entry, exit_s, node in geometry.plan.junctions
                             if abs(exit_s - start) < 1e-5), None)
            if visits and visits[-1]["edge"] == edge and junction is None:
                visits[-1]["road_end_s"] = end
            else:
                stop, node = junction if junction else (start, None)
                visits.append(dict(edge=edge, stop_s=stop, road_entry_s=start, road_end_s=end, junction_id=node))
        geometry._road_visits = visits
    return geometry._road_visits


def closure_boundary(net, geometry, station, vehicle, edges):
    visits = [visit for visit in road_visits(net, geometry) if visit["edge"] in edges]
    if not visits:
        return None
    front = city.front_station(geometry, vehicle, station)
    rear = min(geometry.project(point, station)[0] for point in junction.vehicle_corners(vehicle))
    for visit in visits:
        if visit["road_end_s"] >= rear:
            return dict(**visit, front_s=front, rear_s=rear, distance=visit["stop_s"] - front)
    return None


def closure_pedal(distance, speed):
    target = math.sqrt(2 * city.CONFLICT_BRAKING_MPS2 * max(0., distance - city.CONFLICT_STOP_BUFFER_M))
    pedal = city.CONFLICT_SPEED_GAIN * (target - speed)
    if distance <= city.CONFLICT_STOP_BUFFER_M + city.CONFLICT_HOLD_MARGIN_M:
        pedal = min(pedal, city.CONFLICT_HOLD_THROTTLE)
    return float(np.clip(pedal, -1, 1))


def route_travel_time(plan, start, end):
    lengths = np.linalg.norm(np.diff(plan.points, axis=0), axis=1)
    stations = np.r_[0., lengths.cumsum()]
    distance = np.maximum(0., np.minimum(stations[1:], end) - np.maximum(stations[:-1], start))
    speeds = np.minimum(plan.segment_speeds, INCIDENT_CRUISE_MPS)
    return float(np.sum(distance / speeds))


class ClosureBrakeManager(BaseManager):
    def __init__(self, env):
        super().__init__()
        self.env = env

    def step(self):
        env = self.env
        if not env.closed_edges:
            return
        cars = [(env.vehicle, env.closure_queue_state)]
        cars += [(driver.vehicle, getattr(driver, "closure_stop", None)) for driver in env.population.active]
        for car, state in cars:
            if (state is not None and state["edge"] in env.closed_edges and
                    0 < state["distance"] < CLOSURE_QUEUE_LOOKAHEAD_M and
                    car.speed < CLOSURE_STOPPED_MPS and car.throttle_brake < 0):
                # Bullet limits wheel braking by impulse, so taper it with remaining momentum.
                brake = min(car.config["max_brake_force"], car.body.getMass() * car.speed / 4.)
                for wheel in range(4):
                    car.system.applyEngineForce(0., wheel)
                    car.system.setBrake(brake, wheel)


DenseNpcGeometry = city.NpcGeometry


class DenseNpcDriver(city.NpcDriver):
    def command(self):
        action = super().command()
        edges = self.env.closed_edges
        self.closure_stop = (closure_boundary(self.population.net, self.geometry, self.station, self.vehicle, edges)
                             if edges else None)
        if self.closure_stop is not None and self.closure_stop["distance"] <= city.CONFLICT_SENSOR_M:
            action[1] = min(action[1], closure_pedal(self.closure_stop["distance"], self.vehicle.speed))
        return action

    def after_step(self):
        super().after_step()
        state = getattr(self, "closure_stop", None)
        if state is not None:
            front = city.front_station(self.geometry, self.vehicle, self.station)
            metrics = self.population.metrics
            metrics["npc_closure_stop_violation"] |= state["front_s"] < state["stop_s"] <= front
            metrics["npc_closed_road_violation"] |= state["front_s"] < state["road_entry_s"] <= front
            metrics["npc_road_closure_wait_steps"] += int(self.vehicle.speed < CLOSURE_STOPPED_MPS and
                                                        0 < state["distance"] < CLOSURE_WAIT_ZONE_M)

    def finished_route(self):
        if self.kind == "cross":
            return self.station + self.vehicle.LENGTH / 2 >= self.geometry.length
        return super().finished_route()

    def should_yield_to_cross(self, other, occurrence=None):
        lead_s, cross_s = (other.ego_cross_s, other.cross_s) if occurrence is None else occurrence
        committed = abs(lead_s - self.station) < city.NPC_OCCUPIED_HALF_LENGTH_M
        cross_waiting = (cross_s - other.station > city.NPC_OCCUPIED_HALF_LENGTH_M and
                         other.speed < DENSE_NPC_STOPPED_MPS)
        return super().should_yield_to_cross(other, occurrence) and not (committed and cross_waiting)


class DensePopulation(city.TrafficPopulation):
    def __init__(self, env, net, density="dense", crossing_flows=DEFAULT_CROSSING_FLOWS, exit_queue=True):
        if density not in DENSITY_SETTINGS:
            raise ValueError(f"Unknown traffic density: {density}")
        super().__init__(env, net)
        self.density = density
        self.settings = DENSITY_SETTINGS[density]
        self.crossing_flows = crossing_flows
        self.exit_queue_enabled = exit_queue

    def select_crossings(self, candidates):
        chosen = super().select_crossings(candidates)
        if self.crossing_flows == "single" or not chosen:
            return chosen
        _, first, first_s, _ = chosen[0]
        geometry = self.geometry(first)
        heading = geometry.directions[geometry.segment(first_s)]
        points = np.array([geometry.extended_position(s)
                           for s in np.arange(0, geometry.length + OPPOSING_SAMPLE_M, OPPOSING_SAMPLE_M)])
        clearance = self.env.vehicle.WIDTH + OPPOSING_CLEARANCE_M
        for candidate in candidates:
            _, plan, station, _ = candidate
            if plan.edge_ids[0] == first.edge_ids[0]:
                continue
            other = self.geometry(plan)
            if heading @ other.directions[other.segment(station)] > OPPOSING_HEADING_COS:
                continue
            delta = points[:, None, :] - other.points[None, :-1, :]
            along = np.clip(np.einsum("ijk,jk->ij", delta, other.directions), 0, other.lengths)
            residual = delta - along[:, :, None] * other.directions
            if np.min(np.einsum("ijk,ijk->ij", residual, residual)) <= clearance**2:
                continue
            chosen.append(candidate)
            break
        return chosen

    def geometry(self, plan):
        key = id(plan)
        if key not in self._geometry:
            self._geometry[key] = DenseNpcGeometry(plan)
        return self._geometry[key]

    def reset(self, seed, mode):
        super().reset(seed, "cross" if mode in ("cross", "mixed") else "none")
        self.mode = mode
        self.active_steps = self.steps = 0
        self.opposing_encounters = set()
        counts = {}
        for item in self.crossings:
            node = item["junction_visit"]
            counts[node] = counts.get(node, 0) + 1
        quotas = {}
        for item in self.crossings:
            node = item["junction_visit"]
            index = quotas.get(node, 0)
            total = self.settings["crossing_count"]
            item["quota"] = total // counts[node] + int(index < total % counts[node])
            quotas[node] = index + 1
        self.metrics.update(mean_active_npcs=0.0, time_with_8plus_npcs_s=0.0,
                            npc_closure_stop_violation=False, npc_closed_road_violation=False,
                            npc_road_closure_wait_steps=0,
                            density=self.density, spawn_attempts=0, spawn_deferred=0,
                            crossing_flows=self.crossing_flows, crossing_streams=len(self.crossings),
                            opposing_junctions=sum(count > 1 for count in counts.values()),
                            opposing_junctions_encountered=0, simultaneous_opposing_steps=0,
                            exit_queue_spawned=0, exit_queue_junction=None)
        if mode in ("queue", "mixed"):
            for i, requested in enumerate(self.settings["lead_stations"]):
                station = self.safe_lead_station(requested)
                if station is None:
                    continue
                speed = float(self.rng.uniform(*city.NPC_CRUISE_MPS))
                self.spawn(self.env.plan, station, speed, "lead", stopping=i == 1)

    def safe_lead_station(self, requested):
        geom = self.geometry(self.env.plan)
        for station in np.arange(requested, min(requested + DENSE_LEAD_SCAN_M, geom.length - 15), 1.0):
            i = geom.segment(station - 3)
            j = geom.segment(station + DENSE_STRAIGHT_LOOKAHEAD_M)
            if np.min(geom.directions[i:j + 1] @ geom.directions[i]) < 0.995:
                continue
            if any(abs(s - station) < DENSE_SIGNAL_SPAWN_MARGIN_M for s, _, _ in self.env.signals):
                continue
            if any(abs(driver.station - station) < DENSE_SPAWN_CLEARANCE_M + junction.DefaultVehicle.DEFAULT_LENGTH
                   for driver in self.active if driver.kind == "lead"):
                continue
            return float(station)
        return None

    def spawn(self, plan, station, speed, kind, crossing=None, stopping=False):
        self.metrics["spawn_attempts"] += 1
        if kind == "cross" and set(plan.edge_ids) & self.env.closed_edges:
            self.metrics["spawn_deferred"] += 1
            return False
        half = junction.DefaultVehicle.DEFAULT_LENGTH / 2
        visits = road_visits(self.net, self.geometry(plan)) if self.env.closed_edges else ()
        for visit in visits:
            if visit["edge"] not in self.env.closed_edges or visit["road_end_s"] < station - half:
                continue
            distance = visit["stop_s"] - station - half
            if distance < city.CONFLICT_STOP_BUFFER_M:
                self.metrics["spawn_deferred"] += 1
                return False
            speed = min(speed, math.sqrt(2 * city.CONFLICT_BRAKING_MPS2 * (distance - city.CONFLICT_STOP_BUFFER_M)))
            break
        if station < 4 or station > plan.length_m - 10:
            self.metrics["spawn_deferred"] += 1
            return False
        point = self.geometry(plan).extended_position(station)
        vehicles = [self.env.vehicle] + [driver.vehicle for driver in self.active]
        if any(np.linalg.norm(vehicle.position - point) < DENSE_SPAWN_CLEARANCE_M for vehicle in vehicles):
            self.metrics["spawn_deferred"] += 1
            return False
        half_length = junction.DefaultVehicle.DEFAULT_LENGTH / 2
        for stop_s, tls, link in plan.signals:
            distance = stop_s - station - half_length
            if distance > 0:
                color = junction.libsumo.trafficlight.getRedYellowGreenState(tls)[link].lower()
                if color in ("r", "u", "y"):
                    speed = min(speed, math.sqrt(2 * DENSE_SPAWN_DECEL_MPS2 * max(0., distance - DENSE_SPAWN_BUFFER_M)))
                break
        for driver in self.active:
            if driver.plan is plan and driver.station > station:
                gap = driver.station - station - (driver.vehicle.LENGTH + junction.DefaultVehicle.DEFAULT_LENGTH) / 2
                speed = min(speed, max(0.0, (gap - DENSE_SPAWN_BUFFER_M) / DENSE_INITIAL_HEADWAY_S))
            elif driver.plan is not plan:
                front = city.projected_front(self.geometry(plan), station, self.env.vehicle, driver.vehicle)
                if front is not None:
                    speed = min(speed, max(0.0, (front[1] - DENSE_SPAWN_BUFFER_M) / DENSE_INITIAL_HEADWAY_S))
        front = city.projected_front(self.geometry(plan), station, self.env.vehicle, self.env.vehicle)
        if front is not None:
            speed = min(speed, max(0.0, (front[1] - DENSE_SPAWN_BUFFER_M) / DENSE_INITIAL_HEADWAY_S))
        cruise = float(self.rng.uniform(*city.NPC_CRUISE_MPS))
        driver = DenseNpcDriver(self, plan, station, speed, kind, crossing=crossing, stopping=stopping)
        driver.cruise = cruise
        self.active.append(driver)
        self.spawn_events.append(dict(uid=driver.uid, kind=kind, time=self.time, station=station))
        self.metrics["spawned"] += 1
        self.metrics[f"{kind}_spawned"] += 1
        self.metrics["peak_active"] = max(self.metrics["peak_active"], len(self.active))
        return True

    def junction_is_clear(self, entry, exit_station, node_id):
        shape = np.asarray(self.net.getNode(node_id).getShape(), dtype=float)
        low, high = (shape.min(axis=0), shape.max(axis=0)) if len(shape) else (None, None)
        vehicles = [(self.env.plan, self.env.station, self.env.vehicle)]
        vehicles.extend((driver.plan, driver.station, driver.vehicle) for driver in self.active)
        for plan, station, vehicle in vehicles:
            corners = np.asarray(list(junction.vehicle_corners(vehicle)))
            geom = self.geometry(plan)
            positions = [geom.project(point, station)[0] for point in corners]
            front, rear = max(positions), min(positions)
            stopping = (vehicle.speed**2 / (2 * city.CONFLICT_BRAKING_MPS2) +
                        vehicle.speed * route.DRIVE_DT_S + city.CONFLICT_STOP_BUFFER_M)
            spans = [(entry, exit_station)] if plan is self.env.plan else [
                (start, end) for start, end, node in plan.junctions if node == node_id]
            for start, end in spans:
                if front >= start and rear <= end:
                    return False
                if front < start and start - front < stopping:
                    return False
            if plan is not self.env.plan and low is not None:
                if np.all(corners.max(axis=0) >= low) and np.all(corners.min(axis=0) <= high):
                    return False
        return True

    def spawn_exit_queue(self):
        if (not self.exit_queue_enabled or self.mode not in ("mixed", "queue") or self.metrics["exit_queue_spawned"] or
                len(self.active) >= self.settings["active_limit"]):
            return
        plan = self.env.plan
        geom = self.geometry(plan)
        half_length = junction.DefaultVehicle.DEFAULT_LENGTH / 2
        for index, (entry, exit_station, node_id) in enumerate(plan.junctions):
            if not EXIT_QUEUE_TRIGGER_M[0] <= entry - self.env.station <= EXIT_QUEUE_TRIGGER_M[1]:
                continue
            station = exit_station + half_length + EXIT_QUEUE_REAR_OFFSET_M
            room_end = station + EXIT_QUEUE_STRAIGHT_ROOM_M
            next_entry = plan.junctions[index + 1][0] if index + 1 < len(plan.junctions) else geom.length
            if room_end > next_entry or station + EXIT_QUEUE_ENDPOINT_MARGIN_M > geom.length:
                continue
            first, last = geom.segment(exit_station), geom.segment(room_end)
            if np.min(geom.directions[first:last + 1] @ geom.directions[first]) < EXIT_QUEUE_STRAIGHT_COS:
                continue
            if not self.junction_is_clear(entry, exit_station, node_id):
                continue
            if not self.spawn(plan, station, 0.0, "lead"):
                continue
            driver = self.active[-1]
            driver.is_exit_queue = True
            driver.stop_at = 0.0  # Hold immediately, independent of projection rounding.
            driver.stop_hold = float(self.rng.uniform(*EXIT_QUEUE_HOLD_S))
            driver.stop_elapsed = 0.0
            self.metrics["exit_queue_spawned"] = 1
            self.metrics["exit_queue_junction"] = node_id
            return

    def before_step(self):
        self.time += route.DRIVE_DT_S
        self.spawn_exit_queue()
        for item in self.crossings:
            ahead = item["ego_s"] - self.env.station
            if not (8 < ahead < self.settings["activation_m"] and
                    item["spawned"] < item["quota"] and
                    self.time >= item["next_release"] and len(self.active) < self.settings["active_limit"]):
                continue
            station = max(4.0, item["npc_s"] - DENSE_CROSS_APPROACH_M)
            speed = float(self.rng.uniform(*city.NPC_CRUISE_MPS))
            if self.spawn(item["plan"], station, speed, "cross",
                          crossing=(item["ego_s"], item["npc_s"], item["junction_id"], item["junction_visit"])):
                item["spawned"] += 1
                item["next_release"] = self.time + float(self.rng.uniform(*self.settings["release_s"]))
        for driver in self.active:
            driver.vehicle.before_step(driver.command())
        streams = {}
        for driver in self.active:
            if (driver.kind == "cross" and driver.station <= driver.cross_s + driver.vehicle.LENGTH / 2 +
                    self.env.vehicle.WIDTH / 2 + city.CONFLICT_SIDE_BUFFER_M):
                streams.setdefault(driver.junction_visit, set()).add(driver.plan.edge_ids[0])
        opposed = {node for node, approaches in streams.items() if len(approaches) > 1}
        self.opposing_encounters.update(opposed)
        self.metrics["opposing_junctions_encountered"] = len(self.opposing_encounters)
        self.metrics["simultaneous_opposing_steps"] += int(bool(opposed))
        self.steps += 1
        self.active_steps += len(self.active)
        self.metrics["mean_active_npcs"] = self.active_steps / self.steps
        self.metrics["time_with_8plus_npcs_s"] += route.DRIVE_DT_S * (len(self.active) >= 8)


def sample_route(net, rng, endpoints=None, length_range=ROUTE_LENGTH_M, excluded_pairs=(),
                 turn_penalty_m=route.TURN_PENALTY_M):
    lanes = endpoints if endpoints is not None else route.list_endpoints(net)
    if len(lanes) < 2:
        raise ValueError("Random routing needs two connected passenger lanes.")
    for _ in range(ROUTE_ATTEMPTS):
        start, end = rng.choice(lanes, size=2, replace=False)
        if (start, end) in excluded_pairs:
            continue
        offsets = []
        for lane in (start, end):
            length = route.geomhelper.polyLength(net.getLane(lane).getShape())
            margin = min(ENDPOINT_MARGIN_M, length * 0.2)
            offsets.append(float(rng.uniform(margin, length - margin)))
        try:
            plan = route.plan_route(net, str(start), str(end), start_offset=offsets[0], end_offset=offsets[1],
                                    turn_penalty_m=turn_penalty_m)
        except ValueError:
            continue
        if length_range[0] <= plan.length_m <= length_range[1]:
            return plan, dict(start=str(start), end=str(end), start_offset=offsets[0],
                             end_offset=offsets[1], length_m=plan.length_m)
    raise ValueError(f"No connected route in length range {length_range} after {ROUTE_ATTEMPTS} attempts.")


class DenseTrafficEnv(city.MultiTrafficEnv):
    def __init__(self, map_path, *, density="dense", render=False, random_routes=False, traffic="mixed",
                 length_range=ROUTE_LENGTH_M, turn_penalty_m=route.TURN_PENALTY_M,
                 crossing_flows=DEFAULT_CROSSING_FLOWS, exit_queue=True, road_closures=0,
                 destination_closure_wait_s=0, temporary_closures=0,
                 closure_duration_s=DEFAULT_CLOSURE_DURATION_S, closure_update=None):
        if crossing_flows not in CROSSING_FLOWS:
            raise ValueError(f"Unknown crossing flows: {crossing_flows}")
        self.crossing_flows = crossing_flows
        self.exit_queue_enabled = exit_queue
        if not isinstance(road_closures, int) or road_closures < 0:
            raise ValueError("Road closures must be a nonnegative integer.")
        self.road_closures = road_closures
        if not isinstance(temporary_closures, int) or temporary_closures < 0:
            raise ValueError("Temporary closures must be a nonnegative integer.")
        if road_closures and temporary_closures:
            raise ValueError("Choose permanent or temporary automatic closures.")
        if not math.isfinite(closure_duration_s) or closure_duration_s <= 0:
            raise ValueError("Closure duration must be finite and positive.")
        self.temporary_closures = temporary_closures
        self.closure_duration_s = float(closure_duration_s)
        if closure_update is not None:
            if (len(closure_update) != 2 or not all(math.isfinite(value) for value in closure_update) or
                    not 0 < closure_update[0] < closure_duration_s or closure_update[1] < 0 or not temporary_closures):
                raise ValueError("Closure updates need temporary closures, 0 < update time < duration, and nonnegative remaining time.")
            closure_update = tuple(float(value) for value in closure_update)
        self.closure_update = closure_update
        if not math.isfinite(destination_closure_wait_s) or destination_closure_wait_s < 0:
            raise ValueError("Destination closure wait must be finite and nonnegative.")
        self.destination_closure_wait_s = float(destination_closure_wait_s)
        if len(length_range) != 2 or not all(math.isfinite(x) for x in length_range) or not 0 < length_range[0] <= length_range[1]:
            raise ValueError("Route length must contain two finite, positive, increasing bounds.")
        if not math.isfinite(turn_penalty_m) or turn_penalty_m < 0:
            raise ValueError("Turn penalty must be finite and nonnegative.")
        self.length_range = tuple(length_range)
        self.turn_penalty_m = turn_penalty_m
        self.density = density
        self.random_routes = random_routes
        self.training = False
        self.route_history = []
        super().__init__(map_path, render=render, traffic=traffic)
        self.endpoints = route.list_endpoints(self.net)

    def setup_engine(self):
        super().setup_engine()
        self.engine.register_manager("closure_brakes", ClosureBrakeManager(self))

    def reset(self, seed=None, options=None):
        self.closed_edges = set()
        self._closure_reopen_times = {}
        self._pending_closure_updates = {}
        self.closure_schedule_updates = 0
        self._destination_closure_edge = None
        self.road_closure_state = None
        self.closure_queue_state = None
        self.closure_stop_violation = self.closed_road_violation = False
        self.road_closure_wait_s = 0.0
        self.road_closure_wait_by_edge = {}
        self.waited_for_road_closure = self.resumed_after_road_closure = False
        self.road_reopenings = 0
        self.closure_events = []
        self.route_replans = 0
        self.temporary_closures_applied = 0
        self._next_closure_s = CLOSURE_FIRST_PROGRESS_M
        seed = int(self.seed_rng.integers(*TRAIN_SEEDS)) if seed is None else int(seed)
        if self.training:
            curriculum = np.random.default_rng(seed + 91_037)
            self.traffic = str(curriculum.choice(TRAIN_TRAFFIC_MODES))
            self.density = str(curriculum.choice(TRAIN_DENSITIES))
            if self.population is not None:
                self.population.density = self.density
                self.population.settings = DENSITY_SETTINGS[self.density]
        if self.random_routes:
            rng = np.random.default_rng(seed + 47_891)
            plan, details = sample_route(self.net, rng, self.endpoints, self.length_range,
                                         turn_penalty_m=self.turn_penalty_m)
            self.set_route(plan)
            self.route_history.append(dict(seed=seed, density=self.density, traffic=self.traffic, **details))
        return super().reset(seed=seed, options=options)

    def _get_reset_return(self, info):
        if self.population is None:
            self.population = DensePopulation(self, self.net, density=self.density,
                                               crossing_flows=self.crossing_flows, exit_queue=self.exit_queue_enabled)
        else:
            self.population.exit_queue_enabled = self.exit_queue_enabled
        result = super()._get_reset_return(info)
        if self.destination_closure_wait_s:
            edge = self.plan.edge_ids[-1]
            event = self.close_road(edge)
            if event["status"] == "rejected":
                raise ValueError(f"Cannot close the destination road: {event['reason']}")
            self._destination_closure_edge = edge
            self.config["horizon"] += math.ceil((self.destination_closure_wait_s + CLOSURE_HORIZON_MARGIN_S) / route.DRIVE_DT_S)
            result = self.observations[next(iter(self.agents))].observe(self.vehicle), result[1]
        return result

    def closure_state(self, plan, station, vehicle):
        if not self.closed_edges:
            return None
        state = closure_boundary(self.net, self.population.geometry(plan), station, vehicle, self.closed_edges)
        return state if state is not None and state["distance"] <= city.CONFLICT_SENSOR_M else None

    def update_conflicts(self):
        super().update_conflicts()
        self.road_closure_state = self.closure_state(self.plan, self.station, self.vehicle)
        state = self.road_closure_state
        if state is None:
            return
        conflict = dict(source="closure", junction_id=state["junction_id"], distance=state["distance"],
                        ego_entry_s=self.station + state["distance"], ego_exit_s=state["road_entry_s"],
                        arrival_eta=0., clear_eta=city.CONFLICT_TIME_SCALE_S, ego_clear_eta=city.CONFLICT_TIME_SCALE_S,
                        blocked=True, unsafe=True, occupied=False)
        if (self.conflict_state is None or conflict["distance"] <= self.conflict_state["distance"] or
                self.conflict_state["distance"] <= city.CONFLICT_ENTRY_TOLERANCE_M < conflict["distance"]):
            self.conflict_state = conflict

    def score_traffic(self, previous_conflict, previous_queue=None):
        if previous_conflict and previous_conflict.get("source") == "closure":
            previous_conflict = None
        super().score_traffic(previous_conflict, previous_queue)

    def waiting_in_closed_queue(self, state):
        if self.vehicle.speed >= CLOSURE_STOPPED_MPS or not 0 < state["distance"] < CLOSURE_QUEUE_LOOKAHEAD_M:
            return False
        if state["distance"] < CLOSURE_WAIT_ZONE_M:
            return True
        front = state["front_s"]
        drivers = sorted((driver for driver in self.population.active
                          if driver.plan is self.plan and driver.station > self.station), key=lambda driver: driver.station)
        for driver in drivers:
            next_state = closure_boundary(self.net, driver.geometry, driver.station, driver.vehicle, {state["edge"]})
            if next_state is None or next_state["rear_s"] - front > city.SHARED_LANE_LOOKAHEAD_M:
                return False
            if 0 < next_state["distance"] < CLOSURE_QUEUE_HEAD_M and driver.vehicle.speed < CLOSURE_STOPPED_MPS:
                return True
            front = next_state["front_s"]
        return False

    def close_road(self, edge_id, *, reopen_after_s=None):
        """Close an unoccupied road, rerouting when possible or waiting outside its entry junction."""
        event = dict(edge=edge_id, time_s=self.elapsed, station_m=self.station, status="rejected")
        try:
            route.validate_blocked_edges(self.net, {edge_id})
            if edge_id in self.closed_edges:
                raise ValueError("The road is already closed.")
            if reopen_after_s is not None and (not math.isfinite(reopen_after_s) or reopen_after_s <= 0):
                raise ValueError("Reopening delay must be finite and positive.")
            vehicles = [(self.plan, self.station, self.vehicle)]
            vehicles += [(driver.plan, driver.station, driver.vehicle) for driver in self.population.active]
            for plan, station, vehicle in vehicles:
                state = closure_boundary(self.net, self.population.geometry(plan), station, vehicle, {edge_id})
                if state is None:
                    continue
                stopping = (vehicle.speed**2 / (2 * city.CONFLICT_BRAKING_MPS2) + vehicle.speed * route.DRIVE_DT_S +
                            city.CONFLICT_STOP_BUFFER_M + city.CONFLICT_HOLD_MARGIN_M)
                if state["distance"] < stopping:
                    raise ValueError("A vehicle is already committed or lacks stopping room.")
        except ValueError as exc:
            event["reason"] = str(exc)
            self.closure_events.append(event)
            return event
        prepared = None
        try:
            prepared = self._prepare_closure(edge_id)
        except ValueError as exc:
            event["reason"] = str(exc)
        if prepared is not None and reopen_after_s is not None:
            event["decision"] = self.closure_decision(edge_id, prepared[0], reopen_after_s)
            if event["decision"]["choice"] == "wait":
                event["reason"] = "Waiting is competitive with the detour after travel and queue time."
                prepared = None
        if prepared is not None:
            self._apply_closure_route(prepared, event)
            event["status"] = "rerouted"
        else:
            self.closed_edges.add(edge_id)
            event["status"] = "waiting"
            self.closure_events.append(event)
            self.update_conflicts()
        if reopen_after_s is not None:
            event["reopen_at_s"] = self.elapsed + reopen_after_s
            self._closure_reopen_times[edge_id] = event["reopen_at_s"]
            self.config["horizon"] += math.ceil((reopen_after_s + CLOSURE_HORIZON_MARGIN_S) / route.DRIVE_DT_S)
        return event

    def route_eta_with_closures(self, plan, deadlines, queue_delay, edge_id):
        geometry = self.population.geometry(plan)
        delay = 0.0
        approach = None
        for visit in road_visits(self.net, geometry):
            if visit["edge"] not in self.closed_edges | {edge_id} or visit["road_end_s"] < self.station:
                continue
            if visit["edge"] not in deadlines:
                return None, None, approach
            stop = max(self.station, visit["stop_s"] - self.vehicle.LENGTH / 2 - city.CONFLICT_STOP_BUFFER_M)
            arrival = route_travel_time(plan, self.station, stop) + queue_delay + delay
            if visit["edge"] == edge_id and approach is None:
                approach = arrival
            delay += max(0., deadlines[visit["edge"]] - self.elapsed - arrival)
        return route_travel_time(plan, self.station, plan.length_m) + queue_delay + delay, delay, approach

    def closure_decision(self, edge_id, detour, reopen_after_s):
        geometry = self.population.geometry(self.plan)
        queue_delay = 0.0
        for driver in self.population.active:
            ahead = city.projected_front(geometry, self.station, self.vehicle, driver.vehicle)
            if ahead is not None:
                queue_delay += city.NPC_HEADWAY_S * max(0., 1. - ahead[2] / INCIDENT_CRUISE_MPS)
        deadlines = {**self._closure_reopen_times, edge_id: self.elapsed + reopen_after_s}
        direct, delay, approach = self.route_eta_with_closures(self.plan, deadlines, queue_delay, edge_id)
        alternative, detour_delay, _ = self.route_eta_with_closures(detour, deadlines, queue_delay, edge_id)
        saving = direct - alternative if direct is not None and alternative is not None else None
        reroute = alternative is not None and (direct is None or saving > INCIDENT_MIN_SAVING_S)
        return dict(choice="reroute" if reroute else "wait",
                    wait_eta_s=direct, detour_eta_s=alternative, approach_s=approach,
                    queue_delay_s=queue_delay, wait_delay_s=delay, detour_wait_delay_s=detour_delay,
                    estimated_saving_s=saving,
                    minimum_saving_s=INCIDENT_MIN_SAVING_S)

    def update_road_reopening(self, edge_id, *, reopen_after_s):
        """Revise a closed road's deadline and reconsider its detour without restarting traffic."""
        event = dict(edge=edge_id, time_s=self.elapsed, station_m=self.station, status="rejected",
                     kind="reopening_update", old_reopen_at_s=self._closure_reopen_times.get(edge_id))
        try:
            if edge_id not in self.closed_edges:
                raise ValueError("The road is not closed.")
            if not math.isfinite(reopen_after_s) or reopen_after_s < 0:
                raise ValueError("Remaining closure time must be finite and nonnegative.")
        except (TypeError, ValueError) as exc:
            event["reason"] = str(exc)
            self.closure_events.append(event)
            return event
        deadline = self.elapsed + reopen_after_s
        event.update(reopen_at_s=deadline, route_action="unchanged")
        self._pending_closure_updates.pop(edge_id, None)
        if reopen_after_s > 0 and event["old_reopen_at_s"] is not None and abs(deadline - event["old_reopen_at_s"]) < 1e-6:
            event["status"] = "unchanged"
            return event
        self._closure_reopen_times[edge_id] = deadline
        if edge_id == self._destination_closure_edge:
            self._destination_closure_edge = None
        self.closure_schedule_updates += 1
        event["status"] = "updated"
        if reopen_after_s == 0:
            event["route_action"] = "reopened"
            self.closure_events.append(event)
            self.reopen_road(edge_id)
            return event
        state = closure_boundary(self.net, self.population.geometry(self.plan), self.station, self.vehicle, {edge_id})
        prepared = None
        if state is not None:
            event["route_action"] = "waiting"
            try:
                prepared = self._prepare_closure(edge_id, allow_existing=True)
            except ValueError as exc:
                event["reason"] = str(exc)
            if prepared is not None:
                event["decision"] = self.closure_decision(edge_id, prepared[0], reopen_after_s)
                if event["decision"]["choice"] == "wait":
                    prepared = None
        if prepared is not None:
            self._apply_closure_route(prepared, event)
            event.update(status="updated", route_action="rerouted")
        else:
            self.closure_events.append(event)
            self.update_conflicts()
        self.extend_route_horizon()
        return event

    def reopen_road(self, edge_id):
        if edge_id not in self.closed_edges:
            return dict(edge=edge_id, time_s=self.elapsed, status="unchanged")
        self.closed_edges.remove(edge_id)
        if edge_id == self._destination_closure_edge:
            self._destination_closure_edge = None
        self._closure_reopen_times.pop(edge_id, None)
        self._pending_closure_updates.pop(edge_id, None)
        self.road_reopenings += 1
        self.update_conflicts()
        self.extend_route_horizon()
        event = dict(edge=edge_id, time_s=self.elapsed, station_m=self.station, status="reopened")
        self.closure_events.append(event)
        return event

    def extend_route_horizon(self):
        pending_wait = max(0., max(self._closure_reopen_times.values(), default=self.elapsed) - self.elapsed)
        remaining_time = (CLOSURE_HORIZON_MARGIN_S + (self.length - self.station) / 1.3 +
                          120 * len(self.signals[self.signal_index:]) + pending_wait)
        self.config["horizon"] = max(self.config["horizon"], math.ceil((self.elapsed + remaining_time) / route.DRIVE_DT_S))

    def protected_route_end(self):
        protected = self.station + REROUTE_PREVIEW_M
        for driver in self.population.active:
            if driver.kind == "lead":
                protected = max(protected, driver.station + driver.vehicle.LENGTH / 2 + REROUTE_LEAD_MARGIN_M)
            else:
                protected = max(protected, driver.ego_cross_s + REROUTE_CROSS_MARGIN_M)
        return protected

    def _prepare_closure(self, edge_id, *, allow_existing=False):
        closed = route.validate_blocked_edges(self.net, self.closed_edges | {edge_id})
        if edge_id in self.closed_edges and not allow_existing:
            raise ValueError("The road is already closed.")
        if any(edge_id in driver.plan.edge_ids for driver in self.population.active if driver.kind == "cross"):
            raise ValueError("An active crossing vehicle still uses this road.")
        protected = self.protected_route_end()
        spans = [span for span in self.plan.lane_spans if span[0] >= protected]
        if not spans:
            raise ValueError("There is no decision point beyond the active traffic.")
        join, _, lane_id, offset = spans[0]
        if any(start < join and self.net.getLane(lane).getEdge().getID() == edge_id
               for start, _, lane, _ in self.plan.lane_spans):
            raise ValueError("The road also belongs to the protected route prefix.")
        future = [span for span in spans[1:] if self.net.getLane(span[2]).getEdge().getID() == edge_id]
        if not future:
            raise ValueError("The road is outside the replaceable future route.")
        end = self.plan.lane_spans[-1]
        tail = route.plan_route(self.net, lane_id, end[2], start_offset=offset,
                                end_offset=end[3] + end[1] - end[0],
                                turn_penalty_m=self.turn_penalty_m, blocked_edges=closed)
        prefix_nodes = {node for _, exit_s, node in self.plan.junctions if exit_s <= join + 1e-6}
        future_nodes = [node for _, _, node in tail.junctions]
        if prefix_nodes.intersection(future_nodes) or len(set(future_nodes)) != len(future_nodes):
            raise ValueError("The detour revisits a protected junction.")
        for driver in self.population.active:
            if driver.kind == "cross" and any(npc_s >= driver.station - driver.vehicle.LENGTH
                                              for _, npc_s in city.path_crossings(tail, driver.plan)):
                raise ValueError("The detour crosses an active vehicle's route again.")
        return route.splice_route(self.plan, tail, join), tail, join, set(closed)

    def _replace_future_crossings(self, tail, join):
        population = self.population
        previous, spans = population.crossings, population.junction_spans
        plan = self.plan
        population.crossings, population.junction_spans = [], {}
        try:
            self.plan = tail
            if population.mode in ("mixed", "cross"):
                population.build_crossings()
        finally:
            self.plan = plan
        future, future_spans = population.crossings, population.junction_spans
        counts, assigned = {}, {}
        for item in future:
            node = item["junction_visit"]
            counts[node] = counts.get(node, 0) + 1
        for item in future:
            node = item["junction_visit"]
            index = assigned.get(node, 0)
            total = population.settings["crossing_count"]
            item["quota"] = total // counts[node] + int(index < total % counts[node])
            item["ego_s"] += join
            item["junction_visit"] = node[0], node[1] + join
            assigned[node] = index + 1
        population.crossings = [item for item in previous if item["ego_s"] < join and
                                not set(item["plan"].edge_ids) & self.closed_edges] + future
        population.junction_spans = {node: span for node, span in spans.items() if span[1] < join}
        population.junction_spans.update({(node[0], node[1] + join): (low + join, high + join)
                                         for node, (low, high) in future_spans.items()})
        population.metrics["crossing_streams"] = len(population.crossings)
        counts = {}
        for item in population.crossings:
            node = item["junction_visit"]
            counts[node] = counts.get(node, 0) + 1
        population.metrics["opposing_junctions"] = sum(count > 1 for count in counts.values())

    def request_road_closure(self, edge_id):
        """Apply a simulated closure only when a continuous, traffic-preserving detour is available."""
        event = dict(edge=edge_id, time_s=self.elapsed, station_m=self.station, status="rejected")
        try:
            prepared = self._prepare_closure(edge_id)
        except ValueError as exc:
            event["reason"] = str(exc)
            self.closure_events.append(event)
            return event
        return self._apply_closure_route(prepared, event)

    def _apply_closure_route(self, prepared, event):
        plan, tail, join, closed = prepared
        previous = self.plan
        if plan.signals and not self.sumo_running:
            if junction.libsumo.isLoaded():
                raise RuntimeError("Close the other SUMO simulation before applying the detour.")
            junction.libsumo.start(["sumo", "--net-file", self.map_path, "--step-length", str(route.DRIVE_DT_S),
                                   "--no-step-log", "true", "--duration-log.disable", "true"])
            self.sumo_running = True
            if self.elapsed:
                junction.libsumo.simulationStep(self.elapsed)
        next_light = self.signals[self.signal_index:self.signal_index + 1]
        self.set_route_geometry(plan)
        self.closed_edges = closed
        if next_light != self.signals[self.signal_index:self.signal_index + 1]:
            self.previous_light, self.clear_yellow = "", False
        for driver in self.population.active:
            if driver.kind != "lead":
                continue
            old_light = driver.plan.signals[driver.signal_index:driver.signal_index + 1]
            driver.plan, driver.geometry = plan, self.population.geometry(plan)
            if old_light != plan.signals[driver.signal_index:driver.signal_index + 1]:
                driver.previous_color, driver.clear_yellow = "", False
            if driver.exit_queue and driver.exit_queue["junction_exit_s"] >= join:
                driver.exit_queue = None
        if self.exit_queue and self.exit_queue["junction_exit_s"] >= join:
            self.exit_queue = None
        self._replace_future_crossings(tail, join)
        self.extend_route_horizon()
        self.refresh()
        self.update_conflicts()
        self.route_replans += 1
        event.update(status="applied", join_station_m=join, old_length_m=previous.length_m,
                     new_length_m=plan.length_m, old_edges=list(previous.edge_ids), new_edges=list(plan.edge_ids),
                     retained_vehicle_ids=[driver.uid for driver in self.population.active])
        self.closure_events.append(event)
        return event

    def _automatic_closure(self):
        temporary = self.temporary_closures > 0
        completed = self.temporary_closures_applied if temporary else self.route_replans
        requested = self.temporary_closures if temporary else self.road_closures
        if completed >= requested or self.station < self._next_closure_s:
            return
        protected = self.protected_route_end()
        candidates = dict.fromkeys(self.net.getLane(lane).getEdge().getID()
                                   for start, _, lane, _ in self.plan.lane_spans
                                   if protected < start < protected + CLOSURE_SEARCH_M)
        for edge in candidates:
            try:
                self._prepare_closure(edge)
            except ValueError:
                continue
            if temporary:
                event = self.close_road(edge, reopen_after_s=self.closure_duration_s)
                if event["status"] == "rejected":
                    continue
                self.temporary_closures_applied += 1
                if self.closure_update is not None:
                    after, remaining = self.closure_update
                    self._pending_closure_updates[edge] = self.elapsed + after, remaining
            else:
                self.request_road_closure(edge)
            self._next_closure_s = self.station + CLOSURE_SPACING_M
            return
        self._next_closure_s = self.station + CLOSURE_RETRY_M

    def _step_simulator(self, actions):
        previous_closure = (closure_boundary(self.net, self.population.geometry(self.plan), self.station,
                                            self.vehicle, self.closed_edges) if self.closed_edges else None)
        self.closure_queue_state = previous_closure
        result = super()._step_simulator(actions)
        if previous_closure is not None:
            front = city.front_station(self, self.vehicle, self.station)
            self.closure_stop_violation |= previous_closure["front_s"] < previous_closure["stop_s"] <= front
            self.closed_road_violation |= previous_closure["front_s"] < previous_closure["road_entry_s"] <= front
            waiting = self.waiting_in_closed_queue(previous_closure)
            self.road_closure_wait_s += route.DRIVE_DT_S * waiting
            edge = previous_closure["edge"]
            self.road_closure_wait_by_edge[edge] = self.road_closure_wait_by_edge.get(edge, 0.) + route.DRIVE_DT_S * waiting
            self.waited_for_road_closure |= waiting
        if self.closure_stop_violation or self.closed_road_violation:
            self.step_info.update(failed=True, arrived=False, reward=traffic.FAILURE_REWARD)
        if not self.step_info.get("failed") and not self.step_info.get("arrived"):
            for edge, (due, remaining) in list(self._pending_closure_updates.items()):
                if self.elapsed + 1e-6 >= due:
                    self._pending_closure_updates.pop(edge, None)
                    self.update_road_reopening(edge, reopen_after_s=remaining)
            for edge, deadline in list(self._closure_reopen_times.items()):
                if self.elapsed >= deadline:
                    self.reopen_road(edge)
            if (self._destination_closure_edge in self.closed_edges and
                    self.road_closure_wait_by_edge.get(self._destination_closure_edge, 0.) + 1e-6 >= self.destination_closure_wait_s):
                self.reopen_road(self._destination_closure_edge)
            self._automatic_closure()
        self.resumed_after_road_closure |= (self.waited_for_road_closure and self.road_reopenings > 0 and
                                           self.road_closure_state is None and self.vehicle.speed >= 1)
        self.step_info.update(route_replans=self.route_replans, closed_edges=sorted(self.closed_edges),
                              closure_schedule_updates=self.closure_schedule_updates,
                              temporary_closures_applied=self.temporary_closures_applied,
                              route_length_m=self.length, remaining_m=self.length - self.station,
                              closure_stop_violation=self.closure_stop_violation,
                              closed_road_violation=self.closed_road_violation,
                              road_closure_wait_s=self.road_closure_wait_s, road_reopenings=self.road_reopenings,
                              road_closure_wait_by_edge=dict(self.road_closure_wait_by_edge),
                              waited_for_road_closure=self.waited_for_road_closure,
                              resumed_after_road_closure=self.resumed_after_road_closure)
        return result


def crossing_target(env):
    state = env.conflict_state
    if state and state["unsafe"] and state["distance"] > CROSS_ENTRY_TOLERANCE_M:
        speed = math.sqrt(2 * city.CONFLICT_BRAKING_MPS2 * max(0., state["distance"] - city.CONFLICT_STOP_BUFFER_M))
        command = CROSS_TARGET_GAIN * (speed - env.vehicle.speed)
        if state["distance"] <= city.CONFLICT_STOP_BUFFER_M + 0.4:
            command = min(command, city.CONFLICT_HOLD_THROTTLE)
        return float(np.clip(command, -1, 1))
    return 1.0


def collect_data(env, model, rng, steps, corrections=False):
    states, targets = [], []
    finished = True
    for i in range(steps):
        if finished:
            obs, _ = env.reset(seed=int(rng.integers(*TRAIN_SEEDS)))
        target = env.teacher_action()
        states.append(obs.copy())
        targets.append(crossing_target(env))
        action, _ = model.predict(obs, deterministic=True)
        if not corrections:
            action[1] = np.clip(target[1] + rng.normal(0, ACTION_NOISE), -1, 1)
        next_obs, reward, ended, truncated, info = env.step(action)
        finished = ended or truncated
        info["TimeLimit.truncated"] = truncated and not ended
        model.replay_buffer.add(obs[None], next_obs[None], action[None], np.array([reward]),
                                np.array([finished]), [info])
        obs = next_obs
        if (i + 1) % 5000 == 0:
            print(f"Collected {i + 1}/{steps} transitions on {len(env.route_history)} random routes.", flush=True)
    return np.stack(states), np.asarray(targets, dtype=np.float32)


def loss_function(actor, states, targets, rng):
    groups = []
    present = states[:, 18] > 0.5
    for mask in (present, present & (targets < -0.2),
                 present & (states[:, 19] < 0), present & (targets > 0.25)):
        if mask.any():
            groups.append(np.flatnonzero(mask))
    if not groups:
        raise ValueError("Training did not encounter traffic.")
    inputs, labels = torch.from_numpy(states), torch.from_numpy(targets)

    def loss():
        indices = np.concatenate([rng.choice(pool, BATCH_SIZE // len(groups)) for pool in groups])
        batch, target = inputs[indices], labels[indices]
        predicted = actor.mu.cross_pedal(batch[:, city.CROSS_INPUTS]).tanh().flatten()
        return torch.nn.functional.mse_loss(predicted, target)

    return loss


def train_dense(env, checkpoint, steps):
    env.training = True
    env.seed_rng = np.random.default_rng(TRAIN_SEED + 1)
    model = SAC.load(checkpoint, env=env, device="cpu", seed=TRAIN_SEED)
    if model.observation_space.shape != (24,) or not isinstance(model.actor.mu, city.CityControls):
        raise ValueError("Use a 24-input city-traffic checkpoint.")
    actor = model.actor
    actor.requires_grad_(False)
    actor.mu.cross_pedal.requires_grad_(True)
    trainable = [p for p in actor.parameters() if p.requires_grad]
    rng = np.random.default_rng(TRAIN_SEED)
    states, targets = collect_data(env, model, rng, DEMO_STEPS)
    clone = torch.optim.Adam(trainable, lr=CLONE_LR)
    for iteration, updates in enumerate((CLONE_UPDATES, CORRECTION_UPDATES)):
        if iteration:
            extra, labels = collect_data(env, model, rng, CORRECTION_STEPS, corrections=True)
            states, targets = np.vstack((states, extra)), np.concatenate((targets, labels))
        loss = loss_function(actor, states, targets, rng)
        for _ in range(updates):
            clone.zero_grad()
            loss().backward()
            clone.step()
        print(f"Imitation round {iteration + 1}: {len(states)} samples, {updates} updates.", flush=True)

    def anchor(optimizer, args, kwargs):
        for group in optimizer.param_groups:
            group["lr"] = ACTOR_LR
        with torch.enable_grad():
            (ANCHOR_WEIGHT * loss()).backward()

    old_steps, old_updates = model.num_timesteps, model._n_updates
    model.get_env().seed(int(rng.integers(*TRAIN_SEEDS)))
    hook = actor.optimizer.register_step_pre_hook(anchor)
    try:
        model.learn(total_timesteps=steps, reset_num_timesteps=False)
    finally:
        hook.remove()
    print(f"SAC steps {old_steps} -> {model.num_timesteps}, updates {old_updates} -> {model._n_updates}.", flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--model", type=Path, default=MODEL_FILE)
    parser.add_argument("--density", choices=("moderate", "dense"), default="dense")
    parser.add_argument("--crossing-flows", choices=CROSSING_FLOWS, default=DEFAULT_CROSSING_FLOWS,
                        help="Use one crossing approach or two compatible opposing approaches per junction.")
    parser.add_argument("--exit-queue", action=argparse.BooleanOptionalAction, default=True,
                        help="Add at most one stopped exit queue per trip when a junction is clear.")
    parser.add_argument("--road-closures", type=int, default=0, metavar="COUNT",
                        help="Introduce up to COUNT future road closures and reroute without resetting traffic.")
    parser.add_argument("--temporary-closures", type=int, default=0, metavar="COUNT",
                        help="Introduce timed road closures and compare waiting with a detour.")
    parser.add_argument("--closure-duration", type=float, default=DEFAULT_CLOSURE_DURATION_S, metavar="SECONDS",
                        help="How long each automatic temporary closure remains active.")
    parser.add_argument("--closure-update", type=float, nargs=2, metavar=("AFTER_SECONDS", "REMAINING_SECONDS"),
                        help="Revise each temporary closure once after this delay, then reconsider its detour.")
    parser.add_argument("--destination-closure", type=float, default=0, metavar="WAIT_SECONDS",
                        help="Close the destination road and reopen after the ego waits this long in its queue.")
    parser.add_argument("--train-from", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=ONLINE_STEPS)
    parser.add_argument("--random", action="store_true", help="Sample a new connected start and destination for each trip.")
    parser.add_argument("--route-length", type=float, nargs=2, default=ROUTE_LENGTH_M, metavar=("MIN_M", "MAX_M"),
                        help="Length range for random training and evaluation routes.")
    parser.add_argument("--turn-penalty", type=float, default=route.TURN_PENALTY_M, metavar="METRES",
                        help="Extra planning cost per turn. Use 0 for the shortest distance.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pick", action="store_true")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--from-xy", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--to-xy", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    endpoints = any(x is not None for x in (args.start, args.end, args.from_xy, args.to_xy))
    if bool(args.train_from) != bool(args.output):
        parser.error("Use --train-from and --output together.")
    if args.steps < 1 or args.episodes < 1 or not 0 <= args.seed <= 2**31 - 1 - args.episodes:
        parser.error("Choose positive steps/episodes and seeds within the simulator range.")
    if args.road_closures < 0:
        parser.error("Road closures must be a nonnegative integer.")
    if args.temporary_closures < 0 or args.temporary_closures and args.road_closures:
        parser.error("Choose a nonnegative count of permanent or temporary automatic closures.")
    if not math.isfinite(args.closure_duration) or args.closure_duration <= 0:
        parser.error("Closure duration must be finite and positive.")
    if args.closure_update is not None and (not args.temporary_closures or
            not all(math.isfinite(value) for value in args.closure_update) or
            not 0 < args.closure_update[0] < args.closure_duration or args.closure_update[1] < 0):
        parser.error("Closure updates need temporary closures, 0 < update time < duration, and nonnegative remaining time.")
    if not math.isfinite(args.destination_closure) or args.destination_closure < 0:
        parser.error("Destination closure wait must be finite and nonnegative.")
    if not all(math.isfinite(x) for x in args.route_length) or not 0 < args.route_length[0] <= args.route_length[1]:
        parser.error("Choose finite, positive, increasing route length bounds.")
    if not math.isfinite(args.turn_penalty) or args.turn_penalty < 0:
        parser.error("Choose a finite, nonnegative turn penalty.")
    if (args.random or args.pick or args.train_from) and endpoints:
        parser.error("Choose endpoints or an automatic route selection mode.")
    if args.pick and args.random or args.start and args.from_xy or args.end and args.to_xy:
        parser.error("Choose one input method per endpoint.")
    if args.train_from and (args.render or args.pick):
        parser.error("Training automatically samples random routes.")
    if args.episodes > 1 and not args.random:
        parser.error("Use --random for multiple trips.")
    if not args.map.is_file():
        parser.error(f"Map file does not exist: {args.map}")
    torch.set_num_threads(1)
    env = DenseTrafficEnv(args.map, density=args.density, random_routes=bool(args.train_from or args.random),
                          render=args.render, length_range=args.route_length, turn_penalty_m=args.turn_penalty,
                          crossing_flows=args.crossing_flows, exit_queue=args.exit_queue, road_closures=args.road_closures,
                          destination_closure_wait_s=args.destination_closure,
                          temporary_closures=args.temporary_closures, closure_duration_s=args.closure_duration,
                          closure_update=args.closure_update)
    try:
        if args.train_from:
            model = train_dense(env, args.train_from, args.steps)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            model.save(args.output)
            print(f"Saved {args.output}. Used {len(env.route_history)} random route episodes.")
            return 0
        if not args.random:
            if args.pick or not endpoints:
                plan = route.select_on_map(env.net, turn_penalty_m=args.turn_penalty)
                if plan is None:
                    return 0
            else:
                def endpoint(name, xy):
                    if name is not None:
                        return name, None
                    if xy is None:
                        parser.error("Supply both endpoints or use --pick.")
                    lane, offset, _ = route.snap_point(env.net, *xy)
                    return lane, offset

                try:
                    start, low = endpoint(args.start, args.from_xy)
                    end, high = endpoint(args.end, args.to_xy)
                    plan = route.plan_route(env.net, start, end, start_offset=low, end_offset=high,
                                            turn_penalty_m=args.turn_penalty)
                except ValueError as exc:
                    parser.error(str(exc))
            env.set_route(plan)
        model = SAC.load(args.model, device="cpu")
        passed = 0
        for seed in range(args.seed, args.seed + args.episodes):
            obs, _ = env.reset(seed=seed)
            print(f"Seed {seed}: {env.plan.lane_ids[0]} -> {env.plan.lane_ids[-1]}, {env.plan.length_m:.0f} m", flush=True)
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, ended, truncated, info = env.step(action)
                if args.render:
                    env.render(text={"Remaining": f"{info['remaining_m']:.0f} m",
                                     "Speed": f"{env.vehicle.speed_km_h:.1f} km/h",
                                     "Other cars": str(len(env.population.active))})
                if ended or truncated:
                    break
            failures = [key for key in ("collision", "yield_violation", "out_of_lane", "wrong_way", "had_overspeed", "red_violation",
                                         "yellow_violation", "following_violation", "headway_violation",
                                         "blocked_entry_violation", "npc_blocked_entry_violation",
                                         "closure_stop_violation", "closed_road_violation",
                                         "npc_closure_stop_violation", "npc_closed_road_violation",
                                         "npc_collision", "npc_red_violation", "npc_yellow_violation", "npc_out_of_lane")
                        if info.get(key)]
            if truncated:
                failures.append("timeout")
            success = bool(info["arrived"] and not failures)
            passed += int(success)
            print(f"{'Arrived' if success else 'Failed'}: goal error {info['endpoint_distance_m']:.2f} m, "
                  f"peak traffic {info['peak_active']}, crossings {info['cross_passages']}, failures {failures}", flush=True)
            if args.road_closures:
                print(f"Reroutes: {env.route_replans}/{args.road_closures}; closed roads: {sorted(env.closed_edges)}", flush=True)
            if args.temporary_closures:
                print(f"Temporary closures: {env.temporary_closures_applied}/{args.temporary_closures}; "
                      f"reroutes: {env.route_replans}; reopened: {env.road_reopenings}", flush=True)
            if args.closure_update is not None:
                print(f"Reopening schedule updates: {env.closure_schedule_updates}", flush=True)
            if args.destination_closure:
                print(f"Closure queue wait: {env.road_closure_wait_s:.1f} s; reopened: {env.road_reopenings}; "
                      f"resumed: {env.resumed_after_road_closure}", flush=True)
        print(f"Completed {passed}/{args.episodes} trips.")
        return 0 if passed == args.episodes else 1
    finally:
        env.close()


if __name__ == "__main__":
    from train_sac_dense_traffic import main as run
    raise SystemExit(run())
