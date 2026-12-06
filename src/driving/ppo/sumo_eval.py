"""Evaluate the frozen project PPO controllers on explicit SUMO routes."""

import argparse
from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

from driving import paths
from driving.ppo import sumo_steering as corner

PROJECT = paths.PROJECT_DIR
MAP_DIR = PROJECT
OUTPUT = paths.RESULTS_DIR / 'ppo_sumo_evaluation'
STEERING_MODEL = paths.MODELS_DIR / 'ppo_sumo_steering.zip'
SEEDS = (98001, 98002, 98003)
PROFILES = ('none', 'mixed')
DT = 0.1
GOAL_MARGIN_M = 5.0
MIN_TIMEOUT_S = 180.0
MAX_TIMEOUT_S = 900.0
TRACE_INTERVAL = 10
TAIL_STEPS = 60
STOP_KMH = 1.0
RESTART_KMH = 2.0
HOLD_S = 0.5

import numpy as np
import torch
from stable_baselines3 import PPO
from metadrive.envs import BaseEnv
from metadrive.manager.traffic_manager import TrafficMode
from driving import sumo
from driving.ppo import traffic_speed as ppo
from driving.sac import dense_traffic as dense
from driving.sac import route
from driving.sac.geometry import vehicle_corners, rectangle_clearance


DEFAULT_FIXTURES = [
    {'case_id': 'small_A', 'map': 'sumo_small.net.xml', 'start': 'east_in_0', 'end': 'west_out_0', 'start_offset': 15, 'end_offset': 40},
    {'case_id': 'small_B', 'map': 'sumo_small.net.xml', 'start': 'east_in_0', 'end': 'south_out_0', 'start_offset': 15, 'end_offset': 40},
    {'case_id': 'signal_A', 'map': 'sumo_signal.net.xml', 'start': 'east_in_0', 'end': 'west_out_0', 'start_offset': 15, 'end_offset': 40},
    {'case_id': 'signal_B', 'map': 'sumo_signal.net.xml', 'start': 'east_in_0', 'end': 'north_out_0', 'start_offset': 15, 'end_offset': 40},
    {'case_id': 'region_A', 'map': 'sumo_region.net.xml', 'start': 'A1B1_0', 'end': 'F3F4_0', 'start_offset': 10, 'end_offset': 40},
    {'case_id': 'region_B', 'map': 'sumo_region.net.xml', 'start': 'F4F3_0', 'end': 'B1A1_0', 'start_offset': 10, 'end_offset': 40},
    {'case_id': 'dense_test_A', 'map': 'sumo_dense_test.net.xml', 'start': 'A3B3_0', 'end': 'F5F6_0', 'start_offset': 10, 'end_offset': 40},
    {'case_id': 'dense_test_B', 'map': 'sumo_dense_test.net.xml', 'start': 'F6F5_0', 'end': 'B3A3_0', 'start_offset': 10, 'end_offset': 40},
    {'case_id': 'complex_curves_A', 'map': 'sumo_complex_curves.net.xml', 'start': 'J0_2__J1_2_0', 'end': 'J3_2__J3_3_0', 'start_offset': 10, 'end_offset': 40},
    {'case_id': 'complex_curves_B', 'map': 'sumo_complex_curves.net.xml', 'start': 'J6_3__J6_2_0', 'end': 'J5_0__J5_1_0', 'start_offset': 10, 'end_offset': 40},
    {'case_id': 'complex_curves_wide_corner_A', 'map': 'sumo_complex_curves_wide_corner.net.xml', 'start': 'J0_2__J1_2_0', 'end': 'J3_2__J3_3_0', 'start_offset': 10, 'end_offset': 40},
    {'case_id': 'complex_curves_wide_corner_B', 'map': 'sumo_complex_curves_wide_corner.net.xml', 'start': 'J6_3__J6_2_0', 'end': 'J5_0__J5_1_0', 'start_offset': 10, 'end_offset': 40},
    {'case_id': 'large_complex_A', 'map': 'sumo_large_complex.net.xml', 'start': 'L0_1__L1_1_0', 'end': 'L2_2__L3_2_0', 'start_offset': 20, 'end_offset': 40},
    {'case_id': 'large_complex_B', 'map': 'sumo_large_complex.net.xml', 'start': 'L3_2__L2_2_0', 'end': 'L1_1__L0_1_0', 'start_offset': 20, 'end_offset': 40},
    {'case_id': 'large_grid_A', 'map': 'sumo_large_grid.net.xml', 'start': 'AA1AB1_0', 'end': 'AE3AE4_0', 'start_offset': 20, 'end_offset': 60},
    {'case_id': 'large_grid_B', 'map': 'sumo_large_grid.net.xml', 'start': 'AE4AE3_0', 'end': 'AB1AA1_0', 'start_offset': 20, 'end_offset': 60},
]


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if hasattr(value, 'tolist'):
        return clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PhysicalEnv(dense.DenseTrafficEnv):
    def __init__(self, path, profile):
        super().__init__(path, traffic=profile, density='moderate')
        xmin, ymin, xmax, ymax = self.net.getBoundary()
        self.map_translation = (-(xmin+xmax)/2, -(ymin+ymax)/2)
        self.net.move(*self.map_translation)
        self.config['decision_repeat'] = 5
        self.config['physics_world_step_size'] = 0.02
        self.config['vehicle_config']['enable_reverse'] = False
        self.config['vehicle_config']['max_speed_km_h'] = 40.0
        self.config['vehicle_config']['lidar']['num_lasers'] = 0

    def reset_lights(self, rng):
        if self.sumo_running:
            sumo.libsumo.close()
            self.sumo_running = False
        super().reset_lights(rng)

    def _step_simulator(self, actions):
        self.population.before_step()
        result = BaseEnv._step_simulator(self, actions)
        if self.sumo_running:
            sumo.libsumo.simulationStep()
        self.elapsed += DT
        self.population.after_step()
        self.refresh()
        self.update_conflicts()
        self.step_info = {}
        return result


class Centerline:
    def __init__(self, env):
        self.env, self.length = env, env.length

    def position(self, longitude, lateral=0.0):
        env = self.env
        s = np.clip(longitude, 0.0, env.length)
        i = env.segment(s)
        direction = env.directions[i]
        return env.points[i] + direction * (s - env.stations[i]) + lateral * np.array([-direction[1], direction[0]])

    def heading_theta_at(self, longitude):
        direction = self.env.directions[self.env.segment(longitude)]
        return float(np.arctan2(direction[1], direction[0]))


class TrafficView:
    mode = TrafficMode.Respawn

    def __init__(self, physical):
        self.physical = physical

    @property
    def vehicles(self):
        return [driver.vehicle for driver in self.physical.population.active]

    @property
    def traffic_vehicles(self):
        return self.vehicles


def junctions_for(env):
    plan, points = env.plan, env.points
    result, inside = [], False
    for lane_id in plan.lane_ids:
        lane = env.net.getLane(lane_id)
        internal = lane_id.startswith(':')
        if internal:
            shape = np.asarray(lane.getShape())
            first = int(np.argmin(np.linalg.norm(points - shape[0], axis=1)))
            last = int(np.argmin(np.linalg.norm(points - shape[-1], axis=1)))
            start_s, end_s = float(env.stations[first]), float(env.stations[last])
            if not inside:
                tls = min(plan.signals, key=lambda item: abs(item[0] - start_s), default=None)
                tls = tls if tls is not None and abs(tls[0] - start_s) < 3.0 else None
                result.append(dict(stop_s=tls[0] if tls else start_s, exit_s=end_s,
                                   tls=tls[1:] if tls else None, lanes=[lane_id]))
            else:
                result[-1]['exit_s'] = max(result[-1]['exit_s'], end_s)
                result[-1]['lanes'].append(lane_id)
        inside = internal
    for item in result:
        assert item['exit_s'] > item['stop_s'], item
    return result


class SumoSimulation:
    def __init__(self, physical, plan):
        self.physical, self.plan = physical, plan
        self.dt = DT
        self.env = SimpleNamespace(engine=SimpleNamespace(traffic_manager=TrafficView(physical)))
        self.map_seed = None

    def reset(self, *, seed=None):
        env = self.physical
        env.set_route(self.plan)
        env.reset(seed=seed)
        actual_net = env.engine.map_manager.graph.sumo_net
        errors = [np.max(np.abs(np.asarray(env.net.getLane(lane_id).getShape()) -
                               np.asarray(actual_net.getLane(lane_id).getShape())))
                  for lane_id in self.plan.lane_ids]
        self.coordinate_error_m = float(max(errors))
        assert self.coordinate_error_m < 1e-6, self.coordinate_error_m
        self.env.vehicle = env.vehicle
        self.scenario_seed, self.steps = seed, 0
        self.lanes = [Centerline(env)]
        self.offsets = np.array([0.0, env.length])
        self.goal_s = env.length - GOAL_MARGIN_M
        self.start_s = env.station
        self.route_length = self.goal_s - self.start_s
        self.junctions = junctions_for(env)
        self.max_steps = round(min(MAX_TIMEOUT_S, max(MIN_TIMEOUT_S,
            self.route_length / 2.0 + 60 * len(self.junctions))) / DT)
        env.config['horizon'] = self.max_steps + 1
        self.signal_index = 0
        self.entry_seconds = self.exit_seconds = None
        self.last_action = np.zeros(2)
        self.crossings = []
        self.violations = dict(collision=False, red=False, off_road=False, wrong_way=False)
        self._position()
        self._activate()
        corner.prepare(env)
        return None, {}

    def _position(self):
        env = self.physical
        env.station, env.lateral, env.segment_idx = env.project(env.vehicle.position, env.station)
        self.direction = env.directions[env.segment_idx]
        self.side = np.array([-self.direction[1], self.direction[0]])
        return float(env.station), float(env.lateral)

    def _footprint(self):
        v = self.env.vehicle
        a, b = abs(v.heading @ self.direction), abs(v.heading @ self.side)
        return (v.LENGTH * a + v.WIDTH * b) / 2, (v.WIDTH * a + v.LENGTH * b) / 2

    def _activate(self):
        self.entry_seconds = self.exit_seconds = None
        if self.signal_index < len(self.junctions):
            item = self.junctions[self.signal_index]
            self.stop_s, self.exit_s = item['stop_s'], item['exit_s']
        else:
            self.stop_s = self.exit_s = -70.0
            self.entry_seconds = self.exit_seconds = self.steps * DT

    def stop_distance(self):
        return self.stop_s - self._position()[0] - self._footprint()[0]

    def signal_state(self):
        if self.signal_index >= len(self.junctions):
            return 'green', 8.0
        tls = self.junctions[self.signal_index]['tls']
        if tls is None:
            return 'green', 8.0
        state = sumo.light_state(*tls)
        remaining = sumo.libsumo.trafficlight.getNextSwitch(tls[0]) - sumo.libsumo.simulation.getTime()
        color = 'red' if state in ('r', 'u') else 'yellow' if state == 'y' else 'green'
        return color, max(0.0, remaining)

    def step(self, action):
        env, v = self.physical, self.env.vehicle
        color, _ = self.signal_state()
        before = self.stop_distance()
        self.last_action = np.asarray(action)
        env.step(self.last_action)
        self.steps += 1
        position, lateral = self._position()
        crossed = self.entry_seconds is None and before >= 0 > self.stop_distance()
        red = crossed and color == 'red'
        if crossed:
            self.entry_seconds = self.steps * DT
            self.crossings.append(dict(junction=self.signal_index, color=color, seconds=self.entry_seconds,
                                       speed_kmh=float(v.speed_km_h), tls=self.junctions[self.signal_index]['tls']))
        collision = any(bool(getattr(v, key)) for key in ('crash_vehicle','crash_object','crash_human','crash_sidewalk','crash_building'))
        clearance = math.inf
        for driver in env.population.active:
            if np.linalg.norm(v.position - driver.vehicle.position) < 10.0:
                clearance = min(clearance, rectangle_clearance(v, driver.vehicle))
        collision |= clearance <= 0.0
        width = self.plan.segment_widths[env.segment_idx]
        excess = max(abs(lat) - self.plan.segment_widths[i] / 2
                     for _, lat, i in (env.project(corner, env.station) for corner in vehicle_corners(v)))
        off_road = excess > ppo.road.LANE_EDGE_TOLERANCE_M
        wrong_way = float(v.heading @ self.direction) <= 0
        self.violations = {key: self.violations[key] or bool(value) for key, value in
                           dict(collision=collision, red=red, off_road=off_road, wrong_way=wrong_way).items()}
        failure = any(self.violations.values())
        success = position >= self.goal_s and not failure
        timeout = self.steps >= self.max_steps and not (success or failure)
        reason = next((key for key, value in self.violations.items() if value),
                      'success' if success else 'timeout' if timeout else 'running')
        if self.entry_seconds is not None and position - self._footprint()[0] >= self.exit_s and self.signal_index < len(self.junctions):
            self.signal_index += 1
            self._activate()
        return None, 0.0, bool(success or failure or timeout), False, dict(
            is_success=bool(success), outcome=reason, seconds=self.steps * DT,
            route_completion=float(np.clip((position-self.start_s)/self.route_length, 0, 1)),
            collision=self.violations['collision'], red_light_violation=self.violations['red'],
            out_of_road=self.violations['off_road'], wrong_way=self.violations['wrong_way'],
            timeout=timeout, boundary_excess_m=float(excess), clearance_m=clearance,
            signal_during_step=color, lane_width_m=float(width), speed_limit_mps=float(env.speed_limit))

    def close(self):
        self.physical.close()


def state(controller):
    sim, v = controller.sim, controller.sim.env.vehicle
    s, lat = sim._position()
    color, remaining = sim.signal_state()
    return clean(dict(t=sim.steps * DT, s=s, xy=v.position, speed_kmh=v.speed_km_h,
        target_kmh=controller.target * 3.6, lateral_m=lat, signal=color, phase_s=remaining,
        stop_gap_m=sim.stop_distance(), signal_index=sim.signal_index,
        lead_gap_m=controller.lead_gap, conflict_gap_m=controller.conflict_gap,
        action=sim.last_action, total_reward=controller.episode_reward))


def run_episode(controller, policy, fixture, seed, profile):
    observation, _ = controller.reset(seed=seed)
    sim, physical = controller.sim, controller.sim.physical
    tail, sampled, releases = deque(maxlen=TAIL_STEPS), [], []
    stopped_ticks, pending = 0, None
    total_speed, stopped_s, squared_error, max_lateral = 0.0, 0.0, 0.0, 0.0
    component_totals = Counter()
    tail.append(state(controller))
    start = time.perf_counter()
    while True:
        index, color = sim.signal_index, sim.signal_state()[0]
        old_s, old_speed, target, old_pedal = sim._position()[0], controller.speed, controller.target, controller.last_pedal
        action = policy.predict(observation, deterministic=True)[0]
        observation, reward, done, truncated, info = controller.step(action)
        speed = controller.speed
        desired = np.clip(ppo.SPEED_ERROR_GAIN * (target-old_speed), -ppo.TARGET_BRAKING_MPS2, ppo.TARGET_ACCEL_MPS2)
        components = dict(speed_tracking=-DT*ppo.TRACKING_COST*(speed-target)**2,
            acceleration=-DT*ppo.ACCEL_COST*controller.acceleration**2,
            acceleration_tracking=-DT*ppo.ACCEL_TRACKING_COST*(controller.acceleration-desired)**2,
            pedal_change=-ppo.ACTION_CHANGE_COST*(controller.last_pedal-old_pedal)**2,
            progress=ppo.PROGRESS_REWARD*(sim._position()[0]-old_s),
            terminal=(ppo.SUCCESS_REWARD if info['is_success'] else -ppo.FAILURE_COST) if done else 0.0)
        assert abs(sum(components.values()) - reward) < 1e-6
        component_totals.update(components)
        record = state(controller)
        tail.append(record)
        if sim.steps % TRACE_INTERVAL == 0 or done:
            sampled.append(record)
        total_speed += physical.vehicle.speed_km_h
        stopped_s += DT * (physical.vehicle.speed_km_h <= STOP_KMH)
        squared_error += (speed-target)**2
        max_lateral = max(max_lateral, abs(physical.lateral))
        if index != sim.signal_index:
            stopped_ticks, pending = 0, None
        elif color == 'red':
            stopped = sim.entry_seconds is None and sim.stop_distance() >= 0 and physical.vehicle.speed_km_h <= STOP_KMH
            stopped_ticks = stopped_ticks + 1 if stopped else 0
            if sim.signal_state()[0] == 'green' and stopped_ticks * DT >= HOLD_S:
                pending = dict(junction=index, green_s=sim.steps*DT, restart_s=None)
                releases.append(pending)
        else:
            stopped_ticks = 0
        if pending is not None and color == 'green' and speed*3.6 >= RESTART_KMH:
            pending['restart_s'] = sim.steps*DT - pending['green_s']
            pending = None
        if sim.signal_state()[0] != 'green':
            pending = None
        if sim.steps % 2000 == 0:
            print('PROGRESS', fixture['case_id'], profile, seed, sim.steps, round(info['route_completion'],3), flush=True)
        if done or truncated:
            break
    return clean(dict(case_id=fixture['case_id'], map=fixture['map'], start=fixture['start'], end=fixture['end'],
        seed=seed, traffic=profile, route_length_m=sim.route_length, junctions=sim.junctions,
        map_translation=physical.map_translation, coordinate_error_m=sim.coordinate_error_m,
        steps=sim.steps, info=info, mean_speed_kmh=total_speed/sim.steps, stopped_s=stopped_s,
        tracking_rmse_mps=math.sqrt(squared_error/sim.steps), max_lateral_m=max_lateral,
        peak_braking_mps2=controller.peak_braking, min_detected_lead_gap_m=controller.min_gap,
        crossings=sim.crossings, releases=releases, reward=controller.episode_reward,
        reward_components=dict(component_totals), traffic_metrics=physical.population.metrics,
        sampled=sampled, terminal_trace=list(tail), wall_s=time.perf_counter()-start,
        terminal_corners=list(vehicle_corners(physical.vehicle)),
        planned_turns=[r['lane'] for r in physical.ppo_references],
        turn_planning=[dict(lane=r['lane'], success=r['success'], states=r['nodes'])
                       for r in physical._ppo_reference_cache.values()]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixtures', type=Path)
    parser.add_argument('--map-dir', type=Path, default=MAP_DIR)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--model', type=Path, default=STEERING_MODEL)
    parser.add_argument('--maps', nargs='*')
    parser.add_argument('--seeds', type=int, nargs='*', default=list(SEEDS))
    parser.add_argument('--profiles', nargs='*', default=list(PROFILES))
    parser.add_argument('--limit-routes', type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    route.DRIVE_DT_S = DT
    route.SPAWN_SPEED_MPS = (0.0, 20.0/3.6)
    route.MAX_SPAWN_LATERAL_M = 0.0
    model_paths = [ppo.MODEL, args.model]
    hashes = {p.name:digest(p) for p in model_paths}
    source_hashes = {str(p.relative_to(PROJECT)):digest(p) for p in (
        PROJECT/'src/driving/ppo/traffic_speed.py', PROJECT/'src/driving/ppo/route_steering.py',
        PROJECT/'src/driving/sac/route.py', PROJECT/'src/driving/sac/route_planner.py',
        PROJECT/'src/driving/sac/city_traffic.py', PROJECT/'src/driving/sac/dense_traffic.py',
        PROJECT/'src/driving/ppo/sumo_steering.py', PROJECT/'src/driving/ppo/turn_reference.py')}
    policy = PPO.load(ppo.MODEL, device='cpu')
    turn = PPO.load(args.model, device='cpu')
    assert policy.observation_space.shape == (10,) and turn.observation_space.shape == (11,)
    fixtures = json.loads(args.fixtures.read_text())['fixtures'] if args.fixtures else DEFAULT_FIXTURES
    maps = list(dict.fromkeys(f['map'] for f in fixtures))
    args.output.mkdir(parents=True, exist_ok=True)
    for name in maps:
        if args.maps and name not in args.maps:
            continue
        selected = [f for f in fixtures if f['map'] == name]
        if args.limit_routes:
            selected = selected[:args.limit_routes]
        target = args.output / (name.replace('.net.xml', '') + '.json')
        report = dict(status='running', model_sha256=hashes, source_sha256=source_hashes, map_sha256=digest(args.map_dir/name),
            map=name, dt_s=DT, seeds=args.seeds, profiles=args.profiles, rows=[], errors=[],
            density_settings=dense.DENSITY_SETTINGS['moderate'], entry_point_sha256=digest(__file__))
        physical = None
        try:
            physical = PhysicalEnv(args.map_dir/name, 'none')
            for fixture in selected:
                plan = route.plan_route(physical.net, fixture['start'], fixture['end'],
                    start_offset=fixture.get('start_offset'), end_offset=fixture.get('end_offset'))
                sim = SumoSimulation(physical, plan)
                controller = ppo.TrafficEnv(turn, simulation=sim,
                    steering_observer=corner.observe, speed_limiter=corner.curve_speed)
                for profile in args.profiles:
                    physical.traffic = profile
                    for seed in args.seeds:
                        row = run_episode(controller, policy, fixture, seed, profile)
                        report['rows'].append(row)
                        target.write_text(json.dumps(clean(report), indent=2, allow_nan=False), encoding='utf-8')
                        print('RESULT',fixture['case_id'],profile,seed,row['info']['outcome'],
                            round(row['info']['route_completion'],3),round(row['info']['seconds'],1), flush=True)
            report['status'] = 'complete'
        except Exception as error:
            import traceback
            report['errors'].append(dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
            report['status'] = 'error'
            print('ERROR',name,traceback.format_exc(),flush=True)
        finally:
            if physical is not None:
                physical.close()
        assert hashes == {p.name:digest(p) for p in model_paths}
        assert source_hashes == {name:digest(PROJECT/name) for name in source_hashes}
        report['weights_changed'] = False
        target.write_text(json.dumps(clean(report), indent=2, allow_nan=False), encoding='utf-8')
    print('COMPLETE',flush=True)


if __name__ == '__main__':
    main()
