"""Evaluate frozen PPO policies on curved and connected roads."""

from collections import Counter, deque
from copy import deepcopy
import hashlib
import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
from metadrive.type import MetaDriveType

from driving import paths
from driving.ppo import intersection as road
from driving.ppo import stop_restart as sr

# Evaluation
LAYOUTS = ('C', 'SCS', 'XCX')
MAP_SEEDS = (0, 1, 2)
SCENARIO_SEEDS = tuple(range(80000, 80005))
CONTROL_SEEDS = (2162, 30024, 30058, 50096, 30010)
EPISODE_SECONDS = 180.0
REPORT = paths.RESULTS_DIR / 'ppo_complex_maps_20261206.json'
POSITION_TOLERANCE_M = 0.001
PARITY_TOLERANCE = 0.0001


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RouteMapEnv(road.SignalIntersectionEnv):
    def __init__(self, layout, map_seed, control=False, map_count=1):
        self.route_ready = False
        self.map_seed = map_seed
        self.control = control
        config = road.environment_config(False)
        config['map_config']['config'] = layout
        config['start_seed'] = map_seed
        config['num_scenarios'] = map_count
        if not control:
            config['agent_configs']['default_agent']['destination'] = None
        with patch.object(road, 'environment_config', lambda render=False: deepcopy(config)):
            super().__init__(mask_passed_signal=True)
        if not control:
            self.max_steps = round(EPISODE_SECONDS / self.dt)

    def reset(self, *, seed=None, options=None):
        self.route_ready = False
        with patch.object(road, 'MAP_SEED', self.map_seed):
            super().reset(seed=seed, options=options)
        navigation = self.env.vehicle.navigation
        network = self.env.current_map.road_network
        self.route = list(zip(navigation.checkpoints, navigation.checkpoints[1:]))
        self.lanes = [network.graph[a][b][0] for a, b in self.route]
        self.offsets = np.concatenate(([0.0], np.cumsum([lane.length for lane in self.lanes])))
        self.junctions = []
        inside = False
        for index, lane in enumerate(self.lanes):
            junction = lane.metadrive_type == MetaDriveType.LANE_SURFACE_UNSTRUCTURE
            if junction and not inside:
                if index == 0:
                    raise ValueError('The route must start before its first junction.')
                self.junctions.append(dict(approach=index - 1,
                    stop_s=float(self.offsets[index] - road.STOP_LINE_MARGIN_M),
                    exit_s=float(self.offsets[index + 1])))
            elif junction:
                self.junctions[-1]['exit_s'] = float(self.offsets[index + 1])
            inside = junction
        for previous, following in zip(self.lanes, self.lanes[1:]):
            gap = np.linalg.norm(previous.position(previous.length, 0) - following.position(0, 0))
            if gap > POSITION_TOLERANCE_M:
                raise ValueError(f'Disconnected route: {gap:g} m')
        self.route_ready = True
        self.goal_s = float(self.offsets[-1] - road.GOAL_MARGIN_M)
        self.start_s = self._position()[0]
        self.route_length = self.goal_s - self.start_s
        self.signal_index = 0
        self.crossings = []
        self._activate_signal()
        self._update_light()
        return self._observe(), self._info('running', False, False, False, False, False, 0.0)

    def _position(self):
        if not self.route_ready:
            return super()._position()
        self.segment_index = self.env.vehicle.navigation._target_checkpoints_index[0]
        lane = self.lanes[self.segment_index]
        position = np.asarray(self.env.vehicle.position)
        longitude, _ = lane.local_coordinates(position)
        theta = lane.heading_theta_at(longitude)
        self.direction = np.array([np.cos(theta), np.sin(theta)])
        self.side = np.array([-self.direction[1], self.direction[0]])
        lateral = float((position - lane.position(longitude, 0)) @ self.side)
        return float(self.offsets[self.segment_index] + longitude), lateral

    def _activate_signal(self):
        self.entry_seconds = self.exit_seconds = None
        self.entry_speed = None
        if self.signal_index < len(self.junctions):
            junction = self.junctions[self.signal_index]
            self.stop_s, self.exit_s = junction['stop_s'], junction['exit_s']
            lane = self.lanes[junction['approach']]
            self._clear_signal()
            self.light = self.env.engine.spawn_object(road.BaseTrafficLight, lane=lane,
                position=lane.position(lane.length - road.STOP_LINE_MARGIN_M, 0),
                random_seed=self.scenario_seed)
        else:
            self.stop_s = self.junctions[-1]['stop_s'] if self.junctions else -road.APPROACH_LENGTH_M
            self.exit_s = self.junctions[-1]['exit_s'] if self.junctions else -road.APPROACH_LENGTH_M
            self.entry_seconds = self.exit_seconds = self.steps * self.dt

    def signal_state(self):
        if self.route_ready and self.signal_index >= len(self.junctions):
            return 'green', road.GREEN_SECONDS
        return super().signal_state()

    def step(self, action):
        before_entry = self.entry_seconds
        result = super().step(action)
        observation, reward, done, truncated, info = result
        if before_entry is None and self.entry_seconds is not None:
            self.crossings.append(dict(junction=self.signal_index, color=info['signal_during_step'],
                seconds=self.entry_seconds, speed_kmh=self.entry_speed))
        if info['is_success']:
            if self.segment_index != len(self.lanes) - 1 or not self.env._is_arrive_destination(self.env.vehicle):
                raise RuntimeError('Projected arrival does not match the real destination.')
        info.update(map_seed=self.map_seed, segment_index=self.segment_index,
                    lane_type=type(self.lanes[self.segment_index]).__name__)
        if not done and self.exit_seconds is not None and self.signal_index < len(self.junctions):
            self.signal_index += 1
            if self.signal_index < len(self.junctions):
                self._activate_signal()
                self._update_light()
                observation = self._observe()
                info.update(self._info('running', False, False, False, False, False, reward))
        return observation, reward, done, truncated, info

    def description(self):
        return dict(map_seed=self.map_seed, checkpoints=[self.route[0][0], *[b for _, b in self.route]],
            route_length_m=float(self.route_length), junctions=len(self.junctions),
            lanes=[dict(nodes=list(pair), kind=type(lane).__name__, length_m=float(lane.length),
                        heading_change_rad=float(lane.heading_theta_at(lane.length) - lane.heading_theta_at(0)))
                   for pair, lane in zip(self.route, self.lanes)])


def boundary_details(sim):
    vehicle = sim.env.vehicle
    details = dict(native_out_of_road=bool(sim.env._is_out_of_road(vehicle)),
        yellow_line_contact=bool(vehicle.on_yellow_continuous_line),
        white_line_contact=bool(vehicle.on_white_continuous_line),
        out_of_route=bool(vehicle.out_of_route))
    if isinstance(sim, RouteMapEnv):
        center = np.asarray(vehicle.position)
        heading = np.asarray(vehicle.heading)
        side = np.array([-heading[1], heading[0]])
        lanes = sim.lanes[max(0, sim.segment_index - 1):sim.segment_index + 2]
        outside = 0
        for forward in (-vehicle.LENGTH / 2, vehicle.LENGTH / 2):
            for lateral in (-vehicle.WIDTH / 2, vehicle.WIDTH / 2):
                corner = center + forward * heading + lateral * side
                inside = False
                for lane in lanes:
                    longitude, offset = lane.local_coordinates(corner)
                    inside |= (-POSITION_TOLERANCE_M <= longitude <= lane.length + POSITION_TOLERANCE_M
                               and abs(offset) <= lane.width_at(longitude) / 2 + road.LANE_EDGE_TOLERANCE_M)
                outside += not inside
        details['corners_outside_route_lane'] = int(outside)
    return details


def run_cases(base, policy, stop_policy, seeds, factory=None, trace=False):
    if factory is None:
        env = sr.StopRestart(base, stop_policy=stop_policy)
    else:
        with patch.object(sr.road, 'SignalIntersectionEnv', lambda **kwargs: factory()):
            env = sr.StopRestart(base, stop_policy=stop_policy)
    rows, traces = [], []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            sim = env.sim
            metadata = sim.description() if isinstance(sim, RouteMapEnv) else {}
            observations = []
            window = round(sr.BRAKING_WINDOW_S / sim.dt)
            speeds = deque([float(sim.env.vehicle.speed)], maxlen=window + 1)
            peak_braking = 0.0
            maximum_steering = 0.0
            last_signal = getattr(sim, 'signal_index', None)
            while True:
                current_signal = getattr(sim, 'signal_index', None)
                if current_signal != last_signal:
                    env.last_color = None
                    env.yellow_stop = False
                    env.launch = env.red_event = None
                    env.hold_ticks = 0
                    observation = env.state()
                    last_signal = current_signal
                if trace:
                    observations.append(env.base_obs.copy())
                action = policy.predict(observation, deterministic=True)[0] if env.active else (0.0,)
                observation, _, done, truncated, info = env.step(action)
                maximum_steering = max(maximum_steering, abs(float(sim.last_action[0])))
                speeds.append(float(sim.env.vehicle.speed))
                if len(speeds) == window + 1:
                    peak_braking = max(peak_braking, (speeds[0] - speeds[-1]) / sr.BRAKING_WINDOW_S)
                if done or truncated:
                    rows.append(dict(scenario_seed=seed, outcome=info['outcome'], seconds=info['seconds'],
                        completion=info['route_completion'], collision=info['collision'],
                        off_road=info['out_of_road'], red_violation=info['red_light_violation'],
                        peak_braking_mps2=peak_braking, max_abs_steering=maximum_steering,
                        end_segment=info.get('segment_index'), end_lane_type=info.get('lane_type'),
                        junction_crossings=getattr(sim, 'crossings', []), route=metadata,
                        final_speed_kmh=float(sim.env.vehicle.speed_km_h),
                        final_lateral_m=sim._position()[1],
                        final_lateral_extent_m=abs(sim._position()[1]) + sim._footprint()[1],
                        lane_half_width_m=road.LANE_WIDTH_M / 2,
                        boundary=boundary_details(sim),
                        native_on_lane=bool(sim.env.vehicle.on_lane),
                        native_arrival=bool(sim.env._is_arrive_destination(sim.env.vehicle))))
                    traces.append(np.asarray(observations))
                    break
    finally:
        env.close()
    return rows, traces


def summarize(rows):
    outcomes = Counter(row['outcome'] for row in rows)
    return dict(episodes=len(rows), successes=outcomes['success'], outcomes=dict(outcomes),
        mean_completion=fmean(row['completion'] for row in rows),
        mean_seconds=fmean(row['seconds'] for row in rows),
        failure_lane_types=dict(Counter(row['end_lane_type'] for row in rows if row['outcome'] != 'success')),
        hard_braking_episodes=sum(row['peak_braking_mps2'] > sr.HARD_BRAKING_MPS2 for row in rows),
        max_braking_mps2=max(row['peak_braking_mps2'] for row in rows))


def main():
    sr.torch.set_num_threads(road.CPU_THREADS)
    model_files = (sr.BASE_MODEL, sr.MODEL, sr.SOURCE_MODEL)
    hashes = {p.name: digest(p) for p in model_files}
    base = sr.load_base()
    policy = sr.PPO.load(str(sr.MODEL), device='cpu')
    stop = sr.PPO.load(str(sr.SOURCE_MODEL), device='cpu')
    assert policy.base_sha256 == hashes[sr.BASE_MODEL.name]
    assert policy.stop_restart_settings['stop_policy_sha256'] == hashes[sr.SOURCE_MODEL.name]
    reference, old_traces = run_cases(base, policy, stop, CONTROL_SEEDS, trace=True)
    control, new_traces = run_cases(base, policy, stop, CONTROL_SEEDS,
        factory=lambda: RouteMapEnv('X', 0, control=True), trace=True)
    differences = []
    for before, after, old, new in zip(reference, control, old_traces, new_traces):
        if before['outcome'] != after['outcome'] or old.shape != new.shape:
            raise RuntimeError('The route adapter changed the control case.')
        difference = float(np.max(np.abs(old - new)))
        if difference > PARITY_TOLERANCE:
            raise RuntimeError(f'Control observations changed: {difference:g}')
        differences.append(difference)
    print('CONTROL ' + json.dumps(dict(summary=summarize(control), max_observation_difference=max(differences))), flush=True)
    suites = {}
    for layout in LAYOUTS:
        rows = []
        for map_seed in MAP_SEEDS:
            cases, _ = run_cases(base, policy, stop, SCENARIO_SEEDS,
                factory=lambda: RouteMapEnv(layout, map_seed))
            rows.extend(cases)
            print(f'{layout} / map {map_seed}: ' + json.dumps(summarize(cases)), flush=True)
        suites[layout] = dict(summary=summarize(rows), episodes=rows)
    assert all(digest(p) == hashes[p.name] for p in model_files)
    report = dict(model_sha256=hashes, weights_changed=False, traffic_density=road.TRAFFIC_DENSITY,
        map_seeds=list(MAP_SEEDS), scenario_seeds=list(SCENARIO_SEEDS),
        adaptation='Same 14 feature meanings and scales, route-relative coordinates and sequential junction signals.',
        timeout_s=EPISODE_SECONDS, success='Real destination on the final route segment, 5 m before lane end.',
        control=dict(summary=summarize(control), max_observation_difference=max(differences), episodes=control),
        suites=suites,
        entry_point='src/run.py ppo-maps',
        source_sha256={name: digest(paths.PROJECT_DIR / name) for name in (
            'src/driving/ppo/evaluate_maps.py', 'src/driving/ppo/intersection.py',
            'src/driving/ppo/stop_restart.py')})
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('SAVED ' + str(REPORT), flush=True)


if __name__ == '__main__':
    main()
