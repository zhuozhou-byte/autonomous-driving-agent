"""PPO pedal control with geometric traffic and signal speed targets."""

from collections import deque
import argparse
import json
from statistics import fmean
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
from metadrive.component.road_network import Road
from metadrive.manager.traffic_manager import TrafficMode

from driving import paths
from driving.ppo import route_steering as steering

# Files
MODEL = paths.MODELS_DIR / 'ppo_traffic_speed.zip'
REPORT = paths.RESULTS_DIR / 'ppo_traffic_speed.json'
STEERING_MODEL = paths.MODELS_DIR / 'ppo_route_steering.zip'

# Speed targets
CRUISE_MPS = 7.0
JUNCTION_MPS = 4.5
JUNCTION_BUFFER_M = 6.0
COMFORT_DECEL = 1.3
LEAD_MAX_DECEL = 35.0
STOP_BUFFER_M = 2.5
LEAD_BUFFER_M = 3.0
QUEUE_BUFFER_M = 8.0
QUEUE_SPEED_MPS = 2.0
QUEUE_JUNCTION_M = 8.0
REACTION_S = 0.8
SIGNAL_REACTION_S = 0.4
YELLOW_CLEARANCE_S = 0.2
SENSOR_RANGE_M = 60.0
PATH_SPACING_M = 1.5
PREDICTION_S = 4.5
PREDICTION_DT = 0.3
CONFLICT_TIME_MARGIN_S = 1.5
CONFLICT_WIDTH_MARGIN_M = 0.4
TURN_PATH_MARGIN_M = 0.6
TURN_HEADING_CHANGE = 0.2
MOTION_PREDICTION_S = 2.1
ROUTE_OFFSET_LIMIT_M = 1.0
ROUTE_HEADING_LIMIT = 0.4
ROUTE_CONVERGENCE_S = 1.5
CONFLICT_RELEASE_S = 0.5
MIN_ETA_SPEED_MPS = 2.0
NPC_TRAFFIC_TRIGGER = True

# Actuators and reward
THROTTLE_SCALE = 0.6
BRAKE_SCALE = 0.12
PEDAL_STEP_LIMIT = 0.12
STANDSTILL_MPS = 0.2
ZERO_TARGET_MPS = 0.02
HOLD_BRAKE = 0.04
TRACKING_COST = 1.0
ACCEL_COST = 0.025
ACCEL_TRACKING_COST = 1.0
SPEED_ERROR_GAIN = 2.0
TARGET_BRAKING_MPS2 = 2.5
TARGET_ACCEL_MPS2 = 2.0
ACTION_CHANGE_COST = 0.02
PROGRESS_REWARD = 0.03
SUCCESS_REWARD = 10.0
FAILURE_COST = 60.0
SPEED_SCALE = 10.0
ACCEL_SCALE = 4.0

# Training
SEED = 43
TRAIN_MAP = 2100
TRAIN_MAP_COUNT = 40
TRAIN_SCENARIOS = 1000
CHUNK_STEPS = 16384
STAGES = ('signals', 'traffic', 'junctions', 'junctions')
TRACKING_SECONDS = 16.0
TARGET_INTERVAL_S = 3.0
TRACKING_SPEEDS = (0.0, 0.0, 2.0, 4.0, 6.0, 7.0)
LEAD_SHARE = 0.3
TRAIN_LEAD_GAPS = (12.0, 30.0)
TRAIN_LEAD_RELEASE_S = (5.0, 10.0)

# PPO
LEARNING_RATE = 0.0003
ROLLOUT_STEPS = 2048
BATCH_SIZE = 128
EPOCHS = 8
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENTROPY_COEF = 0.001
INITIAL_LOG_STD = -1.6
LAYERS = (64, 64)
PRINT_STEPS = 8192
WARM_START_STEPS = 3000
WARM_START_BATCH = 512
WARM_START_RATE = 0.001
THROTTLE_ACCEL_GAIN = 2.8
BRAKE_ACCEL_GAIN = 24.8
HOLD_ACTION = -0.08
FINE_TUNE_RATE = 0.0001
FINE_TUNE_LOG_STD = -2.8

# Evaluation
VALIDATION_MAPS = (2200, 2201)
VALIDATION_SCENARIOS = (95000, 95001)
SIGNAL_VALIDATION_SEEDS = (30024, 50096)
PROBE_GAP_M = 15.0
PROBE_SECONDS = 60.0
PROBE_STOP_HOLD_S = 2.0
PROBE_STOPPED_MPS = 0.02
PROBE_MAX_DRIFT_M = 0.05
NEW_MAPS = tuple(range(1000, 1010))
LONG_MAPS = tuple(range(1010, 1020))
TRAFFIC_MAPS = tuple(range(1020, 1025))
HOLDOUT_MAPS = tuple(range(2300, 2305))
NEW_SCENARIOS = tuple(range(91000, 91003))
LONG_SCENARIOS = tuple(range(92000, 92003))
TRAFFIC_SCENARIOS = tuple(range(93000, 93003))
HOLDOUT_SCENARIOS = (96000, 96001)
SIGNAL_TEST_SCENARIOS = tuple(range(70000, 70100))

road = steering.sr.road


class TrafficEnv(gym.Env):
    def __init__(self, turn_policy, layout='SCS', map_seed=2200, density=0.0,
                 training=False, stage='traffic', control=False, sampler_seed=SEED, probe=False, simulation=None,
                 steering_observer=None, speed_limiter=None):
        self.turn_policy = turn_policy
        self.steering_observer = steering_observer or STEERING_OBSERVE
        self.speed_limiter = speed_limiter
        self.training, self.stage, self.probe = training, stage, probe
        self.first_map = map_seed
        self.rng = np.random.default_rng(sampler_seed)
        with patch.object(road, 'TRAFFIC_DENSITY', density):
            self.sim = simulation or steering.maps.RouteMapEnv(layout, map_seed, control=control,
                map_count=TRAIN_MAP_COUNT if training else 1)
        self.observation_space = gym.spaces.Box(-1, 1, (10,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)
        self.lead = None

    def _clear_lead(self):
        if self.lead is not None:
            self.sim.env.engine.clear_objects([self.lead.id], force_destroy=True)
            self.lead = None

    def _spawn_lead(self, gap):
        sim, ego = self.sim, self.sim.env.vehicle
        target = sim._position()[0] + gap + (ego.LENGTH + TrafficDefaultVehicle.DEFAULT_LENGTH) / 2
        index = min(int(np.searchsorted(sim.offsets, target, side='right') - 1), len(sim.lanes) - 1)
        lane = sim.lanes[index]
        self.lead = sim.env.engine.spawn_object(TrafficDefaultVehicle, random_seed=sim.scenario_seed,
            vehicle_config=dict(spawn_lane_index=lane.index, spawn_longitude=float(target - sim.offsets[index]),
                spawn_lateral=0.0, spawn_velocity=(0.0, 0.0), enable_reverse=False,
                show_navi_mark=False, show_dest_mark=False))
        self.lead.set_static(True)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._clear_lead()
        if self.training:
            self.sim.map_seed = self.first_map + int(self.rng.integers(TRAIN_MAP_COUNT))
            seed = int(self.rng.integers(TRAIN_SCENARIOS))
        _, info = self.sim.reset(seed=seed)
        self.acceleration = self.last_pedal = 0.0
        self.episode_reward = 0.0
        self.traffic_activations = 0
        self.last_color = None
        self.yellow_stop = False
        self.last_signal = self.sim.signal_index
        self.queue_junction = self.sim.signal_index
        self.queue_wait = False
        self.conflict_s, self.conflict_clear = None, 0.0
        self.conflict_ids = set()
        self.stop_hold = self.max_stop_hold = 0.0
        self.stop_positions = deque(maxlen=round(PROBE_STOP_HOLD_S / self.sim.dt) + 1)
        self.stop_drift = 0.0
        self.peak_braking = 0.0
        self.speed_history = deque([float(self.sim.env.vehicle.speed)], maxlen=6)
        self.target_switch = 0
        self.tracking_target = 0.0
        self.lead_release = None
        self.max_npcs = 0
        self.min_gap = SENSOR_RANGE_M
        if self.probe or (self.training and self.stage != 'tracking' and self.rng.random() < LEAD_SHARE):
            self._spawn_lead(PROBE_GAP_M if self.probe else self.rng.uniform(*TRAIN_LEAD_GAPS))
            if self.training:
                self.lead_release = self.rng.uniform(*TRAIN_LEAD_RELEASE_S)
        return self.observe(), info

    @staticmethod
    def predict_vehicle(npc, times):
        position, heading = np.asarray(npc.position), np.asarray(npc.heading)
        nav = npc.navigation
        if nav is None or npc.speed < 0.1:
            return position + times[:, None] * np.asarray(npc.velocity), np.tile(heading, (len(times), 1))
        graph = nav.map.road_network.graph
        index = nav._target_checkpoints_index[0]
        route = list(zip(nav.checkpoints[index:-1], nav.checkpoints[index + 1:]))
        if not route:
            return position + times[:, None] * np.asarray(npc.velocity), np.tile(heading, (len(times), 1))
        lanes = [graph[a][b][min(npc.lane_index[-1], len(graph[a][b]) - 1)] for a, b in route]
        longitude, lateral = lanes[0].local_coordinates(position)
        route_angle = lanes[0].heading_theta_at(longitude)
        route_heading = np.array((np.cos(route_angle), np.sin(route_angle)))
        unreliable = abs(lateral) > ROUTE_OFFSET_LIMIT_M or np.linalg.norm(heading - route_heading) > ROUTE_HEADING_LIMIT or npc.crash_vehicle
        displacement = position - lanes[0].position(longitude, 0)
        locations, headings = [], []
        for time in times:
            distance, lane_index = longitude + float(npc.speed) * time, 0
            while lane_index < len(lanes) - 1 and distance > lanes[lane_index].length:
                distance -= lanes[lane_index].length
                lane_index += 1
            lane = lanes[lane_index]
            distance = min(distance, lane.length)
            angle = lane.heading_theta_at(distance)
            locations.append(lane.position(distance, 0) + displacement * max(0.0, 1 - time / ROUTE_CONVERGENCE_S))
            headings.append((np.cos(angle), np.sin(angle)))
        locations[0], headings[0] = position, heading
        horizon = PREDICTION_S if unreliable else MOTION_PREDICTION_S
        motion_times = times[(times > 0) & (times <= horizon)]
        motion = position + motion_times[:, None] * np.asarray(npc.velocity)
        return np.vstack((locations, motion)), np.vstack((headings, np.tile(heading, (len(motion_times), 1))))

    def traffic(self):
        sim, ego = self.sim, self.sim.env.vehicle
        start, _ = sim._position()
        samples = np.arange(start, min(start + SENSOR_RANGE_M, sim.offsets[-1]), PATH_SPACING_M)
        indices = np.clip(np.searchsorted(sim.offsets, samples, side='right') - 1, 0, len(sim.lanes) - 1)
        points = np.array([sim.lanes[i].position(s - sim.offsets[i], 0) for i, s in zip(indices, samples)])
        angles = np.array([sim.lanes[i].heading_theta_at(s - sim.offsets[i]) for i, s in zip(indices, samples)])
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        sides = np.column_stack((-directions[:, 1], directions[:, 0]))
        manager = sim.env.engine.traffic_manager
        vehicles = [v for v in manager.vehicles if v is not ego]
        self.max_npcs = max(self.max_npcs, len(manager.traffic_vehicles))
        lead_gap, lead_speed, conflict_gap = SENSOR_RANGE_M, CRUISE_MPS, SENSOR_RANGE_M
        lead_vehicle = None
        times = np.arange(0.0, PREDICTION_S + PREDICTION_DT / 2, PREDICTION_DT)
        speed = max(0.0, float(np.asarray(ego.velocity) @ sim.direction))
        conflict_ids = set()
        for npc in vehicles:
            position = np.asarray(npc.position)
            if np.linalg.norm(position - ego.position) > SENSOR_RANGE_M:
                continue
            velocity = np.asarray(npc.velocity)
            predicted, headings = self.predict_vehicle(npc, times)
            prediction_times = np.concatenate((times, times[1:len(predicted) - len(times) + 1]))
            nearest = np.argmin(np.sum((predicted[:, None] - points[None]) ** 2, axis=2), axis=1)
            d, side = directions[nearest], sides[nearest]
            offsets = predicted - points[nearest]
            alignment = np.sum(d * headings, axis=1)
            cross_heading = np.sum(side * headings, axis=1)
            width = ego.WIDTH / 2 + npc.WIDTH / 2 * np.abs(alignment) + npc.LENGTH / 2 * np.abs(cross_heading)
            conflict_width = width.copy()
            if np.max(np.linalg.norm(headings - headings[0], axis=1)) > TURN_HEADING_CHANGE:
                current_width = ego.WIDTH / 2 + npc.WIDTH / 2 * np.abs(d @ headings[0]) + npc.LENGTH / 2 * np.abs(side @ headings[0])
                conflict_width = np.maximum(conflict_width, current_width) + TURN_PATH_MARGIN_M
            lateral = np.abs(np.sum(offsets * side, axis=1))
            longitudinal = samples[nearest] - start + np.sum(offsets * d, axis=1)
            front = npc.LENGTH / 2 * np.abs(alignment) + npc.WIDTH / 2 * np.abs(cross_heading)
            gaps = longitudinal - ego.LENGTH / 2 - front
            current_lead = alignment[0] > 0.5 and lateral[0] < width[0] + CONFLICT_WIDTH_MARGIN_M and longitudinal[0] > 0
            if current_lead:
                if gaps[0] < lead_gap:
                    lead_gap = float(gaps[0])
                    lead_speed = max(0.0, float(velocity @ d[0]))
                    lead_vehicle = npc
            eta = longitudinal / max(speed, MIN_ETA_SPEED_MPS)
            risky = (lateral < conflict_width + CONFLICT_WIDTH_MARGIN_M) & (longitudinal > 0)
            if current_lead:
                risky &= alignment <= 0.5
            if npc.id not in self.conflict_ids:
                risky &= np.abs(eta - prediction_times) < CONFLICT_TIME_MARGIN_S
            if np.any(risky):
                conflict_ids.add(npc.id)
                conflict_gap = min(conflict_gap, max(0.0, float(np.min(gaps[risky]))))
        self.conflict_ids = conflict_ids
        if self.queue_junction != sim.signal_index:
            self.queue_junction, self.queue_wait = sim.signal_index, False
        if lead_vehicle is not None and sim.entry_seconds is None:
            front_gap = sim.stop_distance() - lead_gap - lead_vehicle.LENGTH
            self.queue_wait |= lead_speed < QUEUE_SPEED_MPS and abs(front_gap) < QUEUE_JUNCTION_M
        if conflict_gap < SENSOR_RANGE_M and sim.entry_seconds is None:
            conflict_gap = min(conflict_gap, max(0.0, sim.stop_distance()))
        if conflict_gap < SENSOR_RANGE_M:
            self.conflict_s = start + ego.LENGTH / 2 + conflict_gap
            self.conflict_clear = 0.0
        elif self.conflict_s is not None:
            self.conflict_clear += sim.dt
            if self.conflict_clear >= CONFLICT_RELEASE_S:
                self.conflict_s = None
        if self.conflict_s is not None:
            conflict_gap = max(0.0, self.conflict_s - start - ego.LENGTH / 2)
        return lead_gap, lead_speed, conflict_gap

    def observe(self):
        sim, ego = self.sim, self.sim.env.vehicle
        sim._position()
        speed = max(0.0, float(np.asarray(ego.velocity) @ sim.direction))
        lead_gap, lead_speed, conflict_gap = self.traffic()
        color, remaining = sim.signal_state()
        gap = sim.stop_distance()
        if self.last_signal != sim.signal_index:
            self.last_color, self.yellow_stop = None, False
            self.last_signal = sim.signal_index
        if color == 'yellow' and self.last_color != 'yellow':
            required = speed ** 2 / (2 * COMFORT_DECEL) + SIGNAL_REACTION_S * speed + STOP_BUFFER_M
            can_clear = gap <= min(speed, JUNCTION_MPS) * max(0.0, remaining - YELLOW_CLEARANCE_S)
            self.yellow_stop = gap >= required or not can_clear
        self.last_color = color
        signal_stop = sim.entry_seconds is None and (color == 'red' or (color == 'yellow' and self.yellow_stop))
        target = CRUISE_MPS
        if sim.signal_index < len(sim.junctions):
            approach_speed = np.sqrt(JUNCTION_MPS ** 2 + 2 * COMFORT_DECEL * max(0.0, gap - JUNCTION_BUFFER_M))
            target = min(target, approach_speed)
        if signal_stop:
            target = min(target, np.sqrt(2 * COMFORT_DECEL * max(0.0, gap - STOP_BUFFER_M - SIGNAL_REACTION_S * speed)))
        if lead_gap < SENSOR_RANGE_M:
            buffer = QUEUE_BUFFER_M if self.queue_wait else LEAD_BUFFER_M
            safe = np.sqrt((COMFORT_DECEL * REACTION_S) ** 2 + COMFORT_DECEL / LEAD_MAX_DECEL * lead_speed ** 2
                           + 2 * COMFORT_DECEL * max(0.0, lead_gap - buffer)) - COMFORT_DECEL * REACTION_S
            target = min(target, max(0.0, safe))
        if conflict_gap < SENSOR_RANGE_M:
            target = min(target, np.sqrt(2 * COMFORT_DECEL * max(0.0, conflict_gap - LEAD_BUFFER_M - REACTION_S * speed)))
        if self.speed_limiter is not None:
            target = min(target, self.speed_limiter(self, CRUISE_MPS))
        if self.training and self.stage == 'tracking':
            if sim.steps >= self.target_switch:
                self.tracking_target = float(self.rng.choice(TRACKING_SPEEDS))
                self.target_switch = sim.steps + round(TARGET_INTERVAL_S / sim.dt)
            target = self.tracking_target
        self.target, self.speed = float(target), speed
        self.lead_gap, self.lead_speed, self.conflict_gap = lead_gap, lead_speed, conflict_gap
        self.min_gap = min(self.min_gap, lead_gap)
        values = (speed / SPEED_SCALE, target / SPEED_SCALE, (target - speed) / SPEED_SCALE,
                  self.last_pedal, self.acceleration / ACCEL_SCALE, lead_gap / SENSOR_RANGE_M,
                  (lead_speed - speed) / SPEED_SCALE, lead_gap < SENSOR_RANGE_M,
                  signal_stop, conflict_gap / SENSOR_RANGE_M)
        return np.clip(values, -1, 1).astype(np.float32)

    def activate_traffic(self):
        manager = self.sim.env.engine.traffic_manager
        if manager.mode not in (TrafficMode.Trigger, TrafficMode.Hybrid):
            return
        pending = manager.block_triggered_vehicles
        occupied = {Road(*vehicle.lane_index[:2]) for vehicle in manager.traffic_vehicles
                    if vehicle.lane_index is not None}
        if pending and pending[-1].trigger_road in occupied:
            group = pending.pop()
            manager._traffic_vehicles.extend(manager.get_objects(group.vehicles).values())
            self.traffic_activations += 1

    def step(self, action):
        sim = self.sim
        old_s, _ = sim._position()
        old_speed, target, previous = self.speed, self.target, self.last_pedal
        value = float(np.clip(action[0], -1, 1))
        pedal = value * (THROTTLE_SCALE if value >= 0 else BRAKE_SCALE)
        pedal = float(min(pedal, previous + PEDAL_STEP_LIMIT))
        # Standstill brake hold
        if target <= ZERO_TARGET_MPS and old_speed <= STANDSTILL_MPS:
            pedal = min(pedal, -HOLD_BRAKE)
        turn = float(self.turn_policy.predict(self.steering_observer(self), deterministic=True)[0][0])
        if NPC_TRAFFIC_TRIGGER:
            self.activate_traffic()
        _, _, done, truncated, info = sim.step((turn, pedal))
        speed = max(0.0, float(np.asarray(sim.env.vehicle.velocity) @ sim.direction))
        self.acceleration = (speed - old_speed) / sim.dt
        self.last_pedal = pedal
        self.speed_history.append(float(sim.env.vehicle.speed))
        if len(self.speed_history) == self.speed_history.maxlen and not info['collision']:
            self.peak_braking = max(self.peak_braking, (self.speed_history[0] - self.speed_history[-1]) / 0.5)
        progress = sim._position()[0] - old_s
        reward = -sim.dt * (TRACKING_COST * (speed - target) ** 2 + ACCEL_COST * self.acceleration ** 2)
        desired_accel = np.clip(SPEED_ERROR_GAIN * (target - old_speed), -TARGET_BRAKING_MPS2, TARGET_ACCEL_MPS2)
        reward -= sim.dt * ACCEL_TRACKING_COST * (self.acceleration - desired_accel) ** 2
        reward -= ACTION_CHANGE_COST * (pedal - previous) ** 2
        if self.stage != 'tracking':
            reward += PROGRESS_REWARD * progress
        if self.lead_release is not None and sim.steps * sim.dt >= self.lead_release:
            self._clear_lead()
            self.lead_release = None
        if done:
            reward += SUCCESS_REWARD if info['is_success'] else -FAILURE_COST
        self.episode_reward += reward
        if self.training and self.stage == 'tracking' and sim.steps * sim.dt >= TRACKING_SECONDS and not done:
            truncated = True
        obs = self.observe()
        self.stop_hold = self.stop_hold + sim.dt if self.lead is not None and self.lead_gap > 0 and sim.env.vehicle.speed <= PROBE_STOPPED_MPS else 0.0
        self.max_stop_hold = max(self.max_stop_hold, self.stop_hold)
        self.stop_positions.append(np.asarray(sim.env.vehicle.position).copy())
        self.stop_drift = float(np.linalg.norm(self.stop_positions[-1] - self.stop_positions[0]))
        if self.probe and sim.steps * sim.dt >= PROBE_SECONDS and not done:
            done = True
            safe = self.stop_hold >= PROBE_STOP_HOLD_S and self.min_gap > 0 and self.stop_drift <= PROBE_MAX_DRIFT_M
            info['outcome'] = 'stopped_safely' if safe else 'probe_failed'
        info.update(step_reward=float(reward), episode_reward=float(self.episode_reward),
                    lateral_m=sim._position()[1], target_speed_mps=target,
                    lead_gap_m=self.lead_gap, lead_speed_mps=self.lead_speed, conflict_gap_m=self.conflict_gap)
        return obs, float(reward), done, truncated, info

    def close(self):
        self._clear_lead()
        self.sim.close()


def evaluate(policy, turn, layout, map_seed, seeds, density=0.0, control=False, probe=False):
    details = []
    class EvaluationEnv(TrafficEnv):
        def step(self, action):
            result = super().step(action)
            if result[2] or result[3]:
                details.append(dict(peak_braking_before_collision_mps2=self.peak_braking,
                    min_lead_gap_m=self.min_gap, final_lead_gap_m=self.lead_gap,
                    final_speed_kmh=self.speed * 3.6, max_active_npcs=self.max_npcs,
                    npc_trigger_activations=self.traffic_activations,
                    final_stop_hold_s=self.stop_hold, final_stop_drift_m=self.stop_drift))
            return result
    def factory(*args, **kwargs):
        return EvaluationEnv(turn, layout, map_seed, density, control=control, probe=probe)
    with patch.object(steering, 'SteeringEnv', factory):
        rows = steering.evaluate(policy, (None, None, None), layout, map_seed, seeds, control=control)
    for row, detail in zip(rows, details, strict=True):
        row.update(detail, traffic_density=density, probe=probe)
    return rows


STEERING_OBSERVE = steering.SteeringEnv.observe


def validation(policy, turn):
    rows = []
    for map_seed in VALIDATION_MAPS:
        for layout, density in (('SCS', 0.0), ('XCX', 0.2)):
            rows += evaluate(policy, turn, layout, map_seed, VALIDATION_SCENARIOS[:1], density)
        rows += evaluate(policy, turn, 'SCS', map_seed, VALIDATION_SCENARIOS[:1], probe=True)
    rows += evaluate(policy, turn, 'X', 0, SIGNAL_VALIDATION_SEEDS, control=True)
    summary = steering.summarize(rows)
    summary['safe_probes'] = sum(r['outcome'] == 'stopped_safely' for r in rows)
    summary['hard_braking'] = sum(r['peak_braking_before_collision_mps2'] > 4 for r in rows)
    return summary


def score(summary):
    return (summary['successes'] + summary['safe_probes'], -summary['collisions'] - summary['red_violations'],
            -summary['hard_braking'], summary['prompt_restarts'], -summary['mean_seconds'])


class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps % PRINT_STEPS == 0:
            print('TRAIN', self.num_timesteps, flush=True)
        return True


def warm_start(policy):
    torch = steering.sr.torch
    parameters = list(policy.policy.mlp_extractor.policy_net.parameters()) + list(policy.policy.action_net.parameters())
    optimizer = torch.optim.Adam(parameters, lr=WARM_START_RATE)
    rng = np.random.default_rng(SEED)
    for step in range(WARM_START_STEPS):
        speed = rng.uniform(0, SPEED_SCALE, WARM_START_BATCH)
        target = rng.uniform(0, CRUISE_MPS, WARM_START_BATCH)
        close = rng.random(WARM_START_BATCH) < 0.5
        target[close] = np.clip(speed[close] + rng.uniform(-0.5, 0.5, close.sum()), 0, CRUISE_MPS)
        stop = rng.random(WARM_START_BATCH) < 0.25
        target[stop] = 0.0
        speed[stop] = rng.uniform(0, 1.5, stop.sum())
        obs = np.column_stack((speed/SPEED_SCALE, target/SPEED_SCALE, (target-speed)/SPEED_SCALE,
            rng.uniform(-BRAKE_SCALE,THROTTLE_SCALE,WARM_START_BATCH), rng.uniform(-0.8,0.6,WARM_START_BATCH),
            rng.uniform(0,1,WARM_START_BATCH), rng.uniform(-1,1,WARM_START_BATCH),
            rng.integers(2,size=WARM_START_BATCH), rng.integers(2,size=WARM_START_BATCH), rng.uniform(0,1,WARM_START_BATCH)))
        accel = np.clip(SPEED_ERROR_GAIN*(target-speed),-TARGET_BRAKING_MPS2,TARGET_ACCEL_MPS2)
        pedal = np.where(accel>=0,accel/THROTTLE_ACCEL_GAIN,accel/BRAKE_ACCEL_GAIN)
        actions = np.where(pedal>=0,pedal/THROTTLE_SCALE,pedal/BRAKE_SCALE)
        actions = np.where(target<0.02,np.minimum(actions,HOLD_ACTION),actions)
        expected = torch.as_tensor(np.clip(actions,-1,1)[:,None],dtype=torch.float32)
        features = torch.as_tensor(obs,dtype=torch.float32)
        predicted = policy.policy.action_net(policy.policy.mlp_extractor.forward_actor(features))
        loss = torch.nn.functional.mse_loss(predicted,expected)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        policy.policy.log_std.fill_(FINE_TUNE_LOG_STD)
    policy.warm_start = dict(method='Supervised proportional speed tracking initialization',
        updates=WARM_START_STEPS, samples_per_update=WARM_START_BATCH, final_loss=float(loss.detach()))
    print('WARM_START',json.dumps(policy.warm_start),flush=True)


def train(turn, stages=STAGES, resume=False, initialize=False):
    policy = PPO.load(MODEL, device='cpu') if resume and MODEL.exists() else None
    history = list(getattr(policy, 'training_history', []))
    best = score(validation(policy, turn)) if policy is not None else None
    for index, stage in enumerate(stages):
        layout = {'tracking':'S', 'signals':'X', 'traffic':'SCS', 'junctions':'XCX'}[stage]
        density = 0.2 if stage in ('traffic', 'junctions') else 0.0
        env = TrafficEnv(turn, layout, TRAIN_MAP, density, training=True, stage=stage, sampler_seed=SEED + index)
        try:
            if policy is None:
                policy = PPO('MlpPolicy', env, learning_rate=LEARNING_RATE, n_steps=ROLLOUT_STEPS,
                    batch_size=BATCH_SIZE, n_epochs=EPOCHS, gamma=GAMMA, gae_lambda=GAE_LAMBDA,
                    clip_range=CLIP_RANGE, ent_coef=ENTROPY_COEF, seed=SEED, device='cpu', verbose=0,
                    policy_kwargs=dict(net_arch=dict(pi=list(LAYERS),vf=list(LAYERS)), log_std_init=INITIAL_LOG_STD))
                if initialize:
                    warm_start(policy)
                    policy.learning_rate = FINE_TUNE_RATE
                    policy.lr_schedule = lambda _: FINE_TUNE_RATE
            else:
                policy.set_env(env)
            policy.learn(total_timesteps=CHUNK_STEPS, reset_num_timesteps=False, callback=Progress())
        finally:
            env.close()
        summary = validation(policy, turn)
        selected = best is None or score(summary) > best
        record = dict(steps=policy.num_timesteps, stage=stage, selected=selected, validation=summary)
        history.append(record)
        if selected:
            best = score(summary)
            policy.training_history = history.copy()
            policy.steering_sha256 = steering.maps.digest(STEERING_MODEL)
            policy.save(MODEL)
        REPORT.write_text(json.dumps(dict(architecture='Geometric speed targets + trained PPO pedals + frozen PPO steering',
            training=history),indent=2)+'\n',encoding='utf-8')
        print('VALIDATION',json.dumps(record),flush=True)
    return history


def test_suites():
    suites = []
    for layout in ('C', 'SCS', 'XCX'):
        suites.append((f'new_{layout}', layout, NEW_MAPS, NEW_SCENARIOS, 0.0, False, False))
    for layout in ('CSC', 'XCXCX'):
        suites.append((f'long_{layout}', layout, LONG_MAPS, LONG_SCENARIOS, 0.0, False, False))
    for layout in ('SCS', 'XCX'):
        for density in (0.0, 0.1, 0.2):
            suites.append((f'traffic_{layout}_{density:g}', layout, TRAFFIC_MAPS, TRAFFIC_SCENARIOS, density, False, False))
        for density in (0.1, 0.2):
            suites.append((f'holdout_{layout}_{density:g}', layout, HOLDOUT_MAPS, HOLDOUT_SCENARIOS, density, False, False))
    suites.extend((
        ('signals_regression', 'X', (0,), steering.sr.REGRESSION_SEEDS, 0.0, True, False),
        ('signals_fresh', 'X', (0,), SIGNAL_TEST_SCENARIOS, 0.0, True, False),
        ('stopped_car_known', 'SCS', (1020,), TRAFFIC_SCENARIOS, 0.0, False, True),
        ('stopped_car_holdout', 'SCS', HOLDOUT_MAPS, HOLDOUT_SCENARIOS, 0.0, False, True),
    ))
    return suites


def full_evaluation(policy, turn):
    training = list(getattr(policy, 'training_history', []))
    report = dict(architecture='Geometric traffic/signal speed targets + PPO pedals + standstill brake hold + frozen PPO steering',
        warm_start=getattr(policy, 'warm_start', None), ppo_steps=int(policy.num_timesteps),
        training=training, model_sha256=steering.maps.digest(MODEL),
        steering_sha256=steering.maps.digest(STEERING_MODEL),
        source_sha256=steering.maps.digest(paths.PROJECT_DIR / 'src/driving/ppo/traffic_speed.py'),
        complete=False, suites={},
        settings=dict(cruise_mps=CRUISE_MPS, junction_mps=JUNCTION_MPS,
            lead_max_decel=LEAD_MAX_DECEL, npc_traffic_trigger=NPC_TRAFFIC_TRIGGER,
            junction_buffer_m=JUNCTION_BUFFER_M, comfort_decel=COMFORT_DECEL,
            lead_buffer_m=LEAD_BUFFER_M, signal_buffer_m=STOP_BUFFER_M,
            queue_buffer_m=QUEUE_BUFFER_M,
            queue_speed_mps=QUEUE_SPEED_MPS, queue_junction_m=QUEUE_JUNCTION_M,
            throttle_scale=THROTTLE_SCALE, brake_scale=BRAKE_SCALE,
            standstill_mps=STANDSTILL_MPS, hold_brake=HOLD_BRAKE, probe_seconds=PROBE_SECONDS,
            train_maps=[TRAIN_MAP, TRAIN_MAP + TRAIN_MAP_COUNT - 1], validation_maps=VALIDATION_MAPS,
            traffic_mode='trigger', random_traffic=False),
        signal_scope='Only the current ego-route approach is signalled; background traffic uses native IDM.',
        sensor_source='Simulator vehicle positions, velocities, dimensions and navigation routes',
        probe_success='60 seconds without collision; positive minimum gap; final two seconds <= 0.02 m/s and <= 0.05 m displacement')
    for name, layout, map_seeds, seeds, density, control, probe in test_suites():
        rows = []
        for map_seed in map_seeds:
            rows += evaluate(policy, turn, layout, map_seed, seeds, density, control, probe)
            summary = steering.summarize(rows)
            summary['safe_stops'] = sum(r['outcome'] == 'stopped_safely' for r in rows)
            summary['hard_braking_episodes'] = sum(r['peak_braking_before_collision_mps2'] > 4 for r in rows)
            report['suites'][name] = dict(summary=summary, episodes=rows)
            REPORT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            print('TEST',name,map_seed,json.dumps(summary),flush=True)
    assert steering.maps.digest(MODEL) == report['model_sha256']
    assert steering.maps.digest(STEERING_MODEL) == report['steering_sha256']
    assert steering.maps.digest(paths.PROJECT_DIR / 'src/driving/ppo/traffic_speed.py') == report['source_sha256']
    report['complete'] = True
    REPORT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('SAVED',REPORT,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--chunks', type=int, default=len(STAGES))
    args = parser.parse_args()
    steering.sr.torch.set_num_threads(road.CPU_THREADS)
    turn = PPO.load(STEERING_MODEL, device='cpu')
    if args.train:
        train(turn, STAGES[:args.chunks], args.resume, initialize=not args.resume)
    policy = PPO.load(MODEL, device='cpu')
    assert policy.steering_sha256 == steering.maps.digest(STEERING_MODEL)
    full_evaluation(policy, turn)


if __name__ == '__main__':
    main()
