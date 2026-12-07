"""Drive a planned SUMO lane route in MetaDrive with a SAC policy.

    python src/run.py sac-route --pick --render                # click start and destination
    python src/run.py sac-route --start E1_0 --end E9_0 --render
    python src/run.py sac-route --random --episodes 50          # success rate on random routes
    python src/run.py sac-route --train --output models/my_route.zip --save-bc models/my_route_bc.zip
"""

import argparse
import logging
import math
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
from metadrive.envs import BaseEnv
from metadrive.manager.sumo_map_manager import SumoMapManager
from metadrive.obs.observation_base import BaseObservation
from stable_baselines3 import SAC
from stable_baselines3.sac.policies import SACPolicy
import torch

from driving import paths, sumo
from driving.sac import cli, imitation
from driving.sac.geometry import RoutePolyline, vehicle_corners
from driving.sac.route_planner import (  # noqa: F401  (re-exported for later stages)
    RoutePlan, list_endpoints, plan_route, read_network, select_on_map, snap_point, training_routes,
)

EXAMPLE_MAP = paths.REGION_NET
TRAIN_MAP = paths.CITY_NET
PUBLISHED_POLICY = paths.MODELS_DIR / "sac_route.zip"

# Training
TRAIN_SEED = 217
TEACHER_STEPS = 26_000
CORRECTION_STEPS = 8_000
CLONE_UPDATES = 3_600
CORRECTION_UPDATES = 1_400
ONLINE_STEPS = 16_000
HIDDEN_UNITS = (128, 128)
TRAIN_BATCH = 128
CLONE_LR = 0.001
SAC_LR = 0.0001
SAC_ACTOR_LR = 0.000035
ANCHOR_WEIGHT = 40.0
EXPLORATION_LOG_STD = -3.2
DEMO_NOISE_STD = (0.065, 0.10)
NOISE_HOLD_STEPS = 5
DEMO_SEEDS = (100_000, 800_000)

# Driving and the route teacher
DRIVE_DT_S = 0.2
PREVIEW_M = (3.5, 7.0, 13.0)
MAX_CRUISE_MPS = 7.0
CORNER_SPEED_MPS = 2.7
STOP_BUFFER_M = 2.3
BRAKING_MPS2 = 2.0
FINISH_M = 1.25
FINISH_SPEED_MPS = 0.12
FINISH_DWELL_S = 0.6
GOAL_APPROACH_GAIN = 0.7
MAX_SPAWN_LATERAL_M = 0.12
SPAWN_SPEED_MPS = (0.0, 2.2)
ROUTE_OBS_SIZE = 14
STOP_STATES = ("r", "u")  # SUMO red and red-yellow
FAILURE_REWARD = -50.0
ARRIVAL_REWARD = 30.0


class DriveObservation(BaseObservation):
    @property
    def observation_space(self):
        return gym.spaces.Box(-1, 1, (ROUTE_OBS_SIZE,), np.float32)

    def reset(self, env, vehicle=None):
        self.env = env

    def observe(self, vehicle):
        return self.env.drive_obs.copy()


class RouteEnv(RoutePolyline, BaseEnv):
    """Drive a physical MetaDrive vehicle along a directed SUMO lane itinerary."""

    def __init__(self, map_path, *, render=False):
        self.map_path = str(Path(map_path).resolve())
        self.routes = []
        self.seed_rng = np.random.default_rng(173)
        self.sumo_running = False
        self.drive_obs = np.zeros(ROUTE_OBS_SIZE, dtype=np.float32)
        super().__init__(dict(use_render=render, log_level=logging.ERROR,
                              num_scenarios=2**31 - 1, horizon=1500,
                              physics_world_step_size=0.02, decision_repeat=10,
                              agent_observation=DriveObservation,
                              vehicle_config=dict(navigation_module=None, show_navi_mark=False,
                                                  show_dest_mark=False, spawn_velocity_car_frame=True)))

    def setup_engine(self):
        super().setup_engine()
        self.engine.register_manager("map_manager", SumoMapManager(self.map_path))

    def set_route(self, plan):
        self.set_routes([plan])

    def set_routes(self, plans):
        self.routes = list(plans)
        if not self.routes:
            raise ValueError("Supply at least one reachable route.")

    def reset(self, seed=None, options=None):
        if not self.routes:
            raise ValueError("Call set_route or set_routes before reset.")
        seed = int(self.seed_rng.integers(1, 2**30)) if seed is None else int(seed)
        rng = np.random.default_rng(seed)
        self.plan = self.routes[int(rng.integers(len(self.routes)))]
        self.build_polyline(self.plan)
        self.finish_radius = min(FINISH_M, self.length * 0.15)
        self.signals = self.plan.signals
        self.signal_index = self.signals_crossed = self.red_wait_steps = 0
        self.had_overspeed = False
        self.station = 0.0
        self.goal_dwell_s = 0.0
        self.step_info = {}
        tangent = self.directions[0]
        spawn_jitter = min(MAX_SPAWN_LATERAL_M, self.finish_radius / 3)
        lateral = rng.uniform(-spawn_jitter, spawn_jitter)
        pos = self.points[0] + lateral * np.array([-tangent[1], tangent[0]])
        heading = math.atan2(tangent[1], tangent[0])
        self.lazy_init()
        spawn = self.config["agent_configs"]["default_agent"]
        spawn["spawn_position_heading"] = (tuple(pos), heading)
        spawn["spawn_velocity"] = (min(float(rng.uniform(*SPAWN_SPEED_MPS)), self.length * 0.4), 0.)
        self.config["horizon"] = int((20 + self.length / 1.3 + 120 * len(self.signals)) / DRIVE_DT_S)
        self.reset_lights(rng)
        return super().reset(seed=seed)

    def reset_lights(self, rng):
        if not self.signals:
            return
        if not self.sumo_running:
            sumo.start(self.map_path, DRIVE_DT_S)
            self.sumo_running = True
        lights = sumo.libsumo.trafficlight
        for tls in sorted({tls for _, tls, _ in self.signals}):
            program = lights.getProgram(tls)
            logic = next(p for p in lights.getAllProgramLogics(tls) if p.programID == program)
            durations = np.array([phase.duration for phase in logic.phases])
            offset = float(rng.uniform(0.0, durations.sum()))
            ends = durations.cumsum()
            phase = int(ends.searchsorted(offset, side="right"))
            lights.setPhase(tls, phase)
            lights.setPhaseDuration(tls, float(ends[phase] - offset))

    def read_light(self):
        if self.signal_index >= len(self.signals):
            return math.inf, "g"
        station, tls, link = self.signals[self.signal_index]
        distance = station - self.station - self.vehicle.LENGTH / 2
        return distance, sumo.light_state(tls, link)

    def refresh(self):
        v = self.vehicle
        self.station, self.lateral, i = self.project(v.position, self.station)
        self.segment_idx = i
        heading = math.atan2(self.directions[i, 1], self.directions[i, 0])
        self.heading_error = v.heading_theta - heading
        self.speed_limit = self.plan.segment_speeds[i]
        self.dist_light, self.light_state = self.read_light()
        if self.light_state != "y":
            self.clear_yellow = False
        elif self.previous_light != "y":
            self.clear_yellow = self.dist_light < v.speed * DRIVE_DT_S + v.speed**2 / (2 * 3.5) + 0.8
        self.previous_light = self.light_state
        self.should_stop = self.light_state in STOP_STATES or (self.light_state == "y" and not self.clear_yellow)
        bearings = []
        for ahead in PREVIEW_M:
            delta = self.position_at(self.station + ahead) - v.position
            if self.station + ahead > self.length:
                delta += self.directions[-1] * (self.station + ahead - self.length)
            bearings.append(math.atan2(delta[1], delta[0]) - v.heading_theta)
        steering_preview = math.sin(bearings[0])
        if len(self.bend_stations) and np.min(abs(self.bend_stations - self.station)) < 10:
            steering_preview *= 1.05
        a, b = self.segment(self.station - 5), self.segment(self.station + 12) + 1
        curve = np.max(np.abs(self.directions[a:b, 0] * self.directions[i, 1]
                              - self.directions[a:b, 1] * self.directions[i, 0]))
        target = min(MAX_CRUISE_MPS, 0.86 * min(self.plan.segment_speeds[a:b]),
                     MAX_CRUISE_MPS - (MAX_CRUISE_MPS - CORNER_SPEED_MPS) * min(1., 2.0 * curve))
        remaining = self.length - self.station
        goal_scale = min(1., self.finish_radius / FINISH_M)
        stopping_room = max(0., remaining - 0.48 * self.finish_radius)
        goal_speed = GOAL_APPROACH_GAIN * stopping_room / goal_scale
        if goal_scale < 1:
            goal_speed = min(goal_speed, math.sqrt(2 * BRAKING_MPS2 * stopping_room))
        target = min(target, goal_speed)
        if self.should_stop:
            target = min(target, math.sqrt(2 * BRAKING_MPS2 * max(0., self.dist_light - STOP_BUFFER_M)))
        self.target_speed = target
        self.drive_obs = np.clip(np.array([
            self.lateral / (self.plan.segment_widths[i] / 2), math.sin(self.heading_error), v.speed / 10,
            steering_preview, math.sin(bearings[1]), math.sin(bearings[2]),
            target / 10, (target - v.speed) / 6,
            self.speed_limit / 15, self.dist_light / 35, float(self.light_state in STOP_STATES),
            float(self.light_state == "y"), float(self.clear_yellow), remaining / (25 * goal_scale),
        ], dtype=np.float32), -1, 1)

    def _get_reset_return(self, info):
        self.previous_light = ""
        self.clear_yellow = False
        self.refresh()
        while self.dist_light <= 0 and self.signal_index < len(self.signals):
            self.signal_index += 1
            self.previous_light = ""
            self.refresh()
        return super()._get_reset_return(info)

    def teacher_action(self):
        v = self.vehicle
        wheelbase = v.FRONT_WHEELBASE + v.REAR_WHEELBASE
        steer = math.atan(2 * wheelbase * self.drive_obs[3] / PREVIEW_M[0]) / math.radians(v.max_steering)
        throttle = 0.65 * (self.target_speed - v.speed)
        if self.should_stop and self.dist_light <= STOP_BUFFER_M + 0.3:
            throttle = min(throttle, -0.3)
        if self.length - self.station <= 0.65 * self.finish_radius:
            throttle = min(throttle, -0.3)
        return np.clip([steer, throttle], -1, 1).astype(np.float32)

    def _step_simulator(self, actions):
        old_s, old_d, old_light, could_clear = self.station, self.dist_light, self.light_state, self.clear_yellow
        info = super()._step_simulator(actions)
        v = self.vehicle
        self.station, self.lateral, i = self.project(v.position, old_s)
        crossing = self.signal_index < len(self.signals) and old_d > 0 >= self.read_light()[0]
        red = crossing and old_light in STOP_STATES
        yellow = crossing and old_light == "y" and not could_clear
        if crossing:
            self.signals_crossed += 1
            self.signal_index += 1
            self.previous_light = ""
        if self.signals:
            sumo.libsumo.simulationStep()
        self.refresh()
        self.red_wait_steps += int(old_light in STOP_STATES and 0 < old_d < 8 and v.speed < 0.3)
        width = self.plan.segment_widths[i]
        half_extent = (v.WIDTH * abs(math.cos(self.heading_error)) + v.LENGTH * abs(math.sin(self.heading_error))) / 2
        out = abs(self.lateral) + half_extent > width / 2
        if out or self.segment(old_s - 3.0) != self.segment(self.station + 3.0):
            out = any(abs(lateral) > self.plan.segment_widths[segment] / 2
                      for corner in vehicle_corners(v)
                      for _, lateral, segment in [self.project(corner, self.station)])
        wrong = math.cos(self.heading_error) <= 0
        collision = bool(v.crash_vehicle or v.crash_object or v.crash_human or v.crash_sidewalk or v.crash_building)
        failed = bool(out or wrong or collision or red or yellow)
        remaining = self.length - self.station
        endpoint = float(np.linalg.norm(v.position - self.points[-1]))
        passed_goal = (i == len(self.lengths) - 1
                       and float((v.position - self.points[-1]) @ self.directions[-1]) > self.finish_radius)
        failed |= passed_goal
        parked = remaining <= self.finish_radius and endpoint <= self.finish_radius and v.speed <= FINISH_SPEED_MPS
        self.goal_dwell_s = self.goal_dwell_s + DRIVE_DT_S if parked else 0.0
        arrived = bool(self.goal_dwell_s + 1e-6 >= FINISH_DWELL_S and not failed)
        overspeed = max(0.0, v.speed - self.speed_limit)
        self.had_overspeed |= overspeed > 0
        reward = (self.station - old_s) - DRIVE_DT_S * (0.2 * abs(self.lateral) + 2.0 * overspeed)
        reward = FAILURE_REWARD if failed else reward + ARRIVAL_REWARD * arrived
        self.step_info = dict(arrived=arrived, failed=failed, collision=collision, out_of_lane=bool(out),
                              wrong_way=bool(wrong), red_violation=bool(red), yellow_violation=bool(yellow),
                              had_overspeed=bool(self.had_overspeed), trip_m=self.station,
                              route_length_m=self.length, remaining_m=remaining, endpoint_distance_m=endpoint,
                              goal_overshoot=passed_goal, terminal_speed_mps=v.speed, goal_dwell_s=self.goal_dwell_s,
                              signals_crossed=self.signals_crossed, red_wait_steps=self.red_wait_steps, reward=reward)
        return info

    def reward_function(self, vehicle_id):
        return float(self.step_info.get("reward", 0)), self.step_info

    def done_function(self, vehicle_id):
        done = self.step_info.get("failed", False) or self.step_info.get("arrived", False)
        return bool(done), {"max_step": self.episode_lengths[vehicle_id] >= self.config["horizon"] and not done}

    def cost_function(self, vehicle_id):
        return 0.0, {}

    def close(self):
        try:
            if self.sumo_running:
                sumo.libsumo.close()
                self.sumo_running = False
        finally:
            super().close()


class RouteControls(torch.nn.Module):
    """Use the route bearing for steering and the speed and stop observations for throttle."""

    def __init__(self):
        super().__init__()
        self.steer = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(),
                                         torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
        self.pedal = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.Tanh(),
                                         torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))

    def forward(self, obs):
        bearing = obs[:, 3:4]
        steering = (self.steer(bearing) - self.steer(-bearing)) * 0.5
        pedal_inputs = obs[:, [2, 6, 7, 9, 10, 11, 12, 13]]
        return torch.cat((steering, self.pedal(pedal_inputs)), dim=1)


class RoutePolicy(SACPolicy):
    def make_actor(self, features_extractor=None):
        actor = super().make_actor(features_extractor)
        actor.mu = RouteControls().to(self.device)
        return actor




def collect_actions(env, model, rng, steps, *, corrections=False):
    """Teacher labels for every visited state; the teacher (plus noise) or the policy drives."""
    states, targets = [], []
    finished = True
    for i in range(steps):
        if finished:
            obs, _ = env.reset(seed=int(rng.integers(*DEMO_SEEDS)))
        target = env.teacher_action()
        states.append(obs.copy())
        targets.append(target.copy())
        if corrections:
            action, _ = model.predict(obs, deterministic=True)
        else:
            if finished or i % NOISE_HOLD_STEPS == 0:
                noise = rng.normal(scale=DEMO_NOISE_STD)
            action = np.clip(target + noise, -1, 1).astype(np.float32)
        next_obs, reward, ended, truncated, info = env.step(action)
        finished = imitation.record_transition(model, obs, next_obs, action, reward, ended, truncated, info)
        obs = next_obs
    return np.stack(states), np.stack(targets)


def imitation_batches(actor, states, targets, rng):
    """MSE on the squashed action plus a steering term in pre-tanh space; rare cases oversampled."""
    focus = [np.flatnonzero(mask) for mask in (
        abs(targets[:, 0]) > 0.68,   # sharp steering
        abs(targets[:, 0]) > 0.12,   # any steering
        states[:, 13] < 0.08,        # near the destination
        targets[:, 1] < -0.25,       # braking
        targets[:, 1] > 0.35,        # accelerating
    ) if mask.any()]
    everything = np.arange(len(targets))
    states = torch.from_numpy(states)
    targets = torch.from_numpy(targets)

    def loss():
        indices = imitation.balanced_indices(rng, everything, focus, TRAIN_BATCH)
        mean = actor.mu(states[indices])
        target = targets[indices]
        logit = torch.atanh(target[:, 0].clamp(-0.99, 0.99))
        return (torch.nn.functional.mse_loss(mean.tanh(), target) +
                0.1 * torch.nn.functional.smooth_l1_loss(mean[:, 0], logit))

    return loss


def train_route_driver(env, net, online_steps, options=None):
    plans = training_routes(net)
    env.set_routes(plans)
    model = SAC(RoutePolicy, env, learning_rate=SAC_LR, buffer_size=TEACHER_STEPS + CORRECTION_STEPS + online_steps,
                learning_starts=0, train_freq=4, gradient_steps=1, batch_size=TRAIN_BATCH,
                ent_coef="auto_0.01", policy_kwargs=dict(net_arch=dict(pi=[], qf=list(HIDDEN_UNITS))),
                seed=TRAIN_SEED, device="cpu")
    actor = model.actor
    torch.nn.init.zeros_(actor.log_std.weight)
    torch.nn.init.constant_(actor.log_std.bias, EXPLORATION_LOG_STD)
    rng = np.random.default_rng(TRAIN_SEED)
    loss = imitation.clone_with_corrections(
        lambda steps, corrections: collect_actions(env, model, rng, steps, corrections=corrections),
        lambda states, targets: imitation_batches(actor, states, targets, rng),
        torch.optim.Adam(actor.parameters(), lr=CLONE_LR),
        demo_steps=TEACHER_STEPS, correction_steps=CORRECTION_STEPS,
        clone_updates=CLONE_UPDATES, correction_updates=CORRECTION_UPDATES, label="decisions")
    imitation.learn_with_anchor(model, loss, online_steps, weight=ANCHOR_WEIGHT, actor_lr=SAC_ACTOR_LR,
                                reset_num_timesteps=True, options=options)
    print(f"Trained on {len(plans)} routes.")
    return model


def drive_route(env, plan, model, seed, render):
    env.set_route(plan)
    obs, _ = env.reset(seed=seed)
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, ended, truncated, info = env.step(action)
        if render:
            status = {"Remaining": f"{info['remaining_m']:.0f} m", "Speed": f"{env.vehicle.speed_km_h:.1f} km/h"}
            if env.signal_index < len(plan.signals):
                color = {"r": "red", "u": "red/yellow", "y": "yellow", "g": "green"}.get(env.light_state, env.light_state)
                status["Next signal"] = f"{color}, {env.dist_light:.0f} m"
            env.render(text=status)
        if ended or truncated:
            break
    failures = [k for k in ("collision", "out_of_lane", "wrong_way", "red_violation", "yellow_violation",
                            "goal_overshoot") if info.get(k)]
    if truncated:
        failures.append("timeout")
    outcome = "Arrived" if info["arrived"] else "Failed (" + ", ".join(failures or ["route incomplete"]) + ")"
    print(f"{outcome}. Travelled {info['trip_m']:.1f}/{plan.length_m:.1f} m; "
          f"distance to destination {info['endpoint_distance_m']:.2f} m; speed {env.vehicle.speed:.2f} m/s; "
          f"passed {info['signals_crossed']} signals.")
    return info["arrived"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, help="A SUMO .net.xml road network.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Train a route driver on this map.")
    mode.add_argument("--list", "--list-lanes", action="store_true", help="List passenger lane IDs.")
    cli.add_endpoint_arguments(parser)
    parser.add_argument("--plan-only", action="store_true", help="Print the chosen route and exit.")
    parser.add_argument("--render", action="store_true", help="Show the physical drive in MetaDrive.")
    parser.add_argument("--model", type=Path, default=PUBLISHED_POLICY)
    parser.add_argument("--output", type=Path, help="Checkpoint path for --train.")
    parser.add_argument("--steps", type=int, default=ONLINE_STEPS, help="Online SAC steps for training.")
    parser.add_argument("--seed", type=int, default=42, help="Initial signal phases and vehicle state for driving.")
    cli.add_batch_arguments(parser)
    cli.add_run_options(parser)
    args = parser.parse_args()
    args.map = args.map or (TRAIN_MAP if args.train else EXAMPLE_MAP)
    if not args.map.is_file():
        parser.error(f"Map file does not exist: {args.map}")
    explicit = cli.has_endpoints(args)
    if (args.pick or args.train or args.list) and explicit:
        parser.error("Choose a mode or a pair of endpoints.")
    if bool(args.output) != args.train or args.steps < 1:
        parser.error("Use --output with --train and choose a positive step count.")
    if args.train and (args.plan_only or args.render):
        parser.error("Use --plan-only and --render when selecting a route.")
    cli.check_batch_arguments(parser, args)
    if args.train and args.random:
        parser.error("--random is for driving; training uses its own route bank.")

    torch.set_num_threads(1)
    net = read_network(args.map)
    if args.list:
        print("\n".join(list_endpoints(net)))
        return 0
    if args.train:
        env = RouteEnv(args.map)
        try:
            options = cli.run_options(parser, args, "sac_route")
            cli.save_model(train_route_driver(env, net, args.steps, options), args.output, sys.modules[__name__])
        finally:
            env.close()
        return 0
    if args.random:
        if not args.model.is_file():
            parser.error(f"Driver checkpoint does not exist: {args.model}")
        model = SAC.load(args.model, device="cpu")
        env = RouteEnv(args.map, render=args.render)
        try:
            return 0 if cli.drive_random_routes(env, net, model, drive_route, args) == args.episodes else 1
        finally:
            env.close()
    plan = cli.choose_plan(parser, net, args, verbose=True)
    if plan is None:
        return 0
    print("Route: " + " -> ".join(plan.edge_ids))
    print(f"{plan.length_m:.1f} m, {len(plan.signals)} traffic signals.", flush=True)
    if args.plan_only:
        return 0
    if not args.model.is_file():
        parser.error(f"Driver checkpoint does not exist: {args.model}")
    model = SAC.load(args.model, device="cpu")
    env = RouteEnv(args.map, render=args.render)
    try:
        return 0 if drive_route(env, plan, model, args.seed, args.render) else 1
    finally:
        env.close()
