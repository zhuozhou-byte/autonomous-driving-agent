"""Train and evaluate PPO steering with route preview."""

from collections import Counter, deque
import json
from statistics import fmean, median
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from driving import paths
from driving.ppo import evaluate_maps as maps
from driving.ppo import stop_restart as sr

# Run
RUN_MODE = 'evaluate'
MODEL = paths.MODELS_DIR / 'ppo_route_steering.zip'
REPORT = paths.RESULTS_DIR / 'ppo_route_steering.json'
RESUME = True
SEED = 42

# Maps
TRAIN_FIRST_MAP = 100
TRAIN_MAP_COUNT = 40
TRAIN_LAYOUTS = ('C', 'X', 'C', 'X', 'XCX', 'SCS', 'XCX', 'XCX')
VALIDATION_MAPS = (200, 201)
VALIDATION_SCENARIO = 90000
SIGNAL_VALIDATION_SEEDS = (30024, 50096)
TEST_MAPS = (300, 301, 302)
TEST_SCENARIOS = tuple(range(81000, 81005))
CONTROL_FRESH_SEEDS = tuple(range(70000, 70100))

# Observation and reward
PREVIEW_M = (5.0, 10.0, 20.0)
SPEED_SCALE_KMH = 40.0
LATERAL_SCALE_M = 1.75
LATERAL_TARGET_M = 0.6
HEADING_TARGET_RAD = 0.25
PROGRESS_WEIGHT = 1.0
LATERAL_COST = 3.0
HEADING_COST = 1.0
STEERING_CHANGE_COST = 0.01
FAILURE_COST = 40.0
SUCCESS_REWARD = 20.0

# PPO
CHUNK_STEPS = 16384
TRAIN_CHUNKS = 8
ROLLOUT_STEPS = 2048
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.0003
GAMMA = 0.995
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENTROPY_COEF = 0.001
INITIAL_LOG_STD = -2.0
LAYERS = (64, 64)
PRINT_STEPS = 8192


class SteeringDriver:
    def __init__(self, base):
        self.base = base
        self.steering = 0.0

    def predict(self, observation, deterministic=True):
        action, state = self.base.predict(observation, deterministic=deterministic)
        action = action.copy()
        action[0] = self.steering
        return action, state


class SteeringEnv(gym.Env):
    def __init__(self, base, braking, stopping, layout, map_seed, training=False, control=False, sampler_seed=SEED):
        self.training = training
        self.map_seed = map_seed
        self.rng = np.random.default_rng(sampler_seed)
        self.driver = SteeringDriver(base)
        self.braking = braking
        with patch.object(sr.road, 'SignalIntersectionEnv', lambda **kwargs: maps.RouteMapEnv(
                layout, map_seed, control=control, map_count=TRAIN_MAP_COUNT if training else 1)):
            self.controller = sr.StopRestart(self.driver, stop_policy=stopping)
        self.sim = self.controller.sim
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (5 + 2 * len(PREVIEW_M),), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.training:
            self.sim.map_seed = self.map_seed + int(self.rng.integers(TRAIN_MAP_COUNT))
            seed = int(self.rng.integers(sr.road.TRAIN_SCENARIOS))
        self.residual_observation, info = self.controller.reset(seed=seed)
        self.last_signal = self.sim.signal_index
        return self.observe(), info

    def observe(self):
        sim, vehicle = self.sim, self.sim.env.vehicle
        distance, lateral = sim._position()
        heading = np.asarray(vehicle.heading)
        side = np.array([-heading[1], heading[0]])
        features = [vehicle.speed_km_h / SPEED_SCALE_KMH, lateral / LATERAL_SCALE_M,
                    heading @ sim.side, heading @ sim.direction, sim.last_action[0]]
        for lookahead in PREVIEW_M:
            target_s = min(distance + lookahead, sim.offsets[-1])
            index = min(int(np.searchsorted(sim.offsets, target_s, side='right') - 1), len(sim.lanes) - 1)
            target = sim.lanes[index].position(target_s - sim.offsets[index], 0)
            offset = target - np.asarray(vehicle.position)
            features.extend((offset @ heading / lookahead, offset @ side / lookahead))
        return np.clip(features, -1, 1).astype(np.float32)

    def step(self, action):
        sim = self.sim
        before_s = sim._position()[0]
        previous = float(sim.last_action[0])
        self.driver.steering = float(np.clip(action[0], -1, 1))
        correction = self.braking.predict(self.residual_observation, deterministic=True)[0] if self.controller.active else (0.0,)
        self.residual_observation, _, done, truncated, info = self.controller.step(correction)
        if sim.signal_index != self.last_signal:
            self.controller.last_color = None
            self.controller.yellow_stop = False
            self.controller.launch = self.controller.red_event = None
            self.controller.hold_ticks = 0
            self.residual_observation = self.controller.state()
            self.last_signal = sim.signal_index
        position, lateral = sim._position()
        heading = np.asarray(sim.env.vehicle.heading)
        heading_error = float(np.arctan2(heading @ sim.side, heading @ sim.direction))
        reward = PROGRESS_WEIGHT * (position - before_s)
        reward -= sim.dt * (LATERAL_COST * (lateral / LATERAL_TARGET_M) ** 2
                            + HEADING_COST * (heading_error / HEADING_TARGET_RAD) ** 2)
        reward -= STEERING_CHANGE_COST * (self.driver.steering - previous) ** 2
        if done or truncated:
            reward += SUCCESS_REWARD if info['is_success'] else -FAILURE_COST
        info.update(lateral_m=lateral, heading_error_rad=heading_error)
        return self.observe(), float(reward), done, truncated, info

    def close(self):
        self.controller.close()


def load_drivers():
    sr.torch.set_num_threads(sr.road.CPU_THREADS)
    return (sr.load_base(), PPO.load(sr.MODEL, device='cpu'), PPO.load(sr.SOURCE_MODEL, device='cpu'))


def evaluate(model, drivers, layout, map_seed, seeds, control=False):
    env = SteeringEnv(*drivers, layout, map_seed, control=control)
    rows = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            sim = env.sim
            route = sim.description()
            peak_lateral, peak_braking = 0.0, 0.0
            window = round(sr.BRAKING_WINDOW_S / sim.dt)
            speeds = deque([float(sim.env.vehicle.speed)], maxlen=window + 1)
            stopped_ticks, pending = 0, None
            releases = []
            while True:
                color = sim.signal_state()[0]
                action = model.predict(observation, deterministic=True)[0]
                observation, _, done, truncated, info = env.step(action)
                peak_lateral = max(peak_lateral, abs(info['lateral_m']))
                speeds.append(float(sim.env.vehicle.speed))
                if len(speeds) == window + 1:
                    peak_braking = max(peak_braking, (speeds[0] - speeds[-1]) / sr.BRAKING_WINDOW_S)
                stopped = sim.entry_seconds is None and sim.stop_distance() >= 0 and sim.env.vehicle.speed_km_h <= sr.road.STOPPED_SPEED_KMH
                if color == 'red':
                    stopped_ticks = stopped_ticks + 1 if stopped else 0
                    if sim.signal_state()[0] == 'green' and stopped_ticks * sim.dt >= sr.HOLD_SECONDS:
                        pending = dict(green_step=sim.steps, gap_m=sim.stop_distance(), restart_s=None)
                        releases.append(pending)
                else:
                    stopped_ticks = 0
                forward_kmh = max(0.0, float(np.asarray(sim.env.vehicle.velocity) @ sim.direction)) * sr.road.KMH_PER_MPS
                if pending is not None and color == 'green' and forward_kmh >= sr.RESTART_KMH:
                    pending['restart_s'] = round((sim.steps - pending['green_step']) * sim.dt, 3)
                    pending = None
                if sim.signal_state()[0] != 'green':
                    pending = None
                if done or truncated:
                    rows.append(dict(scenario_seed=seed, map_seed=map_seed, layout=layout,
                        outcome=info['outcome'], completion=info['route_completion'], seconds=info['seconds'],
                        red_violation=info['red_light_violation'], collision=info['collision'],
                        max_lateral_m=peak_lateral, peak_braking_mps2=peak_braking,
                        crossings=sim.crossings, route=route, releases=releases,
                        boundary=maps.boundary_details(sim)))
                    break
    finally:
        env.close()
    return rows


def summarize(rows):
    releases = [e for r in rows for e in r['releases']]
    delays = [e['restart_s'] for e in releases if e['restart_s'] is not None]
    return dict(episodes=len(rows), successes=sum(r['outcome'] == 'success' for r in rows),
        outcomes=dict(Counter(r['outcome'] for r in rows)),
        mean_completion=fmean(r['completion'] for r in rows), mean_seconds=fmean(r['seconds'] for r in rows),
        red_violations=sum(r['red_violation'] for r in rows), collisions=sum(r['collision'] for r in rows),
        stopped_at_green=len(releases), prompt_restarts=sum(d <= sr.PROMPT_SECONDS for d in delays),
        median_restart_s=median(delays) if delays else None,
        mean_peak_lateral_m=fmean(r['max_lateral_m'] for r in rows))


def validate(model, drivers):
    rows = []
    for layout in maps.LAYOUTS:
        for map_seed in VALIDATION_MAPS:
            rows.extend(evaluate(model, drivers, layout, map_seed, [VALIDATION_SCENARIO]))
    controls = evaluate(model, drivers, 'X', 0, SIGNAL_VALIDATION_SEEDS, control=True)
    summary = summarize(rows + controls)
    summary['signal_control'] = summarize(controls)
    return summary


def score(summary):
    control = summary['signal_control']
    preserved = (control['successes'] == control['episodes']
                 and control['stopped_at_green'] >= len(SIGNAL_VALIDATION_SEEDS)
                 and control['prompt_restarts'] == control['stopped_at_green'])
    return (preserved, summary['successes'], -summary['red_violations'], summary['mean_completion'],
            -summary['mean_peak_lateral_m'], -summary['mean_seconds'])


class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps % PRINT_STEPS == 0:
            print(f'Training steps: {self.num_timesteps:,}', flush=True)
        return True


def train(drivers):
    model = PPO.load(MODEL, device='cpu', learning_rate=LEARNING_RATE, n_steps=ROLLOUT_STEPS,
        batch_size=BATCH_SIZE, n_epochs=EPOCHS, gamma=GAMMA, gae_lambda=GAE_LAMBDA,
        clip_range=CLIP_RANGE, ent_coef=ENTROPY_COEF) if RESUME and MODEL.exists() else None
    history = list(getattr(model, 'training_history', []))
    if model is not None and REPORT.exists():
        previous = json.loads(REPORT.read_text())
        if previous.get('sha256') == maps.digest(MODEL):
            history = previous.get('training', history)
    resume_steps = model.num_timesteps if model is not None else 0
    best = score(validate(model, drivers)) if model is not None else None
    for chunk in range(TRAIN_CHUNKS):
        layout = TRAIN_LAYOUTS[chunk % len(TRAIN_LAYOUTS)]
        env = SteeringEnv(*drivers, layout, TRAIN_FIRST_MAP, training=True,
                          sampler_seed=SEED + chunk + resume_steps // CHUNK_STEPS)
        try:
            if model is None:
                model = PPO('MlpPolicy', env, learning_rate=LEARNING_RATE, n_steps=ROLLOUT_STEPS,
                    batch_size=BATCH_SIZE, n_epochs=EPOCHS, gamma=GAMMA, gae_lambda=GAE_LAMBDA,
                    clip_range=CLIP_RANGE, ent_coef=ENTROPY_COEF, seed=SEED, device='cpu', verbose=0,
                    policy_kwargs=dict(net_arch=dict(pi=list(LAYERS), vf=list(LAYERS)), log_std_init=INITIAL_LOG_STD))
            else:
                model.set_env(env, force_reset=True)
            model.learn(total_timesteps=CHUNK_STEPS, reset_num_timesteps=False, callback=Progress())
        finally:
            env.close()
        summary = validate(model, drivers)
        selected = best is None or score(summary) > best
        history.append(dict(steps=model.num_timesteps, resume_steps=resume_steps, layout=layout, selected=selected, validation=summary))
        if selected:
            best = score(summary)
            model.route_preview_m = PREVIEW_M
            model.driver_hashes = {p.name: maps.digest(p) for p in (sr.BASE_MODEL, sr.MODEL, sr.SOURCE_MODEL)}
            model.training_maps = [TRAIN_FIRST_MAP, TRAIN_FIRST_MAP + TRAIN_MAP_COUNT - 1]
            model.training_history = history
            model.save(MODEL)
        print('VALIDATION ' + json.dumps(history[-1]), flush=True)
        REPORT.write_text(json.dumps(dict(training=history), indent=2) + '\n', encoding='utf-8')
    return history


def main():
    drivers = load_drivers()
    history = train(drivers) if RUN_MODE == 'train' else (
        json.loads(REPORT.read_text()).get('training', []) if REPORT.exists() else [])
    model = PPO.load(MODEL, device='cpu')
    assert all(maps.digest(paths.MODELS_DIR / name) == value for name, value in model.driver_hashes.items())
    suites = {}
    for group, map_seeds, scenario_seeds in (
            ('regression', maps.MAP_SEEDS, maps.SCENARIO_SEEDS), ('unseen', TEST_MAPS, TEST_SCENARIOS)):
        for layout in maps.LAYOUTS:
            rows = []
            for map_seed in map_seeds:
                rows.extend(evaluate(model, drivers, layout, map_seed, scenario_seeds))
            suites[f'{group}_{layout}'] = dict(summary=summarize(rows), episodes=rows)
            print(group, layout, json.dumps(summarize(rows)), flush=True)
    controls = evaluate(model, drivers, 'X', 0, sr.REGRESSION_SEEDS, control=True)
    suites['signals'] = dict(summary=summarize(controls), episodes=controls)
    print('SIGNALS ' + json.dumps(summarize(controls)), flush=True)
    fresh_controls = evaluate(model, drivers, 'X', 0, CONTROL_FRESH_SEEDS, control=True)
    suites['signals_fresh'] = dict(summary=summarize(fresh_controls), episodes=fresh_controls)
    print('SIGNALS_FRESH ' + json.dumps(summarize(fresh_controls)), flush=True)
    report = dict(model=MODEL.name, sha256=maps.digest(MODEL), driver_hashes=model.driver_hashes,
        algorithm='PPO steering with frozen PPO longitudinal policies', preview_m=PREVIEW_M,
        selected_training_steps=int(model.num_timesteps),
        training=history or getattr(model, 'training_history', []), suites=suites,
        source_sha256=maps.digest(paths.PROJECT_DIR / 'src/driving/ppo/route_steering.py'))
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('SAVED ' + str(REPORT), flush=True)


if __name__ == '__main__':
    main()
