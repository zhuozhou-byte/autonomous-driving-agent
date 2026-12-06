"""Warm-start and fine-tune a short-preview PPO steering policy."""

import argparse
import json
from pathlib import Path

from driving.ppo import sumo_eval as ev
from driving.ppo import sumo_steering as corner
from driving import paths
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

OUTPUT = paths.RESULTS_DIR / 'ppo_sumo_training'
MODEL = paths.MODELS_DIR / 'ppo_sumo_steering.zip'
SEED = 619
CLONE_UPDATES = 6000
CLONE_BATCH = 512
CLONE_RATE = 0.0005
PPO_STEPS = 8192
PPO_RATE = 0.000015
PPO_ROLLOUT = 1024
PPO_BATCH = 128
PPO_EPOCHS = 4
PPO_LOG_STD = -3.5
TRAIN_SEEDS = (160000, 160999)
TRAIN_MAP = 'sumo_small.net.xml'
PROGRESS_REWARD = 1.0
BOUNDARY_COST = 12.0
ACTION_CHANGE_COST = 0.02
GUIDANCE_COST = 2.0
SUCCESS_REWARD = 20.0
FAILURE_COST = 50.0


class SpaceEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (11,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (1,), np.float32)


class ActionHolder:
    action = 0.0

    def predict(self, observation, deterministic=True):
        return np.array([self.action], np.float32), None


class TrainingEnv(SpaceEnv):
    def __init__(self):
        self.physical = ev.PhysicalEnv(ev.MAP_DIR / TRAIN_MAP, 'none')
        self.pedal = ev.PPO.load(ev.ppo.MODEL, device='cpu')
        self.holder = ActionHolder()
        self.rng = np.random.default_rng(SEED)
        self.ends = ('north', 'east', 'south', 'west')
        self.rows = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        start, end = self.rng.choice(self.ends, 2, replace=False)
        plan = ev.route.plan_route(self.physical.net, start+'_in_0', end+'_out_0',
            start_offset=float(self.rng.uniform(25, 45)), end_offset=25.0)
        sim = ev.SumoSimulation(self.physical, plan)
        self.controller = ev.ppo.TrafficEnv(self.holder, simulation=sim,
            steering_observer=corner.observe, speed_limiter=corner.curve_speed)
        self.pedal_obs, info = self.controller.reset(seed=int(self.rng.integers(*TRAIN_SEEDS)))
        self.episode_return = 0.0
        return corner.observe(self.controller), info

    def step(self, action):
        controller, sim = self.controller, self.controller.sim
        previous = self.holder.action
        self.holder.action = float(np.clip(action[0], -1, 1))
        expected = float(corner.teacher(corner.observe(controller)))
        station = sim._position()[0]
        pedal = self.pedal.predict(self.pedal_obs, deterministic=True)[0]
        self.pedal_obs, _, done, truncated, info = controller.step(pedal)
        reward = PROGRESS_REWARD * (sim._position()[0] - station)
        margin = max(0.0, info['boundary_excess_m'] + 0.25)
        reward -= ev.DT * (BOUNDARY_COST*margin*margin + GUIDANCE_COST*(self.holder.action-expected)**2)
        reward -= ACTION_CHANGE_COST * (self.holder.action-previous)**2
        if done or truncated:
            reward += SUCCESS_REWARD if info['is_success'] else -FAILURE_COST
            self.rows.append(dict(seed=sim.scenario_seed, outcome=info['outcome'],
                completion=info['route_completion'], seconds=info['seconds']))
        self.episode_return += reward
        return corner.observe(controller), float(reward), done, truncated, info

    def close(self):
        self.physical.close()


def clone():
    policy = ev.PPO('MlpPolicy', SpaceEnv(), learning_rate=PPO_RATE, n_steps=PPO_ROLLOUT,
        batch_size=PPO_BATCH, n_epochs=PPO_EPOCHS, gamma=0.995, seed=SEED, device='cpu',
        policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=PPO_LOG_STD))
    parameters = list(policy.policy.mlp_extractor.policy_net.parameters()) + list(policy.policy.action_net.parameters())
    optimizer = torch.optim.Adam(parameters, lr=CLONE_RATE)
    rng = np.random.default_rng(SEED)
    for step in range(CLONE_UPDATES):
        obs = rng.uniform(-1, 1, (CLONE_BATCH, 11)).astype(np.float32)
        angle = rng.uniform(-1.3, 1.3, CLONE_BATCH)
        angle[:CLONE_BATCH//2] = rng.normal(0, 0.08, CLONE_BATCH//2)
        radius = rng.uniform(0.3, 0.8, CLONE_BATCH)
        obs[:, 5], obs[:, 6] = radius*np.cos(angle), radius*np.sin(angle)
        target = torch.tensor(corner.teacher(obs), dtype=torch.float32).reshape(-1, 1)
        predicted = policy.policy.get_distribution(torch.from_numpy(obs)).distribution.mean
        loss = ((predicted-target)**2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step+1) % 1000 == 0:
            print('CLONE', step+1, float(loss.detach()), flush=True)
    policy.route_preview_m = corner.PREVIEW_M
    policy.clone_updates = CLONE_UPDATES
    policy.save(OUTPUT / 'ppo_sumo_steering_bc.zip')
    return policy


class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps % 1024 == 0:
            print('PPO', self.num_timesteps, flush=True)
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clone-only', action='store_true')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ev.route.DRIVE_DT_S = ev.DT
    ev.route.SPAWN_SPEED_MPS = (0.0, 20.0/3.6)
    ev.route.MAX_SPAWN_LATERAL_M = 0.0
    OUTPUT.mkdir(parents=True, exist_ok=True)
    policy = ev.PPO.load(args.resume, device='cpu') if args.resume else clone()
    if args.clone_only:
        return
    env = TrainingEnv()
    try:
        policy.set_env(env)
        policy.learn(PPO_STEPS, callback=Progress(), reset_num_timesteps=False)
        policy.save(MODEL)
        (OUTPUT / 'training.json').write_text(json.dumps(dict(algorithm='PPO', clone_updates=CLONE_UPDATES,
            ppo_steps=policy.num_timesteps, map=TRAIN_MAP, seeds=TRAIN_SEEDS, episodes=env.rows), indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
