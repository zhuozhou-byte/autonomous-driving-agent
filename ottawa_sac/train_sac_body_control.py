"""Train an SAC steering residual on corners from the nine Ottawa development routes.

The checkpoint includes its training configuration and source hashes. Optional
--report and --checkpoint-every explicitly enable additional training artifacts.
The original actor, pedal and exploration distribution are frozen.
Training reward = original reward - weight * dt * clip((margin-clearance)/margin,
0, 1)**2, except failed steps keep their original penalty. Clearance is the minimum
signed distance from the four vehicle corners to their original lane boundaries.
Evaluation rewards, signals, geometry and termination rules are not modified.
"""

import argparse
import copy
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from collections import Counter

import train_sac_city_traffic as city
from ottawa_centretown.experiments import ottawa_env as ottawa
from stable_baselines3.common.callbacks import BaseCallback

np, torch, SAC, route = city.np, city.torch, city.SAC, city.route
ROOT = Path(__file__).resolve().parent
DEVELOPMENT_ROUTES = ottawa.EXPERIMENT_DIR / "routes/initial_test_routes.json"
BASE_MODEL = ROOT / "models/sac_steering_calibrated.zip"
RESIDUAL_LIMIT = 0.20
RESIDUAL_HIDDEN = 32
MIRROR = (-1., -1., 1., -1., -1., -1.)
CURVATURE_THRESHOLD = 0.04
CORNER_SEPARATION_M = 8.0
APPROACH_M = 22.0
EXIT_M = 26.0
MIN_WINDOW_M = 25.0
CLEARANCE_MARGIN_M = 0.20
CLEARANCE_WEIGHT = 1.0
LEARNING_RATE = 0.0001
BATCH_SIZE = 64
BUFFER_SIZE = 50_000
TRAIN_FREQUENCY = 4
WARMUP_STEPS = 256
PROGRESS_INTERVAL = 1000
DEFAULT_SEED = 7301
RUNTIME_FILES = ("train_sac_route.py", "train_sac_route_traffic.py", "train_sac_city_traffic.py",
                 "train_sac_dense_traffic.py", "train_sac_signals.py", "merge_geometry.py")
FAILURE_KEYS = ("collision", "out_of_lane", "wrong_way", "red_violation", "yellow_violation",
                "goal_overshoot", "yield_violation", "following_violation", "headway_violation", "had_overspeed")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class BodyControls(city.CityControls):
    """An odd steering correction; speed remains even under left/right reflection."""

    def __init__(self):
        super().__init__()
        self.residual = torch.nn.Sequential(
            torch.nn.Linear(6, RESIDUAL_HIDDEN), torch.nn.Tanh(),
            torch.nn.Linear(RESIDUAL_HIDDEN, RESIDUAL_HIDDEN), torch.nn.Tanh(),
            torch.nn.Linear(RESIDUAL_HIDDEN, 1, bias=False))
        torch.nn.init.zeros_(self.residual[-1].weight)
        self.register_buffer("mirror", torch.tensor(MIRROR))

    def correction(self, obs):
        inputs = obs[:, :6]
        odd = (self.residual(inputs) - self.residual(inputs * self.mirror)) * 0.5
        return RESIDUAL_LIMIT * odd.tanh()

    def forward(self, obs):
        inherited = super().forward(obs)
        return torch.cat((inherited[:, :1] + self.correction(obs), inherited[:, 1:]), dim=1)


class BodyPolicy(city.CityPolicy):
    def make_actor(self, features_extractor=None):
        actor = super().make_actor(features_extractor)
        actor.mu = BodyControls().to(self.device)
        actor.requires_grad_(False)
        actor.mu.residual.requires_grad_(True)
        return actor

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.actor.optimizer = self.optimizer_class(
            self.actor.mu.residual.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class BodySAC(SAC):
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # Fill a new replay buffer using the inherited stochastic policy.
        return super()._sample_action(learning_starts=0, action_noise=action_noise, n_envs=n_envs)


def upgrade_model(checkpoint, env, seed, warmup_steps=WARMUP_STEPS):
    """Copy baseline weights without copying its incompatible actor optimizer."""
    baseline = SAC.load(checkpoint, device="cpu")
    if isinstance(baseline.actor.mu, BodyControls):
        model = BodySAC.load(checkpoint, env=env, device="cpu", seed=seed)
        model.learning_starts = model.num_timesteps + warmup_steps
        return model, baseline
    if baseline.observation_space.shape != (24,) or type(baseline.actor.mu) is not city.CityControls:
        raise ValueError("Expected the original 24-input CityControls checkpoint.")
    kwargs = copy.deepcopy(baseline.policy_kwargs)
    if kwargs.get("use_sde") or kwargs.get("share_features_extractor") or kwargs["net_arch"]["pi"]:
        raise ValueError("The residual requires an unshared, flat SAC actor without gSDE.")
    model = BodySAC(BodyPolicy, env, policy_kwargs=kwargs, learning_rate=LEARNING_RATE,
                learning_starts=warmup_steps, buffer_size=BUFFER_SIZE, batch_size=BATCH_SIZE,
                train_freq=TRAIN_FREQUENCY, gradient_steps=1, ent_coef="auto_0.01",
                gamma=baseline.gamma, tau=baseline.tau, seed=seed, device="cpu", verbose=0)
    missing, unexpected = model.actor.load_state_dict(baseline.actor.state_dict(), strict=False)
    if unexpected or any(not (name.startswith("mu.residual.") or name == "mu.mirror") for name in missing):
        raise RuntimeError(f"Unexpected actor migration: {missing}, {unexpected}")
    model.critic.load_state_dict(baseline.critic.state_dict())
    model.critic_target.load_state_dict(baseline.critic_target.state_dict())
    model.body_control_parent_timesteps = baseline.num_timesteps
    model.body_control_parent_updates = baseline._n_updates
    return model, baseline


@dataclass
class CornerWindow:
    route_id: str
    source_start_m: float
    source_end_m: float
    corner_m: float
    plan: route.RoutePlan


def clip_plan(plan, start, end):
    """Clip original segments exactly, including their widths and signal stations."""
    lengths = np.linalg.norm(np.diff(plan.points, axis=0), axis=1)
    stations = np.r_[0., lengths.cumsum()]
    if not 0 <= start < end <= stations[-1] + 1e-8:
        raise ValueError("The window must lie inside its source route.")
    end = min(float(end), float(stations[-1]))
    cuts = np.r_[start, stations[(stations > start + 1e-8) & (stations < end - 1e-8)], end]
    points = np.column_stack([np.interp(cuts, stations, plan.points[:, axis]) for axis in range(2)])
    indices = np.searchsorted(stations, (cuts[:-1] + cuts[1:]) / 2, side="right") - 1
    signals = tuple((s - start, tls, link) for s, tls, link in plan.signals if start < s <= end)
    changes = tuple((max(a, start) - start, min(b, end) - start, first, last)
                    for a, b, first, last in plan.lane_changes if a < end and b > start)
    return replace(plan, points=points, segment_speeds=np.asarray(plan.segment_speeds)[indices].copy(),
                   segment_widths=np.asarray(plan.segment_widths)[indices].copy(),
                   length_m=float(end - start), signals=signals, lane_changes=changes)


def corner_windows(route_id, plan):
    vectors = np.diff(plan.points, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    stations = np.r_[0., lengths.cumsum()]
    angles = np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0]))
    curvature = np.diff(angles) / (0.5 * (lengths[:-1] + lengths[1:]))
    sharp = np.flatnonzero(abs(curvature) >= CURVATURE_THRESHOLD)
    groups = np.split(sharp, np.flatnonzero(np.diff(stations[sharp + 1]) > CORNER_SEPARATION_M) + 1)
    windows = []
    for group in groups:
        if not len(group):
            continue
        corner = float(stations[group[np.argmax(abs(curvature[group]))] + 1])
        start, end = max(0., corner - APPROACH_M), min(float(stations[-1]), corner + EXIT_M)
        if end - start >= MIN_WINDOW_M:
            windows.append(CornerWindow(route_id, start, end, corner, clip_plan(plan, start, end)))
    return windows


def clearance_penalty(clearance, weight=CLEARANCE_WEIGHT):
    fraction = float(np.clip((CLEARANCE_MARGIN_M - clearance) / CLEARANCE_MARGIN_M, 0., 1.))
    return weight * route.DRIVE_DT_S * fraction**2


class BodyWindowEnv(ottawa.OttawaEnv):
    """Development-only corner curriculum; the production environment is untouched."""

    def __init__(self, seed=DEFAULT_SEED, clearance_weight=CLEARANCE_WEIGHT):
        data = ottawa.read_json(DEVELOPMENT_ROUTES)
        saved = data["routes"]
        if len(saved) != 9 or any(not row["route_id"].startswith("dev_") for row in saved):
            raise ValueError("Expected nine development routes, never the fixed test route set.")
        super().__init__(route_id=saved[0]["route_id"], traffic="none")
        try:
            self.windows = []
            self.rejected_routes = []
            for row in saved:
                try:
                    plan = ottawa.plan_saved_route(self.net, row["edges"], start_offset=5.)
                except ValueError as error:
                    self.rejected_routes.append(dict(route_id=row["route_id"], reason=str(error)))
                    continue
                self.windows.extend(corner_windows(row["route_id"], plan))
            if not self.windows:
                raise ValueError("No development-route corners passed the curvature threshold.")
            self.config["force_destroy"] = True
            self.curriculum_rng = np.random.default_rng(seed)
            self.window_order = []
            self.window_history = []
            self.completed_windows = []
            self.clearance_weight = clearance_weight
        except Exception:
            self.close()
            raise

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.curriculum_rng = np.random.default_rng(seed)
            self.window_order = []
        if not self.window_order:
            self.window_order = self.curriculum_rng.permutation(len(self.windows)).tolist()
        self.window_index = self.window_order.pop()
        self.window = self.windows[self.window_index]
        self.window_history.append(self.window_index)
        self.set_route(self.window.plan)
        if self.sumo_running:
            city.junction.libsumo.close()
            self.sumo_running = False
        episode_seed = int(self.curriculum_rng.integers(100_000, 400_000))
        return super().reset(seed=episode_seed, options=options)

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        clearance = min(self.plan.segment_widths[index] / 2 - abs(lateral)
                        for point in city.junction.vehicle_corners(self.vehicle)
                        for _, lateral, index in [self.project(point, self.station)])
        penalty = 0. if info.get("failed") else clearance_penalty(clearance, self.clearance_weight)
        info = dict(info, base_reward=float(reward), body_clearance_m=float(clearance),
                    body_clearance_penalty=float(penalty))
        if terminated or truncated:
            self.completed_windows.append(dict(window=self.window_index, route_id=self.window.route_id,
                                               arrived=bool(info.get("arrived")),
                                               failed=bool(info.get("failed")), truncated=bool(truncated),
                                               steps=int(self.episode_lengths["default_agent"]),
                                               failures=[key for key in FAILURE_KEYS if info.get(key)]))
        return observation, reward - penalty, terminated, truncated, info


def frozen_state(model):
    return {name: value.detach().clone() for name, value in model.actor.state_dict().items()
            if not name.startswith("mu.residual.")}


def assert_frozen(model, before):
    changed = [name for name, value in before.items() if not torch.equal(value, model.actor.state_dict()[name])]
    if changed:
        raise RuntimeError(f"Frozen actor parameters changed: {changed}")
    trainable = {id(value) for value in model.actor.parameters() if value.requires_grad}
    optimized = {id(value) for group in model.actor.optimizer.param_groups for value in group["params"]}
    expected = {id(value) for value in model.actor.mu.residual.parameters()}
    if trainable != expected or optimized != expected:
        raise RuntimeError("Only residual parameters may appear in the actor optimizer.")


class TrainingAudit(BaseCallback):
    def __init__(self, env, report, report_path, output, checkpoint_every, frozen):
        super().__init__()
        self.env, self.report, self.report_path = env, report, report_path
        self.output, self.checkpoint_every, self.frozen = output, checkpoint_every, frozen
        self.episode_count = 0

    def update_report(self):
        outcomes = self.env.completed_windows
        self.report.update(residual_steps_total=self.model.num_timesteps,
                           residual_updates_total=self.model._n_updates,
                           new_residual_steps=self.model.num_timesteps - self.report["starting_residual_steps"],
                           new_residual_updates=self.model._n_updates - self.report["starting_residual_updates"],
                           windows_started=len(self.env.window_history), completed_windows=outcomes,
                           arrivals=sum(row["arrived"] for row in outcomes),
                           failures=sum(row["failed"] for row in outcomes),
                           timeouts=sum(row["truncated"] for row in outcomes),
                           failure_counts=dict(Counter(key for row in outcomes for key in row["failures"])))
        self.model.body_control_training = copy.deepcopy(self.report)

    def write_report(self):
        if self.report_path is not None:
            self.report_path.parent.mkdir(parents=True, exist_ok=True)
            self.report_path.write_text(json.dumps(self.report, indent=2, allow_nan=False), encoding="utf-8")

    def _on_step(self):
        completed = len(self.env.completed_windows) != self.episode_count
        self.episode_count = len(self.env.completed_windows)
        checkpoint = self.checkpoint_every and self.n_calls % self.checkpoint_every == 0
        progress = self.n_calls % PROGRESS_INTERVAL == 0
        if completed or checkpoint or progress:
            self.update_report()
            if checkpoint:
                assert_frozen(self.model, self.frozen)
                path = self.output.with_name(f"{self.output.stem}_{self.num_timesteps:08d}_steps.zip")
                if path.exists():
                    raise FileExistsError(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(path)
                self.report["intermediate_checkpoints"].append(dict(path=str(path), sha256=digest(path),
                                                                 residual_steps=self.num_timesteps))
            self.write_report()
            if progress:
                print(f"PROGRESS {self.n_calls} new steps | {self.report['arrivals']} arrivals | "
                      f"{self.report['failures']} failures | {self.report['failure_counts']}", flush=True)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", required=True, type=int, help="SAC rollout steps; zero only upgrades the checkpoint")
    parser.add_argument("--output", required=True, type=Path, help="New checkpoint .zip; existing files are refused")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--checkpoint", type=Path, default=BASE_MODEL)
    parser.add_argument("--clearance-weight", type=float, default=CLEARANCE_WEIGHT)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Save intermediate checkpoints every N new steps")
    parser.add_argument("--report", type=Path, help="Explicit JSON training audit output")
    args = parser.parse_args()
    if min(args.steps, args.warmup_steps, args.checkpoint_every) < 0 or not np.isfinite(args.clearance_weight) or args.clearance_weight < 0:
        parser.error("Steps and clearance weight must be nonnegative and finite.")
    if args.output.suffix.lower() != ".zip" or args.output.exists():
        parser.error("Choose a new output filename ending in .zip.")
    if args.steps and args.steps <= args.warmup_steps:
        parser.error("Training steps must exceed warmup steps; use --steps 0 for an upgrade only.")
    if args.report is not None and (args.report.exists() or args.report.resolve() == args.output.resolve()):
        parser.error("Choose a new report path distinct from the model output.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source_paths = [ROOT / name for name in RUNTIME_FILES]
    source_paths += [Path(__file__), Path(ottawa.__file__)]
    sources = {str(path.relative_to(ROOT)): digest(path) for path in source_paths}
    env = BodyWindowEnv(seed=args.seed, clearance_weight=args.clearance_weight)
    try:
        model, baseline = upgrade_model(args.checkpoint, env, args.seed, args.warmup_steps)
        observations = np.random.default_rng(args.seed).uniform(-1., 1., (512, 24)).astype(np.float32)
        inherited_actions = baseline.predict(observations, deterministic=True)[0]
        if not np.array_equal(inherited_actions, model.predict(observations, deterministic=True)[0]):
            raise RuntimeError("The zero-initialized residual changed baseline actions.")
        before = frozen_state(model)
        residual_before = {name: value.clone() for name, value in model.actor.mu.residual.state_dict().items()}
        critic_before = {name: value.clone() for name, value in model.critic.state_dict().items()}
        with torch.no_grad():
            _, log_std, _ = baseline.actor.get_action_dist_params(torch.from_numpy(observations))
        report = dict(status="running", requested_steps=args.steps, seed=args.seed,
                      starting_residual_steps=model.num_timesteps, starting_residual_updates=model._n_updates,
                      parent_timesteps=model.body_control_parent_timesteps,
                      parent_updates=model.body_control_parent_updates,
                      inherited_actor_log_std=dict(min=float(log_std.min()), mean=float(log_std.mean()), max=float(log_std.max())),
                      residual_limit=RESIDUAL_LIMIT, clearance_weight=args.clearance_weight,
                      clearance_margin_m=CLEARANCE_MARGIN_M, warmup_steps=args.warmup_steps,
                      window_count=len(env.windows), intermediate_checkpoints=[],
                      development_route_ids=sorted({window.route_id for window in env.windows}),
                      rejected_development_routes=env.rejected_routes,
                      checkpoint_sha256=digest(args.checkpoint), development_routes_sha256=digest(DEVELOPMENT_ROUTES),
                      map_sha256=digest(env.map_path), source_sha256=sources)
        audit = TrainingAudit(env, report, args.report, args.output, args.checkpoint_every, before)
        audit.init_callback(model)
        audit.update_report()
        audit.write_report()
        print(f"CURRICULUM {len(env.windows)} corners from {len(report['development_route_ids'])} "
              f"feasible development routes; rejected={env.rejected_routes}", flush=True)
        print(f"INHERITED LOG_STD {report['inherited_actor_log_std']}", flush=True)
        if args.steps:
            model.learn(total_timesteps=args.steps, reset_num_timesteps=False, callback=audit)
        assert_frozen(model, before)
        learned_actions = model.predict(observations, deterministic=True)[0]
        if not np.array_equal(inherited_actions[:, 1], learned_actions[:, 1]):
            raise RuntimeError("The pedal changed after residual training.")
        residual_changed = any(not torch.equal(value, model.actor.mu.residual.state_dict()[name])
                               for name, value in residual_before.items())
        critic_changed = any(not torch.equal(value, model.critic.state_dict()[name])
                             for name, value in critic_before.items())
        if args.steps and not (residual_changed and critic_changed):
            raise RuntimeError("SAC did not update both the residual and critics.")
        for filename, checksum in sources.items():
            if digest(ROOT / filename) != checksum:
                raise RuntimeError(f"Source changed during training: {filename}")
        audit.update_report()
        report.update(status="complete", residual_changed=residual_changed, critic_changed=critic_changed,
                      frozen_actor_unchanged=True, pedal_unchanged=True, initial_actions_exact=True)
        model.body_control_training = copy.deepcopy(report)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.output)
        restored = SAC.load(args.output, device="cpu")
        assert_frozen(restored, before)
        if not np.array_equal(learned_actions, restored.predict(observations, deterministic=True)[0]):
            raise RuntimeError("Checkpoint reload changed predictions.")
        report.update(reload_predictions_exact=True, output_sha256=digest(args.output))
        audit.write_report()
        print(json.dumps(report, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    from train_sac_body_control import main as run
    run()
