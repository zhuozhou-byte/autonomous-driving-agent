"""Supervised calibration of a SAC steering head; no environment or RL training."""

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path

import train_sac_dense_traffic as dense

ROOT = Path(__file__).resolve().parent
SEED = 260618
TRAIN_SAMPLES = 8192
EVALUATION_SAMPLES = 16385
BATCH_SIZE = 512
UPDATES = 5000
LEARNING_RATE = 1e-3
FINAL_LEARNING_RATE = 1e-4
STEERING_PREFIX = "actor.mu.steer."


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models/sac_dense_traffic.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "models/sac_steering_calibrated.zip")
    parser.add_argument("--report", type=Path, default=ROOT / "diagnostics/steering_calibration.json")
    args = parser.parse_args()
    torch = dense.torch
    np = dense.np
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    vehicle = dense.junction.DefaultVehicle
    steering_space = vehicle.PARAMETER_SPACE.spaces["max_steering"]
    assert np.array_equal(steering_space.low, steering_space.high)
    max_steering_deg = float(steering_space.low.item())
    wheelbase = float(vehicle.FRONT_WHEELBASE + vehicle.REAR_WHEELBASE)
    preview = float(dense.route.PREVIEW_M[0])
    model = dense.SAC.load(args.model, device="cpu")
    model.policy.set_training_mode(False)
    original = {name: value.detach().clone() for name, value in model.policy.state_dict().items()}
    initial_steps, initial_updates = model.num_timesteps, model._n_updates
    model.policy.requires_grad_(False)
    head = model.actor.mu.steer
    head.requires_grad_(True)

    evaluation = torch.linspace(-1.0, 1.0, EVALUATION_SAMPLES).reshape(-1, 1)
    training = (-1.0 + 2.0 * (np.arange(TRAIN_SAMPLES) + rng.random(TRAIN_SAMPLES)) / TRAIN_SAMPLES).astype(np.float32)
    while np.isin(training, evaluation.numpy()).any():
        overlap = np.flatnonzero(np.isin(training, evaluation.numpy()))
        training[overlap] = -1.0 + 2.0 * (overlap + rng.random(len(overlap))) / TRAIN_SAMPLES
    bearings = torch.from_numpy(training[:, None])

    def teacher(values):
        return (torch.atan(2.0 * wheelbase * values / preview) / math.radians(max_steering_deg)).clamp(-1.0, 1.0)

    def prediction(values):
        return ((head(values) - head(-values)) * 0.5).tanh()

    def errors():
        with torch.no_grad():
            target = teacher(evaluation)
            error = prediction(evaluation) - target
            unsaturated = target.abs() <= 0.95
            return dict(max_abs_error=float(error.abs().max()), rms_error=float(error.square().mean().sqrt()),
                        unsaturated_max_abs_error=float(error[unsaturated].abs().max()),
                        unsaturated_rms_error=float(error[unsaturated].square().mean().sqrt()))

    before = errors()
    targets = teacher(bearings)
    optimizer = torch.optim.Adam(head.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=UPDATES, eta_min=FINAL_LEARNING_RATE)
    for step in range(UPDATES):
        indices = torch.from_numpy(rng.integers(0, TRAIN_SAMPLES, BATCH_SIZE))
        loss = torch.nn.functional.mse_loss(prediction(bearings[indices]), targets[indices])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if (step + 1) % 1000 == 0:
            print("CALIBRATION", step + 1, "training_mse", float(loss.detach()), flush=True)

    after = errors()
    changed = [name for name, value in model.policy.state_dict().items() if not torch.equal(value, original[name])]
    assert changed and all(name.startswith(STEERING_PREFIX) for name in changed), changed
    assert model.num_timesteps == initial_steps and model._n_updates == initial_updates
    assert after["rms_error"] < before["rms_error"] and after["max_abs_error"] < before["max_abs_error"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    reloaded = dense.SAC.load(args.output, device="cpu")
    assert all(torch.equal(value, reloaded.policy.state_dict()[name]) for name, value in model.policy.state_dict().items())
    assert all(torch.equal(value, original[name]) for name, value in reloaded.policy.state_dict().items()
               if not name.startswith(STEERING_PREFIX))

    report = dict(method="supervised_steering_calibration", reinforcement_learning_updates=0,
                  model_file=str(args.output), baseline_file=str(args.model), baseline_sha256=digest(args.model),
                  model_sha256=digest(args.output), script_sha256=digest(__file__),
                  teacher_source_sha256=digest(inspect.getfile(dense.route.RouteEnv)),
                  vehicle_source_sha256=digest(inspect.getfile(vehicle)),
                  baseline_timesteps=initial_steps, model_timesteps=reloaded.num_timesteps,
                  baseline_sac_updates=initial_updates, model_sac_updates=reloaded._n_updates,
                  wheelbase_m=wheelbase, maximum_steering_deg=max_steering_deg, preview_m=preview,
                  seed=SEED, training_samples=TRAIN_SAMPLES, evaluation_samples=EVALUATION_SAMPLES,
                  training_evaluation_overlap=0, route_or_test_trace_training_data=False,
                  training_bearings_sha256=hashlib.sha256(training.tobytes()).hexdigest(),
                  batch_size=BATCH_SIZE, supervised_updates=UPDATES, learning_rate=LEARNING_RATE,
                  final_learning_rate=FINAL_LEARNING_RATE, loss="post_tanh_mse", before=before, after=after,
                  changed_policy_tensors=changed, frozen_policy_tensors_verified=sum(
                      not name.startswith(STEERING_PREFIX) for name in original),
                  all_nonsteering_policy_tensors_bitwise_unchanged=True, saved_reload_verified=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
