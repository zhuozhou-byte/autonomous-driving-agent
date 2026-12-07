"""Behaviour cloning, DAgger-style corrections and imitation-anchored SAC fine-tuning.

Every SAC stage follows the same recipe:

1. drive with a scripted teacher (plus noise) and record (state, teacher action) pairs,
   also filling the SAC replay buffer with those transitions;
2. clone the teacher, then drive with the cloned policy and relabel the states it visits
   with the teacher's action (DAgger) and clone again;
3. run online SAC while adding a weighted imitation loss to every actor update, so the
   policy cannot drift far from the teacher.
"""

import numpy as np
import torch


def record_transition(model, obs, next_obs, action, reward, ended, truncated, info, *, scale=False):
    """Add one environment step to the SAC replay buffer and return whether the episode ended."""
    done = ended or truncated
    info["TimeLimit.truncated"] = bool(truncated and not ended)
    stored = model.policy.scale_action(action) if scale else action
    model.replay_buffer.add(obs[None], next_obs[None], stored[None], np.array([reward]),
                            np.array([done]), [info])
    return done


def balanced_indices(rng, everything, focus_groups, batch_size):
    """Half of a batch split evenly over rare-situation groups, the rest drawn from all data."""
    per_group = batch_size // (2 * (len(focus_groups) + 1))
    return np.concatenate([rng.choice(group, per_group) for group in focus_groups] +
                          [rng.choice(everything, batch_size - per_group * len(focus_groups))])


def fit(optimizer, loss, updates):
    """Plain supervised updates."""
    for _ in range(updates):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()


def clone_with_corrections(collect, make_loss, optimizer, *, demo_steps, correction_steps,
                           clone_updates, correction_updates, label):
    """Teacher demonstrations, cloning, one DAgger round and cloning again. Returns the final loss."""
    states, targets = collect(demo_steps, corrections=False)
    loss = None
    for round_index, updates in enumerate((clone_updates, correction_updates)):
        if round_index:
            extra_states, extra_targets = collect(correction_steps, corrections=True)
            states = np.concatenate((states, extra_states))
            targets = np.concatenate((targets, extra_targets))
        loss = make_loss(states, targets)
        fit(optimizer, loss, updates)
        print(f"Imitation round {round_index + 1}: {len(states)} {label}, {updates} updates.", flush=True)
    return loss


def learn_with_anchor(model, loss, steps, *, weight, actor_lr=None, reset_num_timesteps=False, options=None):
    """Online SAC with ``weight * loss()`` added to the actor gradient before each actor step.

    ``options`` (a ``driving.runinfo.RunOptions``) can save the imitation-only policy first,
    for a BC-versus-SAC ablation, and periodic checkpoints during online training.
    """

    def anchor(optimizer, args, kwargs):
        if actor_lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = actor_lr
        with torch.enable_grad():
            (weight * loss()).backward()

    callback = None
    if options is not None and options.bc_snapshot is not None:
        options.bc_snapshot.parent.mkdir(parents=True, exist_ok=True)
        model.save(options.bc_snapshot)
        print(f"Saved the imitation-only policy (before online SAC): {options.bc_snapshot}", flush=True)
    if options is not None and options.checkpoint_every > 0:
        from stable_baselines3.common.callbacks import CheckpointCallback
        callback = CheckpointCallback(options.checkpoint_every, str(options.checkpoint_dir), name_prefix="sac")
        print(f"Checkpoints every {options.checkpoint_every} steps in {options.checkpoint_dir}", flush=True)

    previous_steps, previous_updates = model.num_timesteps, model._n_updates
    hook = model.actor.optimizer.register_step_pre_hook(anchor)
    try:
        model.learn(total_timesteps=steps, reset_num_timesteps=reset_num_timesteps, callback=callback)
    finally:
        hook.remove()
    print(f"SAC online steps {previous_steps} -> {model.num_timesteps}, "
          f"gradient updates {previous_updates} -> {model._n_updates}.", flush=True)
    return model
