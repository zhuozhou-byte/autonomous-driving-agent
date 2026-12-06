"""Grow a trained SAC model when a curriculum stage appends observation inputs.

The new inputs start with zero weights, so the grown model initially behaves exactly like the
checkpoint it came from. Critic, entropy coefficient and Adam moments are carried over.
"""

import torch


def widen_input_columns(name, value, shape, extra):
    """Insert ``extra`` zero input columns into a weight matrix (or its Adam moment)."""
    if value.shape == shape:
        return value.clone()
    if value.ndim != 2 or shape != (value.shape[0], value.shape[1] + extra):
        raise ValueError(f"Unexpected checkpoint parameter {name}: {tuple(value.shape)} -> {tuple(shape)}.")
    zeros = value.new_zeros(value.shape[0], extra)
    if name == "log_std.weight":
        return torch.cat((value, zeros), dim=1)
    # Critic inputs put the two actions after the observation.
    return torch.cat((value[:, :-2], zeros, value[:, -2:]), dim=1)


def copy_optimizer_state(source, target, extra):
    """Copy Adam state between modules with matching parameter names, widening where needed."""
    targets = dict(target.named_parameters())
    for name, parameter in source.named_parameters():
        destination = targets[name]
        for key, value in source.optimizer.state.get(parameter, {}).items():
            if isinstance(value, torch.Tensor):
                value = widen_input_columns(name, value, destination.shape, extra) if value.ndim else value.clone()
            target.optimizer.state[destination][key] = value
    for old, new in zip(source.optimizer.param_groups, target.optimizer.param_groups, strict=True):
        new.update({key: value for key, value in old.items() if key != "params"})


def grow_sac_model(model, env, policy_class, extra, load_actor, policy_kwargs=None):
    """Rebuild ``model`` for ``env``'s larger observation with ``policy_class``.

    ``load_actor(previous_actor, new_actor)`` copies the actor weights; critics, the entropy
    coefficient and all optimizer moments are copied here.
    """
    previous = model.policy
    entropy = model.log_ent_coef.detach().clone()
    entropy_optimizer = model.ent_coef_optimizer.state_dict()
    model.observation_space = env.observation_space
    model.set_env(env)
    model.policy_class = policy_class
    if policy_kwargs is not None:
        model.policy_kwargs = policy_kwargs
    model.replay_buffer = None
    model._setup_model()
    load_actor(previous.actor, model.actor)
    for source, target in ((previous.critic, model.critic), (previous.critic_target, model.critic_target)):
        shapes = target.state_dict()
        target.load_state_dict({name: widen_input_columns(name, value, shapes[name].shape, extra)
                                for name, value in source.state_dict().items()})
    copy_optimizer_state(previous.actor, model.actor, extra)
    copy_optimizer_state(previous.critic, model.critic, extra)
    with torch.no_grad():
        model.log_ent_coef.copy_(entropy)
    model.ent_coef_optimizer.load_state_dict(entropy_optimizer)
    return model


def load_widened_actor(extra):
    """Actor loader that widens the first-layer and log-std inputs."""

    def load(previous, actor):
        state = actor.state_dict()
        for name, value in previous.state_dict().items():
            state[name] = widen_input_columns(name, value, state[name].shape, extra)
        actor.load_state_dict(state)
        return state

    return load
