import platform
from importlib.metadata import version

import numpy as np
import torch

from .actors import Actor
from .algorithm import Agent, Learner
from .envs import make_env
from .storage import Store


def save_checkpoint(store, update, learner, actor):
    state = learner.state()
    state["actor"] = actor.snapshot()
    store.checkpoint(update, state)


def run_updates(store, learner, actor, config, start, end):
    episodes = config["evaluation"]["episodes"]
    seed = config["evaluation"]["seed"]
    baseline = evaluate(None, config["env"], episodes, seed)
    initial = evaluate(learner.agent, config["env"], episodes, seed)
    print(f"Random mean return: {baseline['mean_return']:.3f}")
    print(f"Initial mean return: {initial['mean_return']:.3f}")
    for update in range(start + 1, end + 1):
        rollout = actor.collect(config["rollout_length"])
        metrics = learner.update(rollout)
        if update % 50 == 0 or update == end:
            metrics.update(evaluate(learner.agent, config["env"], episodes, seed))
            metrics["random_mean_return"] = baseline["mean_return"]
            print(
                f"Update {update}: loss={metrics['loss']:.3f}, mean return={metrics['mean_return']:.3f}"
            )
        store.record_update(update, rollout, metrics, policy_version=update - 1)
        if update % config["checkpoint_every"] == 0 or update == end:
            save_checkpoint(store, update, learner, actor)


def branch(source, target, checkpoint, updates, learning_rate=None, gamma=None, entropy_cost=None):
    """Continue a full checkpoint into a new run, keeping Adam's accumulated state."""
    if checkpoint < 0 or updates < 1:
        raise ValueError("Checkpoint must be nonnegative and additional updates must be positive")
    overrides = {"learning_rate": learning_rate, "gamma": gamma, "entropy_cost": entropy_cost}
    for name, value in overrides.items():
        if value is not None and (
            not np.isfinite(value)
            or (name == "learning_rate" and value <= 0)
            or (name == "gamma" and not 0 <= value <= 1)
            or (name == "entropy_cost" and value < 0)
        ):
            raise ValueError(f"Invalid {name}: {value}")
    with Store(source) as parent:
        config = parent.config()
        current = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        }
        if config["runtime"] != current:
            raise ValueError("Branching requires the same Python, NumPy, and PyTorch versions")
        if config["env"] == "breakout" and config["minatar_version"] != version("MinAtar"):
            raise ValueError("Branching requires the recorded MinAtar version")
        state = parent.load_checkpoint(checkpoint)
        if "actor" not in state:
            raise ValueError(
                "This checkpoint contains only the learner. Record a new run to save actor/environment state for branching."
            )
        parent_path = str(parent.path)
    for name, value in overrides.items():
        if value is not None:
            config[name] = value
    config.update(
        start_update=checkpoint,
        updates=checkpoint + updates,
        parent={"run": parent_path, "checkpoint": checkpoint},
    )
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    env = make_env(config["env"], config["seed"])
    agent = Agent(env.obs_dim, env.actions, config["hidden"])
    actor = Actor(env, agent, config["seed"])
    learner = Learner(
        agent,
        **{
            name: config[name]
            for name in ("learning_rate", "gamma", "value_cost", "entropy_cost", "max_grad_norm")
        },
    )
    learner.load(state)
    actor.restore(state["actor"])
    # Loading Adam restores its old learning rate, so apply the requested rate afterwards.
    for group in learner.optimizer.param_groups:
        group["lr"] = config["learning_rate"]
    config["initial_state_hash"] = learner.state_hash()
    with Store(target, create=True, config=config) as store:
        save_checkpoint(store, checkpoint, learner, actor)
        run_updates(store, learner, actor, config, checkpoint, config["updates"])
    return config


@torch.no_grad()
def evaluate(agent, game, episodes=20, seed=1000):
    """Evaluate greedy model actions, or random actions when agent is None."""
    env = make_env(game, seed)
    rng = np.random.default_rng(seed + 1)
    returns, lengths = [], []
    successes = 0
    for _ in range(episodes):
        obs = env.reset()
        episode_return = 0.0
        for step in range(1, env.horizon + 1):
            if agent is None:
                action = int(rng.integers(env.actions))
            else:
                logits, _ = agent(torch.from_numpy(obs))
                action = logits.argmax().item()
            obs, reward, terminated, truncated = env.step(action)
            episode_return += reward
            if terminated or truncated:
                successes += int(terminated)
                break
        returns.append(episode_return)
        lengths.append(step)
    result = {"mean_return": float(np.mean(returns)), "mean_length": float(np.mean(lengths))}
    if game == "keydoor":
        result["success_rate"] = successes / episodes
    return result
