"""Train an agent in a chosen game and record its experience and rewards."""

import argparse
import platform
from importlib.metadata import version

import numpy as np
import torch

from rl_preflighter.actors import Actor
from rl_preflighter.algorithm import Agent, Learner
from rl_preflighter.envs import make_env
from rl_preflighter.storage import Store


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="New directory for the recorded run")
    parser.add_argument("--env", choices=("keydoor", "breakout"), default="keydoor")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--gamma", type=float, default=0.97)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if not 0 <= args.gamma <= 1:
        parser.error("--gamma must lie between 0 and 1")
    config = {
        "env": args.env,
        "seed": args.seed,
        "hidden": 64,
        "updates": args.updates,
        "checkpoint_every": args.checkpoint_every,
        "rollout_length": 128,
        "learning_rate": args.learning_rate,
        "gamma": args.gamma,
        "value_cost": 0.5,
        "entropy_cost": 0.01,
        "max_grad_norm": 40.0,
        "threads": 1,
        "evaluation": {"episodes": args.eval_episodes, "seed": 1000, "policy": "greedy"},
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    torch.manual_seed(config["seed"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env = make_env(config["env"], config["seed"])
    config["obs_dim"], config["actions"] = env.obs_dim, env.actions
    config["horizon"] = env.horizon
    if args.env == "breakout":
        config["minatar_version"] = version("MinAtar")
    agent = Agent(env.obs_dim, env.actions, hidden=config["hidden"])
    actor = Actor(env, agent, seed=config["seed"])
    learner = Learner(
        agent,
        **{
            name: config[name]
            for name in ("learning_rate", "gamma", "value_cost", "entropy_cost", "max_grad_norm")
        },
    )
    with Store(args.output, create=True, config=config) as store:
        store.checkpoint(0, learner.state())
        baseline = evaluate(None, args.env, args.eval_episodes)
        initial = evaluate(agent, args.env, args.eval_episodes)
        print(f"Random mean return: {baseline['mean_return']:.3f}")
        print(f"Initial mean return: {initial['mean_return']:.3f}")
        for update in range(1, args.updates + 1):
            rollout = actor.collect(config["rollout_length"])
            metrics = learner.update(rollout)
            if update % 50 == 0 or update == args.updates:
                metrics.update(evaluate(agent, args.env, args.eval_episodes))
                metrics["random_mean_return"] = baseline["mean_return"]
                print(
                    f"Update {update}: loss={metrics['loss']:.3f}, "
                    f"mean return={metrics['mean_return']:.3f}"
                )
            store.record_update(update, rollout, metrics, policy_version=update - 1)
            if update % args.checkpoint_every == 0 or update == args.updates:
                store.checkpoint(update, learner.state())


if __name__ == "__main__":
    main()
