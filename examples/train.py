"""Train an agent on KeyDoor and track its success rate."""

import argparse
import platform

import numpy as np
import torch

from rl_preflighter.actors import Actor
from rl_preflighter.algorithm import Agent, Learner
from rl_preflighter.envs import KeyDoor
from rl_preflighter.storage import Store


@torch.no_grad()
def evaluate(agent, episodes=100):
    env = KeyDoor(seed=1000)
    successes = 0
    for _ in range(episodes):
        obs = env.reset()
        for _ in range(env.horizon):
            logits, _ = agent(torch.from_numpy(obs))
            obs, _, terminated, truncated = env.step(logits.argmax().item())
            if terminated or truncated:
                successes += int(terminated)
                break
    return successes / episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="New directory for the recorded run")
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    config = {
        "env": "keydoor",
        "seed": 0,
        "hidden": 64,
        "updates": args.updates,
        "checkpoint_every": args.checkpoint_every,
        "rollout_length": 128,
        "learning_rate": 0.003,
        "gamma": 0.97,
        "value_cost": 0.5,
        "entropy_cost": 0.01,
        "max_grad_norm": 40.0,
        "threads": 1,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }
    torch.manual_seed(config["seed"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env = KeyDoor(seed=config["seed"])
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
        print(f"Initial success rate: {evaluate(agent):.0%}")
        for update in range(1, args.updates + 1):
            rollout = actor.collect(config["rollout_length"])
            metrics = learner.update(rollout)
            if update % 50 == 0 or update == args.updates:
                metrics["success_rate"] = evaluate(agent)
                print(
                    f"Update {update}: loss={metrics['loss']:.3f}, "
                    f"success={metrics['success_rate']:.0%}"
                )
            store.record_update(update, rollout, metrics, policy_version=update - 1)
            if update % args.checkpoint_every == 0 or update == args.updates:
                store.checkpoint(update, learner.state())


if __name__ == "__main__":
    main()
