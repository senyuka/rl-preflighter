"""Collect experience in a chosen game and print the episode returns."""

import argparse

import torch

from rl_preflighter.actors import Actor
from rl_preflighter.algorithm import Agent
from rl_preflighter.envs import make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("keydoor", "breakout"), default="keydoor")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.manual_seed(args.seed)
    env = make_env(args.env, args.seed)
    model = Agent(env.obs_dim, env.actions, hidden=64)
    actor = Actor(env, model, seed=args.seed)
    rollout = actor.collect(args.steps)
    print(f"Steps collected: {len(rollout['data']['actions'])}")
    print(f"Completed episodes: {len(rollout['returns'])}")
    print(f"Episode returns: {rollout['returns']}")


if __name__ == "__main__":
    main()
