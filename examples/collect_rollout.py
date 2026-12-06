"""Collect 128 steps in KeyDoor and print the episode returns."""

import torch

from rl_preflighter.actors import Actor
from rl_preflighter.algorithm import Agent
from rl_preflighter.envs import KeyDoor


def main():
    torch.manual_seed(0)
    env = KeyDoor(seed=0)
    model = Agent(env.obs_dim, env.actions, hidden=64)
    actor = Actor(env, model, seed=0)
    rollout = actor.collect(128)
    print(f"Steps collected: {len(rollout['data']['actions'])}")
    print(f"Completed episodes: {len(rollout['returns'])}")
    print(f"Episode returns: {rollout['returns']}")


if __name__ == "__main__":
    main()
