"""Train an agent on KeyDoor and track its success rate."""

import torch

from rl_preflighter.actors import Actor
from rl_preflighter.algorithm import Agent, Learner
from rl_preflighter.envs import KeyDoor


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
    torch.manual_seed(0)
    torch.set_num_threads(1)
    env = KeyDoor(seed=0)
    agent = Agent(env.obs_dim, env.actions, hidden=64)
    actor = Actor(env, agent, seed=0)
    learner = Learner(agent)
    print(f"Initial success rate: {evaluate(agent):.0%}")
    for update in range(1, 201):
        rollout = actor.collect(128)
        metrics = learner.update(rollout)
        if update % 50 == 0:
            print(f"Update {update}: loss={metrics['loss']:.3f}, success={evaluate(agent):.0%}")


if __name__ == "__main__":
    main()
