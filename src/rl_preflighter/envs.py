import copy

import numpy as np
import torch


class KeyDoor:
    """Collect the key at 0, then reach the door at 6. Actions: left/right."""

    obs_dim, actions, horizon = 9, 2, 32

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def observation(self):
        x = np.zeros(self.obs_dim, dtype=np.float32)
        x[self.position] = 1
        x[7], x[8] = self.key, 1
        return x

    def reset(self):
        self.position = int(self.rng.integers(2, 5))
        self.key, self.steps = False, 0
        return self.observation()

    def step(self, action):
        self.steps += 1
        if self.rng.random() < 0.05:
            action = 1 - action
        self.position = int(np.clip(self.position + (1 if action else -1), 0, 6))
        reward = -0.01
        if self.position == 0 and not self.key:
            self.key = True
            reward += 0.1
        terminated = self.position == 6 and self.key
        if terminated:
            reward += 1.0
        return (
            self.observation(),
            float(reward),
            bool(terminated),
            bool(self.steps >= self.horizon and not terminated),
        )

    def snapshot(self):
        return {
            "position": self.position,
            "key": self.key,
            "steps": self.steps,
            "rng": copy.deepcopy(self.rng.bit_generator.state),
        }

    def restore(self, state):
        self.position, self.key, self.steps = state["position"], state["key"], state["steps"]
        self.rng.bit_generator.state = copy.deepcopy(state["rng"])


class Breakout:
    """MinAtar Breakout with flattened grid observations and its three useful actions."""

    horizon = 1000

    def __init__(self, seed):
        from minatar import Environment

        self.inner = Environment("breakout")
        self.inner.seed(seed)
        self.action_map = self.inner.minimal_action_set()
        self.actions = len(self.action_map)
        self.obs_dim = int(np.prod(self.inner.state_shape()))
        self.reset()

    def observation(self):
        return self.inner.state().astype(np.float32).reshape(-1)

    def reset(self):
        self.inner.reset()
        self.steps = 0
        return self.observation()

    def step(self, action):
        reward, terminated = self.inner.act(self.action_map[action])
        self.steps += 1
        return (
            self.observation(),
            float(reward),
            bool(terminated),
            bool(self.steps >= self.horizon and not terminated),
        )

    def snapshot(self):
        rng = self.inner.random.get_state()
        game = self.inner.env
        return {
            "steps": self.steps,
            "last_action": self.inner.last_action,
            "rng": (rng[0], torch.from_numpy(rng[1].astype(np.int64)), *rng[2:]),
            "bricks": torch.from_numpy(game.brick_map.copy()),
            "game": {
                name: int(getattr(game, name))
                for name in (
                    "pos",
                    "ball_x",
                    "ball_y",
                    "ball_dir",
                    "last_x",
                    "last_y",
                    "strike",
                    "terminal",
                )
            },
        }

    def restore(self, state):
        self.steps, self.inner.last_action = state["steps"], state["last_action"]
        rng = state["rng"]
        self.inner.random.set_state((rng[0], rng[1].numpy().astype(np.uint32), *rng[2:]))
        self.inner.env.random = self.inner.random
        self.inner.env.brick_map = state["bricks"].numpy().copy()
        for name, value in state["game"].items():
            setattr(self.inner.env, name, bool(value) if name in {"strike", "terminal"} else value)


def make_env(name, seed):
    if name == "keydoor":
        return KeyDoor(seed)
    if name == "breakout":
        return Breakout(seed)
    raise ValueError(f"Unknown environment: {name}")
