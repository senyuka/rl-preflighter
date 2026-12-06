import numpy as np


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


def make_env(name, seed):
    if name == "keydoor":
        return KeyDoor(seed)
    if name == "breakout":
        return Breakout(seed)
    raise ValueError(f"Unknown environment: {name}")
