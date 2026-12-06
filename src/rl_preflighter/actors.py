import numpy as np
import torch


class Actor:
    def __init__(self, env, model, seed=0):
        self.env, self.model = env, model
        self.generator = torch.Generator().manual_seed(seed)
        self.obs = env.reset()
        self.episode_return = 0.0

    def snapshot(self):
        return {
            "env": self.env.snapshot(),
            "obs": torch.from_numpy(self.obs.copy()),
            "generator": self.generator.get_state().clone(),
            "episode_return": self.episode_return,
        }

    def restore(self, state):
        self.env.restore(state["env"])
        self.obs = state["obs"].numpy().copy()
        self.generator.set_state(state["generator"])
        self.episode_return = state["episode_return"]

    @torch.no_grad()
    def collect(self, steps):
        if steps < 1:
            raise ValueError("Rollout length must be positive")
        fields = {
            name: []
            for name in (
                "obs",
                "next_obs",
                "actions",
                "rewards",
                "terminated",
                "truncated",
                "logits",
            )
        }
        returns = []
        for _ in range(steps):
            logits, _ = self.model(torch.from_numpy(self.obs))
            action = torch.multinomial(logits.softmax(-1), 1, generator=self.generator).item()
            next_obs, reward, terminated, truncated = self.env.step(action)
            transition = (
                self.obs.copy(),
                next_obs.copy(),
                action,
                reward,
                terminated,
                truncated,
                logits.numpy().copy(),
            )
            for name, value in zip(fields, transition):
                fields[name].append(value)
            self.episode_return += reward
            self.obs = next_obs
            if terminated or truncated:
                returns.append(self.episode_return)
                self.episode_return = 0.0
                self.obs = self.env.reset()

        data = {}
        for name, values in fields.items():
            if name in {"terminated", "truncated"}:
                dtype = np.bool_
            elif name == "actions":
                dtype = np.int64
            else:
                dtype = np.float32
            data[name] = np.asarray(values, dtype=dtype)
        return {"data": data, "returns": returns}
