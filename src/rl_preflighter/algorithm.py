import copy
import hashlib

import torch
from torch import nn
from torch.nn import functional as F


class Agent(nn.Module):
    def __init__(self, obs_dim, actions, hidden):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
        )
        self.policy = nn.Linear(hidden, actions)
        self.value = nn.Linear(hidden, 1)

    def forward(self, obs):
        x = self.body(obs)
        return self.policy(x), self.value(x).squeeze(-1)


@torch.no_grad()
def vtrace(rewards, values, next_values, log_rhos, terminal, trace_done, gamma):
    """Time-first targets; time limits bootstrap but stop the trace across resets."""
    rhos = log_rhos.exp()
    clipped = rhos.clamp(max=1.0)
    bootstrap_discount = gamma * (~terminal).float()
    trace_discount = gamma * (~trace_done).float()
    deltas = clipped * (rewards + bootstrap_discount * next_values - values)
    acc = torch.zeros_like(values[0])
    corrections = []
    for t in reversed(range(values.shape[0])):
        acc = deltas[t] + trace_discount[t] * clipped[t] * acc
        corrections.append(acc)
    targets = values + torch.stack(list(reversed(corrections)))
    following = torch.cat((targets[1:], next_values[-1:]), dim=0)
    following = torch.where(trace_done, next_values, following)
    advantages = clipped * (rewards + bootstrap_discount * following - values)
    return targets, advantages, rhos


class Learner:
    def __init__(
        self,
        agent,
        learning_rate=0.003,
        gamma=0.97,
        value_cost=0.5,
        entropy_cost=0.01,
        max_grad_norm=40.0,
    ):
        self.agent = agent
        self.gamma = gamma
        self.value_cost = value_cost
        self.entropy_cost = entropy_cost
        self.max_grad_norm = max_grad_norm
        self.optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate)

    def state(self):
        return copy.deepcopy(
            {
                "model": self.agent.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(),
            }
        )

    def load(self, state):
        self.agent.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])

    def state_hash(self):
        digest = hashlib.sha256()

        def visit(value):
            if isinstance(value, torch.Tensor):
                array = value.detach().cpu().contiguous().numpy()
                digest.update(repr((array.dtype.str, array.shape)).encode())
                digest.update(array.tobytes())
            elif isinstance(value, dict):
                for key in sorted(value, key=lambda x: (type(x).__name__, str(x))):
                    visit(key)
                    visit(value[key])
            elif isinstance(value, (list, tuple)):
                digest.update(type(value).__name__.encode())
                for item in value:
                    visit(item)
            else:
                digest.update(f"{type(value).__name__}:{value!r};".encode())

        visit(self.state())
        return digest.hexdigest()

    def update(self, rollout):
        b = {name: torch.from_numpy(array) for name, array in rollout["data"].items()}
        logits, values = self.agent(b["obs"])
        with torch.no_grad():
            _, next_values = self.agent(b["next_obs"])
        logp = F.log_softmax(logits, dim=-1)
        behavior = F.log_softmax(b["logits"], dim=-1)
        actions = b["actions"].long().unsqueeze(-1)
        chosen = logp.gather(-1, actions).squeeze(-1)
        old_chosen = behavior.gather(-1, actions).squeeze(-1)
        targets, advantages, rhos = vtrace(
            b["rewards"],
            values.detach(),
            next_values,
            (chosen - old_chosen).detach(),
            b["terminated"],
            b["terminated"] | b["truncated"],
            self.gamma,
        )
        policy_loss = -(chosen * advantages).mean()
        value_loss = 0.5 * (targets - values).square().mean()
        entropy = -(logp.exp() * logp).sum(-1).mean()
        loss = policy_loss + self.value_cost * value_loss - self.entropy_cost * entropy
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite learner loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad_norm)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("Non-finite learner gradient")
        self.optimizer.step()
        return {
            "loss": float(loss.detach()),
            "policy_loss": float(policy_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "entropy": float(entropy.detach()),
            "grad_norm": float(grad_norm),
            "rho_mean": float(rhos.mean()),
            "rho_clipped_fraction": float((rhos > 1).float().mean()),
            "state_hash": self.state_hash(),
        }
