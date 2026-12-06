from torch import nn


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
