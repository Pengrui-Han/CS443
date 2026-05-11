"""
DQN and Double DQN agents.
Difference is one line in target computation - see compute_target().
"""
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    """MLP Q-network for low-dim state spaces."""
    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            torch.as_tensor(np.array(s), dtype=torch.float32),
            torch.as_tensor(a, dtype=torch.long),
            torch.as_tensor(r, dtype=torch.float32),
            torch.as_tensor(np.array(s2), dtype=torch.float32),
            torch.as_tensor(d, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    """
    Standard DQN (Mnih et al., 2015) and Double DQN (van Hasselt et al., 2016).
    Set double=True for Double DQN.
    """
    def __init__(
        self,
        obs_dim,
        n_actions,
        double=False,
        gamma=0.99,
        lr=5e-4,
        buffer_size=50_000,
        batch_size=64,
        target_update_freq=500,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=20_000,
        hidden=128,
        seed=0,
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.n_actions = n_actions
        self.double = double
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps

        self.online = QNetwork(obs_dim, n_actions, hidden)
        self.target = QNetwork(obs_dim, n_actions, hidden)
        self.target.load_state_dict(self.online.state_dict())
        for p in self.target.parameters():
            p.requires_grad = False

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.step_count = 0

    def epsilon(self):
        frac = min(1.0, self.step_count / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(self, state, greedy=False):
        if not greedy and random.random() < self.epsilon():
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            q = self.online(s)
            return int(q.argmax(dim=1).item())

    def compute_target(self, r, s2, done):
        """
        The ONLY substantive difference between DQN and Double DQN.

        DQN:    target_q = max_a Q_target(s', a)
                       (target net both selects and evaluates)

        DDQN:   a* = argmax_a Q_online(s', a)            <- online selects
                target_q = Q_target(s', a*)              <- target evaluates
        """
        with torch.no_grad():
            if self.double:
                next_actions = self.online(s2).argmax(dim=1, keepdim=True)
                next_q = self.target(s2).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target(s2).max(dim=1).values
            return r + self.gamma * next_q * (1.0 - done)

    def update(self):
        if len(self.buffer) < self.batch_size:
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch_size)

        target_q = self.compute_target(r, s2, d)
        current_q = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)

        loss = F.smooth_l1_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()

        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

        return loss.item()

    def estimate_value(self, state):
        """Return the agent's estimate of V(s) = max_a Q_online(s, a)."""
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            return float(self.online(s).max(dim=1).values.item())
