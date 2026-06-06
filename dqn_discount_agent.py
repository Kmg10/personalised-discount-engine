"""
Deep Q-Network Discount Policy Agent

The agent learns to choose the minimum effective discount tier
for each subscriber state — maximising retained LTV while
minimising unnecessary margin erosion.
"""

import numpy as np
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


# Discount actions: 0 = no offer, 1 = 10%, 2 = 20%, 3 = 30%, 4 = 50%
DISCOUNT_TIERS = [0.0, 0.10, 0.20, 0.30, 0.50]
N_ACTIONS = len(DISCOUNT_TIERS)

# State: [churn_prob_7d, churn_prob_30d, ltv_percentile, tenure_months_norm,
#         payment_failures_norm, watch_days_norm, pack_tier_norm]
STATE_DIM = 7


class QNetwork(nn.Module):
    """
    Three-layer MLP mapping state → Q-values per discount action.
    Dueling architecture: separates value stream from advantage stream.
    """

    def __init__(self, state_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        # Value stream: V(s)
        self.value_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        # Advantage stream: A(s, a)
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.shared(x)
        value = self.value_head(shared)
        advantage = self.advantage_head(shared)
        # Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class ReplayBuffer:
    """Fixed-size experience replay buffer with uniform sampling."""

    def __init__(self, capacity: int = 50_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNDiscountAgent:
    """
    DQN agent with:
    - Epsilon-greedy exploration with linear decay
    - Double DQN: online net selects action, target net evaluates
    - Soft target network updates (Polyak averaging)
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        n_actions: int = N_ACTIONS,
        lr: float = 1e-3,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 5000,
        batch_size: int = 64,
        target_update_tau: float = 0.01,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = target_update_tau

        # Epsilon schedule
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = (epsilon_start - epsilon_end) / epsilon_decay_steps
        self.steps = 0

        # Networks
        self.online_net = QNetwork(state_dim, n_actions)
        self.target_net = QNetwork(state_dim, n_actions)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss — robust to outlier rewards
        self.replay = ReplayBuffer()

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy action selection."""
        self.steps += 1
        self.epsilon = max(self.epsilon_end, self.epsilon - self.epsilon_decay)

        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.online_net(state_t)
            return q_values.argmax(dim=1).item()

    def store(self, state, action, reward, next_state, done):
        self.replay.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        """Single gradient update on a sampled batch."""
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)

        states_t = torch.FloatTensor(states)
        next_states_t = torch.FloatTensor(next_states)
        actions_t = torch.LongTensor(actions).unsqueeze(1)
        rewards_t = torch.FloatTensor(rewards)
        dones_t = torch.FloatTensor(dones)

        # Current Q values
        current_q = self.online_net(states_t).gather(1, actions_t).squeeze(1)

        # Double DQN target: online picks action, target evaluates
        with torch.no_grad():
            best_actions = self.online_net(next_states_t).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states_t).gather(1, best_actions).squeeze(1)
            target_q = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping — RL training can have large gradient spikes
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Soft update target network
        for online_p, target_p in zip(self.online_net.parameters(), self.target_net.parameters()):
            target_p.data.copy_(self.tau * online_p.data + (1 - self.tau) * target_p.data)

        return loss.item()


def train_agent(env, n_episodes: int = 1000, max_steps: int = 50):
    """
    Training loop. env must expose .reset() → state and .step(action) → (next_state, reward, done).
    """
    agent = DQNDiscountAgent()
    episode_rewards = []

    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0.0

        for _ in range(max_steps):
            action = agent.select_action(state)
            next_state, reward, done = env.step(action)
            agent.store(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
            total_reward += reward
            if done:
                break

        episode_rewards.append(total_reward)

        if (episode + 1) % 100 == 0:
            avg = np.mean(episode_rewards[-100:])
            print(f"Episode {episode + 1:4d} | Avg reward (last 100): {avg:.3f} | ε: {agent.epsilon:.3f}")

    return agent, episode_rewards
