"""
Simulated Retention Environment

Simulates subscriber responses to discount offers.
The retention probability is a sigmoid function of the discount tier,
modulated by the subscriber's churn risk and value.

In production this is replaced by real A/B test outcomes and holdout
control groups — the simulator is only used for offline policy learning.
"""

import numpy as np
from dqn_discount_agent import DISCOUNT_TIERS, STATE_DIM


class RetentionEnvironment:
    """
    Episodic environment: one episode = one subscriber interaction.

    State: normalised subscriber feature vector
    Action: discount tier index (0–4)
    Reward: LTV delta (retained value minus discount cost)
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.current_subscriber = None

    def _sample_subscriber(self) -> dict:
        """Sample a synthetic subscriber profile."""
        ltv_percentile = self.rng.uniform(0, 1)
        base_churn_risk = self.rng.beta(2, 3)  # skewed toward lower risk
        tenure = self.rng.integers(1, 60)
        payment_failures = self.rng.integers(0, 5)

        return {
            "churn_prob_7d": base_churn_risk * 0.6,
            "churn_prob_30d": min(1.0, base_churn_risk * 0.9),
            "ltv_percentile": ltv_percentile,
            "tenure_months_norm": tenure / 60,
            "payment_failures_norm": payment_failures / 4,
            "watch_days_norm": self.rng.uniform(0, 1),
            "pack_tier_norm": self.rng.choice([0.0, 0.5, 1.0]),
            # Raw values for reward computation
            "_ltv_raw": ltv_percentile * 800 + 100,
            "_churn_risk": base_churn_risk,
        }

    def reset(self) -> np.ndarray:
        """Start a new episode, return initial state vector."""
        self.current_subscriber = self._sample_subscriber()
        return self._state_vector()

    def _state_vector(self) -> np.ndarray:
        sub = self.current_subscriber
        return np.array([
            sub["churn_prob_7d"],
            sub["churn_prob_30d"],
            sub["ltv_percentile"],
            sub["tenure_months_norm"],
            sub["payment_failures_norm"],
            sub["watch_days_norm"],
            sub["pack_tier_norm"],
        ], dtype=np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        """
        Apply discount action, simulate retention outcome, compute reward.

        Retention probability increases with discount size but diminishing returns.
        High-churn subscribers need larger discounts to retain.
        """
        sub = self.current_subscriber
        discount_pct = DISCOUNT_TIERS[action]
        ltv = sub["_ltv_raw"]
        churn_risk = sub["_churn_risk"]

        # Logistic retention model: discount reduces effective churn risk
        discount_effectiveness = 4.0 * discount_pct  # sensitivity parameter
        adjusted_risk = churn_risk / (1 + discount_effectiveness)
        retention_prob = 1 - adjusted_risk + self.rng.normal(0, 0.05)
        retention_prob = np.clip(retention_prob, 0, 1)

        retained = self.rng.random() < retention_prob
        discount_cost = ltv * discount_pct * 0.3  # monthly plan ~30% of annual LTV

        if retained:
            # Reward: kept the subscriber, minus what we gave away
            reward = ltv * 0.15 - discount_cost  # 15% of LTV = monthly value
        else:
            # Churned: lost future LTV, discount had no effect
            reward = -ltv * 0.10  # penalty for losing a subscriber

        return self._state_vector(), reward, True  # each episode is one interaction


if __name__ == "__main__":
    from dqn_discount_agent import DQNDiscountAgent, train_agent

    print("Training DQN discount policy on simulated retention environment...")
    env = RetentionEnvironment(seed=42)
    agent, rewards = train_agent(env, n_episodes=1000)

    print(f"\nFinal 100-episode average reward: {np.mean(rewards[-100:]):.3f}")

    # Show learned policy on sample states
    print("\nLearned policy on example subscribers:")
    headers = ["Profile", "7d Risk", "30d Risk", "LTV Pct", "Action", "Discount"]
    print(f"{'Profile':<20} {'7d Risk':>8} {'30d Risk':>9} {'LTV%':>6} {'Action':>7} {'Discount':>9}")
    print("-" * 65)

    test_cases = [
        ("High-risk, high-LTV",  [0.7, 0.85, 0.9, 0.8, 0.5, 0.3, 1.0]),
        ("High-risk, low-LTV",   [0.6, 0.75, 0.1, 0.3, 0.7, 0.2, 0.0]),
        ("Low-risk, high-LTV",   [0.1, 0.2,  0.9, 0.9, 0.0, 0.8, 1.0]),
        ("Low-risk, low-LTV",    [0.1, 0.15, 0.1, 0.5, 0.0, 0.7, 0.5]),
        ("Moderate risk, mid-LTV",[0.35, 0.5, 0.5, 0.6, 0.2, 0.5, 0.5]),
    ]

    from dqn_discount_agent import DISCOUNT_TIERS
    import torch

    agent.online_net.eval()
    for name, state_vals in test_cases:
        state_t = torch.FloatTensor(state_vals).unsqueeze(0)
        with torch.no_grad():
            q = agent.online_net(state_t)
        action = q.argmax().item()
        discount = DISCOUNT_TIERS[action]
        print(f"{name:<20} {state_vals[0]:>8.2f} {state_vals[1]:>9.2f} {state_vals[2]:>6.1%} {action:>7d} {discount:>9.0%}")
