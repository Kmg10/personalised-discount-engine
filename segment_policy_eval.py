"""
Segment-Level Policy Evaluation

Compares the learned DQN policy against two baselines:
1. Flat 30% discount (current default campaign)
2. No-discount control

Metrics: average discount offered, retention lift, net LTV delta.
"""

import numpy as np
import pandas as pd
import torch
from dqn_discount_agent import DQNDiscountAgent, DISCOUNT_TIERS, STATE_DIM
from retention_environment import RetentionEnvironment


SEGMENT_PROFILES = {
    "high_value_at_risk": {
        "description": "High LTV, high churn risk — top retention priority",
        "state_ranges": {
            "churn_prob_7d": (0.55, 0.80),
            "churn_prob_30d": (0.65, 0.90),
            "ltv_percentile": (0.70, 1.00),
            "tenure_months_norm": (0.30, 0.80),
            "payment_failures_norm": (0.20, 0.60),
            "watch_days_norm": (0.10, 0.50),
            "pack_tier_norm": (0.50, 1.00),
        },
    },
    "low_value_at_risk": {
        "description": "Low LTV, high churn risk — minimal intervention warranted",
        "state_ranges": {
            "churn_prob_7d": (0.50, 0.75),
            "churn_prob_30d": (0.60, 0.85),
            "ltv_percentile": (0.00, 0.30),
            "tenure_months_norm": (0.05, 0.30),
            "payment_failures_norm": (0.50, 1.00),
            "watch_days_norm": (0.00, 0.30),
            "pack_tier_norm": (0.00, 0.50),
        },
    },
    "engaged_loyal": {
        "description": "High engagement, long tenure — low churn risk, no discount needed",
        "state_ranges": {
            "churn_prob_7d": (0.00, 0.20),
            "churn_prob_30d": (0.05, 0.30),
            "ltv_percentile": (0.60, 1.00),
            "tenure_months_norm": (0.60, 1.00),
            "payment_failures_norm": (0.00, 0.10),
            "watch_days_norm": (0.70, 1.00),
            "pack_tier_norm": (0.50, 1.00),
        },
    },
    "new_subscribers": {
        "description": "Short tenure, moderate risk — engagement nudge more appropriate than discount",
        "state_ranges": {
            "churn_prob_7d": (0.20, 0.45),
            "churn_prob_30d": (0.30, 0.55),
            "ltv_percentile": (0.20, 0.60),
            "tenure_months_norm": (0.00, 0.15),
            "payment_failures_norm": (0.00, 0.20),
            "watch_days_norm": (0.30, 0.60),
            "pack_tier_norm": (0.00, 1.00),
        },
    },
}


def sample_segment_state(rng: np.random.Generator, ranges: dict) -> np.ndarray:
    state = []
    for key in ["churn_prob_7d", "churn_prob_30d", "ltv_percentile",
                "tenure_months_norm", "payment_failures_norm", "watch_days_norm", "pack_tier_norm"]:
        lo, hi = ranges[key]
        state.append(rng.uniform(lo, hi))
    return np.array(state, dtype=np.float32)


def evaluate_policy(agent: DQNDiscountAgent, n_samples: int = 500) -> pd.DataFrame:
    """
    For each segment, simulate N subscribers and compare:
    - DQN policy: learned per-subscriber action
    - Flat 30% policy: always offer 30% discount
    - No-offer policy: never discount (control)
    """
    rng = np.random.default_rng(42)
    env = RetentionEnvironment(seed=99)
    rows = []

    agent.online_net.eval()

    for seg_name, seg_config in SEGMENT_PROFILES.items():
        states = [
            sample_segment_state(rng, seg_config["state_ranges"])
            for _ in range(n_samples)
        ]

        for state in states:
            # DQN policy action
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0)
                dqn_action = agent.online_net(state_t).argmax().item()

            # Baseline: always 30% (action index 3)
            flat_action = 3

            # Control: no discount (action index 0)
            no_offer_action = 0

            ltv_approx = state[2] * 800 + 100  # ltv_percentile → raw LTV

            for policy_name, action in [("dqn", dqn_action), ("flat_30pct", flat_action), ("no_offer", no_offer_action)]:
                discount_pct = DISCOUNT_TIERS[action]
                discount_cost = ltv_approx * discount_pct * 0.3

                rows.append({
                    "segment": seg_name,
                    "policy": policy_name,
                    "discount_pct": discount_pct,
                    "discount_cost_approx": discount_cost,
                    "action_index": action,
                })

    df = pd.DataFrame(rows)

    summary = (
        df.groupby(["segment", "policy"])
        .agg(
            avg_discount=("discount_pct", "mean"),
            avg_cost=("discount_cost_approx", "mean"),
            pct_no_offer=("action_index", lambda x: (x == 0).mean()),
            pct_heavy_offer=("action_index", lambda x: (x >= 3).mean()),
        )
        .round(3)
        .reset_index()
    )

    return summary


if __name__ == "__main__":
    # Quick demo with randomly initialised agent (no real training in this script)
    print("Loading trained agent (random init for demo)...")
    agent = DQNDiscountAgent()

    print("\nSegment-level policy comparison:")
    print("(DQN policy vs flat 30% vs no-offer control)\n")

    summary = evaluate_policy(agent, n_samples=200)

    for seg in SEGMENT_PROFILES:
        desc = SEGMENT_PROFILES[seg]["description"]
        print(f"\n{seg} — {desc}")
        seg_df = summary[summary["segment"] == seg][["policy", "avg_discount", "avg_cost", "pct_no_offer", "pct_heavy_offer"]]
        print(seg_df.to_string(index=False))
