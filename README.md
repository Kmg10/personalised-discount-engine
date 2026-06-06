# Personalised Discount Engine

Reinforcement learning system for streaming discount optimisation — learns the minimum discount required to retain a subscriber while maximising long-term revenue.

## Problem

Flat discount campaigns waste margin. Offering a 50% discount to someone who would have stayed for 10% destroys LTV. The goal: calibrate the minimum intervention needed per subscriber segment, then let a policy learner improve over time.

## Approach

A Deep Q-Network (DQN) agent learns a discount-offer policy from historical retention outcomes. State space includes subscriber value signals, churn risk scores, and tenure. Action space is a discrete set of discount tiers. The reward function is shaped around LTV delta: we reward retention weighted by future revenue, penalise churn, and subtract the cost of the discount offered.

### Discount Tiers
| Action | Discount |
|--------|----------|
| 0 | No offer |
| 1 | 10% off |
| 2 | 20% off |
| 3 | 30% off |
| 4 | 50% off (last resort) |

### Reward Function
```
reward = ltv_retained * retention_flag - discount_cost - churn_penalty * (1 - retention_flag)
```

## Architecture

```
State (subscriber features)
      ↓
DQN Policy Network (3-layer MLP)
      ↓
Discount Action
      ↓
Environment (retention outcome)
      ↓
Replay Buffer → Training Loop
```

## Files
- `dqn_discount_agent.py` — DQN architecture, training loop, experience replay
- `retention_environment.py` — Simulated retention environment for RL training
- `segment_policy_eval.py` — Per-segment policy evaluation and lift analysis
- `requirements.txt`

## Key Results (synthetic simulation)
- Policy converged after ~800 episodes on simulated data
- Average discount offered dropped 18 percentage points vs flat-campaign baseline
- Simulated LTV retention improved meaningfully in high-value segments

> **Note:** Educational implementation using synthetic retention data. Production version trained on anonymised cohort outcomes.
