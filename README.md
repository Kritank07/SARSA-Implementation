# SARSA on CliffWalking-v1

A from-scratch implementation of the SARSA (State-Action-Reward-State-Action) reinforcement learning algorithm, trained on the classic CliffWalking environment from Gymnasium.

## Overview

SARSA is an on-policy temporal difference control algorithm. Unlike Q-learning, which updates using the maximum estimated future reward (off-policy), SARSA updates its Q-values using the action actually taken by the current policy (on-policy). This makes it more conservative in risky environments like CliffWalking, where falling off the cliff results in a large negative reward.

## Environment

**CliffWalking-v1** (Gymnasium `toy_text` environment)

- 48 states (a 4x12 grid)
- 4 discrete actions: up, right, down, left
- Agent starts at the bottom-left corner and must reach the bottom-right goal
- Stepping into the cliff region gives a reward of -100 and resets the agent to the start
- Every other step gives a reward of -1, encouraging the shortest safe path

## Algorithm

The agent learns a Q-table of shape `(48, 4)` using the SARSA update rule:
Q(s, a) <- Q(s, a) + alpha * (r + gamma * Q(s', a') - Q(s, a))

where `a'` is the action actually selected by the epsilon-greedy policy in the next state, not the greedy maximum.

Action selection uses an epsilon-greedy policy:
- With probability epsilon, take a random action (explore)
- Otherwise, take the action with the highest Q-value for the current state (exploit)

## Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| `gamma` | 0.99 | Discount factor |
| `alpha` | 0.5 | Learning rate |
| `epsilon` | 0.1 | Exploration rate |
| `episodes` | 500 | Number of training episodes |

## Requirements

```bash
pip install "gymnasium[toy-text]"
```

## Usage

1. Open `SARSA_Algo.ipynb` in Jupyter.
2. Run all cells in order. The training loop will print the total reward and episode length for each of the 500 episodes.
3. The final cell renders a single greedy rollout (`render_mode="human"`) using the learned Q-table, so you can watch the agent navigate the cliff.

## Results

Over 500 training episodes, the total reward per episode generally improves from around -70 to -1800 in early exploration-heavy episodes to a stable range around -17 to -25, which corresponds to the agent consistently finding a short, safe path around the cliff. Occasional episodes with much larger negative rewards still occur due to the epsilon-greedy exploration causing the agent to step into the cliff.
