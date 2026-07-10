# LGAN4 — Legal-Game Action Network

Reinforcement learning for board games with an attention-based architecture. The core model (LGAN) computes cross-attention between legal actions and board-state features, replacing standard MLP/CNN value heads. Currently supports Breakthrough and Othello, with DQN and A2C agent variants.

## Setup

```bash
# Check system deps only (cmake, g++, python3-dev)
bash setup.sh --check-only

# Full setup: create venv, install packages + OpenSpiel
bash setup.sh

# Activate
source venv/bin/activate
```

## Quick start

Edit `run_batch.py` — choose experiments at the top, then:

```bash
python run_batch.py
```

Each experiment runs N seeds of self-play training, evaluated against MCTS. Completed experiments are automatically skipped (`.complete` marker).

## Experiments

| Game | Agent | Config name |
|---|---|---|
| Breakthrough (8×8) | LGAN DQN | `Breakthrough_LGAN_DQN_512_4_24_mean` |
| | LGAN DQN (2 heads) | `Breakthrough_LGAN_DQN_512_2_24_mean` |
| | LGAN DQN (1 head) | `Breakthrough_LGAN_DQN_512_1_24_mean` |
| | CNN DQN | `Breakthrough_CNN_DQN` |
| | CNN A2C | `Breakthrough_CNN_A2C` |
| | LGAN A2C | `Breakthrough_LGAN_A2C_512_4_24_mean` |
| | Masked DQN (MLP) | `Breakthrough_Masked_DQN` |
| | Unmasked DQN (MLP) | `Breakthrough_Unmasked_DQN` |
| Othello (8×8) | LGAN DQN | `Othello_LGAN_DQN_512_4_24_mean` |
| | CNN DQN | `Othello_CNN_DQN` |
| | CNN A2C | `Othello_CNN_A2C` |
| | LGAN A2C | `Othello_LGAN_A2C_512_4_24_mean` |
| Tic-Tac-Toe | LGAN DQN | `TTT_LGAN_DQN_24_mean` (use `--mode ttt`) |

## Agent types

| Agent | Family | Model | Training |
|---|---|---|---|
| `LGAN_DQN` | DQN | `LegalAttentionNet` | DDQN + ε-greedy |
| `LGAN_A2C` | A2C | `LegalAttentionNet` (critic=True) | GAE + PPO |
| `CNN_DQN` | DQN | `CNNNet` | DDQN + ε-greedy |
| `CNN_A2C` | A2C | `CNNActorCriticNet` | GAE + PPO |
| `Masked_DQN` | DQN | `MLP` | DDQN + legal-masked next-action |
| `Unmasked_DQN` | DQN | `MLP` | DDQN (no legal mask) |

## LGAN architecture

The `LegalAttentionNet` computes:

1. **Queries**: legal action embeddings, zeroed for illegal actions
2. **Keys**: board-state features + sinusoidal positional encoding, projected
3. **Scaled dot-product attention**: `Q @ Kᵀ / √d_model`
4. **Head aggregation**: per-head scores collapsed via MLP or mean
5. **Output**: `log(relu(attention ⊗ V))` — yields log-space Q-values (DQN) or logits (A2C)

A key property: illegal actions naturally get `−∞` in output because their query embeddings are zeroed. No explicit output masking needed.

## Output structure

```
outputs/
└── <experiment>_seed_<N>/
    ├── .complete                   # marker for --skip-completed
    ├── config.json                 # experiment config dump
    ├── train_log.txt               # stdout log
    └── <game>_p1_round_<i>/
        ├── model.pth               # saved weights
        ├── result.csv              # MCTS eval: winrate, draw_rate
        └── loss_info.png           # training curves
```

## Files

| File | Purpose |
|---|---|
| `train.py` | Entry point: self-play + MCTS evaluation |
| `experiment_setting.json` | Experiment definitions (game, agent, hyperparams) |
| `run_batch.py` | Control script — edit EXPERIMENTS list at top |
| `run_experiments.py` | Runner module (`run_batch()`) |
| `setup.sh` | Idempotent environment setup |
| `src/models.py` | All `nn.Module` classes |
| `src/DQNAgents.py` | DQN agent variants |
| `src/A2CAgents.py` | A2C/PPO agent variants |
| `src/agent_factory.py` | Centralized `create_agent()` factory |
| `src/experiments.py` | `simulate()`, `test_p1_vs_p2()`, plotting |
| `src/paralledized_MCTS.py` | Ray-based parallel MCTS |
