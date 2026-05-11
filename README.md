# Reproducing Double DQN under a Lightweight Compute Budget

CS 443 final project. Independent reproduction of van Hasselt, Guez, and Silver (2016), *Deep Reinforcement Learning with Double Q-learning* (AAAI).

The reproduction is organized in three parts:

1. **Mechanism reproduction** (`paper_figure1.py`, `paper_theorem2.py`, `paper_figure2.py`) — direct numerical reproductions of the paper's controlled illustrations of the maximization-bias mechanism: the single-update bias demonstration under iid Gaussian noise, the closed-form prediction for uniform errors, and the polynomial function approximation example.
2. **Supplementary tabular experiments** (`toy_mdp.py`, `toy_mdp_scan.py`) — tabular Q-learning on a maximization-bias MDP showing the same mechanism survives under episodic, bootstrapped learning.
3. **Lightweight substitute for Atari** (`train.py`, `run_all.sh`) — DQN and Double DQN trained on CartPole-v1 (standard and noisy reward) and LunarLander-v3, in place of the paper's Atari evaluation.

## File map

```
.
├── agent.py              # DQN + Double DQN (single class, double=True flag)
├── env_utils.py          # NoisyRewardWrapper for the noisy CartPole variant
├── train.py              # Deep RL training loop + Monte Carlo bias evaluation
│
├── paper_figure1.py      # Single-update Gaussian bias demonstration
├── paper_theorem2.py     # Closed-form prediction under uniform errors
├── paper_figure2.py      # Polynomial function approximation example
│
├── toy_mdp.py            # Maximization-bias MDP at fixed N=10
├── toy_mdp_scan.py       # Same MDP, action-count scan N=2..32
│
├── run_all.sh            # Run every experiment from scratch
├── make_plots.py         # Generate all figures from saved results
│
├── results/              # JSON outputs (one per experiment)
└── figures/              # Generated PDFs/PNGs
```

## Setup

```bash
pip install -r requirements.txt
```

If `gymnasium[box2d]` fails on macOS, install swig first: `brew install swig`.

## Run

```bash
bash run_all.sh            # all experiments end-to-end (~40-70 min on CPU)
python make_plots.py       # regenerate figures from saved results
```

`run_all.sh` skips experiments whose result file already exists, so re-running is cheap.

To run a single experiment directly:

```bash
python paper_figure1.py    # ~5 s
python paper_theorem2.py   # ~2 s
python paper_figure2.py    # ~2 s
python toy_mdp.py          # ~30 s
python toy_mdp_scan.py     # ~3 min
# Deep RL is invoked through run_all.sh
```

## Headline results

- **Mechanism reproduction**: matches the paper's reported state-space-averaged bias to two decimal places in all three configurations of the polynomial function approximation example (e.g., +3.35 vs ours +3.3465 for the degree-9 case); empirical Monte Carlo agrees with the closed-form (m-1)/(m+1) to five decimal places at m=1024.
- **Supplementary tabular**: Q-learning's converged Q(A, left) climbs from -0.085 at N=2 to +0.038 at N=32, exactly the monotone-in-N pattern predicted by the paper's action-count lower bound; Double-Q stays flat at the ε-greedy floor across the entire sweep.
- **Lightweight Atari substitute**: Double DQN's bias magnitude is smaller than DQN's in all three settings (the paper's central mechanistic claim). DQN's positive overestimation appears on noisy CartPole and LunarLander; the policy-quality advantage of Double DQN, which the paper observes only well into long Atari training, does not yet emerge within our much shorter training budgets.
