"""
Sutton & Barto Example 6.7: maximization bias demonstration.

Two-state MDP designed to expose max-operator bias:
    Start at A.
      action 'right' -> terminal,  reward = 0
      action 'left'  -> B,          reward = 0
    From B: N_B actions, each -> terminal, reward ~ N(-0.1, 1.0)

True expected return:
    right from A: 0
    left  from A: -0.1   (so 'right' is optimal)

Q-learning with epsilon-greedy: max over many noisy estimates from B
makes Q(A, left) look positive -> agent prefers 'left'. This is the
exact phenomenon Double Q-learning was designed to fix.

This is the cleanest known demonstration of the mechanism: tabular, so
no function-approximation confound, and stochastic enough that max bias
shows up within a few hundred episodes.
"""
import numpy as np
import json
import os

N_B_ACTIONS = 10
EPS = 0.1
ALPHA = 0.1
GAMMA = 1.0
N_EPISODES = 300
N_RUNS = 2000


def run_q_learning(seed):
    rng = np.random.default_rng(seed)
    # State 0 = A (2 actions: 0=left, 1=right), State 1 = B (N_B_ACTIONS)
    QA = np.zeros(2)
    QB = np.zeros(N_B_ACTIONS)
    left_count = np.zeros(N_EPISODES, dtype=np.float64)
    for ep in range(N_EPISODES):
        # Step 1: at A
        if rng.random() < EPS:
            a = rng.integers(2)
        else:
            # Tie-break randomly
            a = rng.choice(np.flatnonzero(QA == QA.max()))
        if a == 0:  # left -> B
            left_count[ep] = 1.0
            # Step 2: at B, pick action, go terminal
            if rng.random() < EPS:
                b = rng.integers(N_B_ACTIONS)
            else:
                b = rng.choice(np.flatnonzero(QB == QB.max()))
            r = rng.normal(-0.1, 1.0)
            QB[b] += ALPHA * (r + 0.0 - QB[b])  # terminal
            # Backup Q(A, left) using max_b Q(B, b)
            QA[0] += ALPHA * (0.0 + GAMMA * QB.max() - QA[0])
        else:  # right -> terminal
            QA[1] += ALPHA * (0.0 + 0.0 - QA[1])
    return left_count


def run_double_q_learning(seed):
    rng = np.random.default_rng(seed)
    QA1, QA2 = np.zeros(2), np.zeros(2)
    QB1, QB2 = np.zeros(N_B_ACTIONS), np.zeros(N_B_ACTIONS)
    left_count = np.zeros(N_EPISODES, dtype=np.float64)
    for ep in range(N_EPISODES):
        if rng.random() < EPS:
            a = rng.integers(2)
        else:
            sumQA = QA1 + QA2
            a = rng.choice(np.flatnonzero(sumQA == sumQA.max()))
        if a == 0:
            left_count[ep] = 1.0
            if rng.random() < EPS:
                b = rng.integers(N_B_ACTIONS)
            else:
                sumQB = QB1 + QB2
                b = rng.choice(np.flatnonzero(sumQB == sumQB.max()))
            r = rng.normal(-0.1, 1.0)
            # Update B's tables
            if rng.random() < 0.5:
                a_star = rng.choice(np.flatnonzero(QB1 == QB1.max()))
                QB1[b] += ALPHA * (r + 0.0 - QB1[b])
            else:
                a_star = rng.choice(np.flatnonzero(QB2 == QB2.max()))
                QB2[b] += ALPHA * (r + 0.0 - QB2[b])
            # Update A's tables: pick one table to update; the OTHER is used to evaluate
            if rng.random() < 0.5:
                a_star = rng.choice(np.flatnonzero(QB1 == QB1.max()))
                QA1[0] += ALPHA * (0.0 + GAMMA * QB2[a_star] - QA1[0])
            else:
                a_star = rng.choice(np.flatnonzero(QB2 == QB2.max()))
                QA2[0] += ALPHA * (0.0 + GAMMA * QB1[a_star] - QA2[0])
        else:
            if rng.random() < 0.5:
                QA1[1] += ALPHA * (0.0 - QA1[1])
            else:
                QA2[1] += ALPHA * (0.0 - QA2[1])
    return left_count


def main():
    os.makedirs('results', exist_ok=True)
    print(f"Toy MDP: {N_RUNS} runs x {N_EPISODES} episodes each")
    q_left = np.zeros(N_EPISODES)
    dq_left = np.zeros(N_EPISODES)
    for r in range(N_RUNS):
        q_left += run_q_learning(seed=r)
        dq_left += run_double_q_learning(seed=N_RUNS + r)
        if (r + 1) % 500 == 0:
            print(f"  run {r+1}/{N_RUNS}")
    q_left /= N_RUNS
    dq_left /= N_RUNS

    # Optimal epsilon-greedy floor: with eps=0.1 and 2 actions,
    # P(left | optimal policy = right) = eps/2 = 0.05.
    out = {
        'n_runs': N_RUNS,
        'n_episodes': N_EPISODES,
        'eps_greedy_floor': EPS / 2,
        'q_learning_left_pct': q_left.tolist(),
        'double_q_left_pct': dq_left.tolist(),
        'final_q_left_pct': float(q_left[-20:].mean()),
        'final_dq_left_pct': float(dq_left[-20:].mean()),
    }
    with open('results/toy_mdp.json', 'w') as f:
        json.dump(out, f)

    print()
    print(f"Optimal eps-greedy 'left' rate:    {EPS/2:.3f} (= eps/2)")
    print(f"Q-learning  'left' rate (final):   {out['final_q_left_pct']:.3f}")
    print(f"Double-Q    'left' rate (final):   {out['final_dq_left_pct']:.3f}")
    print()
    print(f"Saved results/toy_mdp.json")


if __name__ == '__main__':
    main()
