"""
Action-count scan on the Sutton & Barto Ex. 6.7 toy MDP.

Theory (van Hasselt 2016, Theorem 1): the upward bias of Q-learning's
max operator scales with the number of actions being maxed over. We
sweep N_B (the number of actions available in state B) from 2 to 32
and measure two quantities at convergence:

  1. Q(A, left)  -- this should be 0 in expectation (state A is a no-op
                    that bootstraps from B; the true value of going to
                    B and then terminating is -0.1, but Q-learning's
                    max-bias inflates it). Higher = more bias.

  2. P(left from A) -- the policy-level consequence. Optimal is eps/2
                       (= 5%); any excess is the agent being fooled.

Each setting is averaged over many independent runs.
"""
import numpy as np
import json
import os

EPS = 0.1
ALPHA = 0.1
GAMMA = 1.0
N_EPISODES = 300
N_RUNS = 1000
ACTION_COUNTS = [2, 3, 4, 6, 8, 12, 16, 24, 32]


def run_q_learning(seed, n_b):
    rng = np.random.default_rng(seed)
    QA = np.zeros(2)
    QB = np.zeros(n_b)
    left_taken = 0
    # Track Q(A, left) over time so we can report convergence value
    QA_left_history = np.zeros(N_EPISODES)
    left_history = np.zeros(N_EPISODES)
    for ep in range(N_EPISODES):
        if rng.random() < EPS:
            a = rng.integers(2)
        else:
            a = rng.choice(np.flatnonzero(QA == QA.max()))
        if a == 0:
            left_history[ep] = 1.0
            if rng.random() < EPS:
                b = rng.integers(n_b)
            else:
                b = rng.choice(np.flatnonzero(QB == QB.max()))
            r = rng.normal(-0.1, 1.0)
            QB[b] += ALPHA * (r - QB[b])
            QA[0] += ALPHA * (GAMMA * QB.max() - QA[0])
        else:
            QA[1] += ALPHA * (-QA[1])
        QA_left_history[ep] = QA[0]
    return QA_left_history, left_history


def run_double_q_learning(seed, n_b):
    rng = np.random.default_rng(seed)
    QA1, QA2 = np.zeros(2), np.zeros(2)
    QB1, QB2 = np.zeros(n_b), np.zeros(n_b)
    QA_left_history = np.zeros(N_EPISODES)
    left_history = np.zeros(N_EPISODES)
    for ep in range(N_EPISODES):
        if rng.random() < EPS:
            a = rng.integers(2)
        else:
            s = QA1 + QA2
            a = rng.choice(np.flatnonzero(s == s.max()))
        if a == 0:
            left_history[ep] = 1.0
            if rng.random() < EPS:
                b = rng.integers(n_b)
            else:
                s = QB1 + QB2
                b = rng.choice(np.flatnonzero(s == s.max()))
            r = rng.normal(-0.1, 1.0)
            if rng.random() < 0.5:
                QB1[b] += ALPHA * (r - QB1[b])
            else:
                QB2[b] += ALPHA * (r - QB2[b])
            if rng.random() < 0.5:
                a_star = rng.choice(np.flatnonzero(QB1 == QB1.max()))
                QA1[0] += ALPHA * (GAMMA * QB2[a_star] - QA1[0])
            else:
                a_star = rng.choice(np.flatnonzero(QB2 == QB2.max()))
                QA2[0] += ALPHA * (GAMMA * QB1[a_star] - QA2[0])
        else:
            if rng.random() < 0.5:
                QA1[1] += ALPHA * (-QA1[1])
            else:
                QA2[1] += ALPHA * (-QA2[1])
        # Q(A, left) for evaluation = average of both tables
        QA_left_history[ep] = 0.5 * (QA1[0] + QA2[0])
    return QA_left_history, left_history


def main():
    os.makedirs("results", exist_ok=True)
    print(f"Action scan: N_B in {ACTION_COUNTS}, {N_RUNS} runs each")
    print(f"True Q(A, left) = -0.1   (so any positive Q is upward bias)")
    print()
    print(f"{'N_B':>4}  {'Q-learn Q(A,L)':>15}  {'DoubleQ Q(A,L)':>15}  "
          f"{'Q-learn %left':>14}  {'DoubleQ %left':>14}")
    print("-" * 75)

    out = {"action_counts": ACTION_COUNTS, "n_runs": N_RUNS,
           "n_episodes": N_EPISODES, "eps_greedy_floor": EPS / 2,
           "results": []}

    for n_b in ACTION_COUNTS:
        q_bias = 0.0
        dq_bias = 0.0
        q_left = 0.0
        dq_left = 0.0
        for r in range(N_RUNS):
            qh, ql = run_q_learning(seed=r, n_b=n_b)
            dqh, dql = run_double_q_learning(seed=10000 + r, n_b=n_b)
            # Average Q(A, left) over the last 50 episodes = "converged"
            q_bias += qh[-50:].mean()
            dq_bias += dqh[-50:].mean()
            q_left += ql[-50:].mean()
            dq_left += dql[-50:].mean()
        q_bias /= N_RUNS
        dq_bias /= N_RUNS
        q_left /= N_RUNS
        dq_left /= N_RUNS

        out["results"].append({
            "n_b": n_b,
            "q_learning_Q_A_left": q_bias,
            "double_q_Q_A_left": dq_bias,
            "q_learning_pct_left": q_left,
            "double_q_pct_left": dq_left,
        })
        print(f"{n_b:>4}  {q_bias:>+15.4f}  {dq_bias:>+15.4f}  "
              f"{q_left*100:>13.2f}%  {dq_left*100:>13.2f}%")

    with open("results/toy_mdp_scan.json", "w") as f:
        json.dump(out, f)
    print()
    print("Saved results/toy_mdp_scan.json")


if __name__ == "__main__":
    main()
