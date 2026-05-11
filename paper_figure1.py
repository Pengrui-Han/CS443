"""
Direct reproduction of Figure 1 from van Hasselt et al. (2016),
"Deep Reinforcement Learning with Double Q-learning".

Paper setup (verbatim from the figure caption):
    "The orange bars show the bias in a single Q-learning update when
    the action values are Q(s,a) = V_*(s) + eps_a and the errors
    {eps_a} are independent standard normal random variables. The
    second set of action values Q', used for the blue bars, was
    generated identically and independently. All bars are the average
    of 100 repetitions."

We set V_*(s) = 0 WLOG (the bias is translation-invariant). For each
number of actions m, we:
    1) draw eps_a ~ N(0,1), m of them            -> Q estimates
    2) draw eps'_a ~ N(0,1), m of them, indep.   -> Q' estimates
    3) Q-learning bias    = max_a eps_a
    4) Double-Q bias      = eps'_{argmax_a eps_a}
    5) average over N_TRIALS independent repetitions

We use 10,000 repetitions (vs the paper's 100) to get tight error bars.
"""
import numpy as np
import json
import os

ACTION_COUNTS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
N_TRIALS = 10_000
SEED = 0


def main():
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(SEED)

    print(f"Reproducing van Hasselt et al. (2016) Figure 1")
    print(f"N_trials = {N_TRIALS} per action count")
    print()
    print(f"{'m':>5}  {'Q-learn bias':>15}  {'Q-learn std':>13}  "
          f"{'Double-Q bias':>15}  {'Double-Q std':>13}")
    print("-" * 70)

    out = {"action_counts": ACTION_COUNTS, "n_trials": N_TRIALS, "results": []}
    for m in ACTION_COUNTS:
        # Shape: (N_TRIALS, m)
        eps = rng.standard_normal((N_TRIALS, m))
        eps_prime = rng.standard_normal((N_TRIALS, m))

        # Q-learning bias: max_a eps_a
        q_bias = eps.max(axis=1)
        # Double-Q bias: eps'_{argmax_a eps_a}
        argmax = eps.argmax(axis=1)
        dq_bias = eps_prime[np.arange(N_TRIALS), argmax]

        q_mean, q_std = q_bias.mean(), q_bias.std()
        dq_mean, dq_std = dq_bias.mean(), dq_bias.std()
        out["results"].append({
            "m": m,
            "q_bias_mean": float(q_mean),
            "q_bias_std": float(q_std),
            "double_q_bias_mean": float(dq_mean),
            "double_q_bias_std": float(dq_std),
        })
        print(f"{m:>5}  {q_mean:>+15.4f}  {q_std:>13.4f}  "
              f"{dq_mean:>+15.4f}  {dq_std:>13.4f}")

    # Theoretical reference: E[max of m iid N(0,1)] ~ sqrt(2 log m)
    print()
    print("For comparison, the asymptotic upper bound  E[max of m IID N(0,1)] = sqrt(2 ln m):")
    for m in ACTION_COUNTS:
        print(f"  m = {m:>4}:  predicted = {np.sqrt(2*np.log(m)):.4f}")

    with open("results/paper_figure1.json", "w") as f:
        json.dump(out, f)
    print()
    print("Saved results/paper_figure1.json")


if __name__ == "__main__":
    main()
