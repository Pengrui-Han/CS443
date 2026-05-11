"""
Empirical test of Theorem 2 from van Hasselt et al. (2016).

Theorem 2 states: if estimation errors eps_a are independent and
uniformly distributed on [-1, 1], then E[max_a eps_a] = (m-1)/(m+1).

This is a closed-form prediction (no asymptotics), so we expect the
Monte Carlo estimate to match (m-1)/(m+1) to about 1/sqrt(N_trials).
"""
import numpy as np
import json
import os

ACTION_COUNTS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
N_TRIALS = 100_000
SEED = 0


def main():
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(SEED)
    print(f"Testing Theorem 2 ({N_TRIALS:,} trials per m)")
    print()
    print(f"{'m':>5}  {'empirical E[max eps]':>22}  "
          f"{'theory (m-1)/(m+1)':>22}  {'abs diff':>10}")
    print("-" * 70)
    out = {"action_counts": ACTION_COUNTS, "n_trials": N_TRIALS, "results": []}
    for m in ACTION_COUNTS:
        eps = rng.uniform(-1.0, 1.0, size=(N_TRIALS, m))
        emp = float(eps.max(axis=1).mean())
        theory = (m - 1) / (m + 1)
        out["results"].append({"m": m, "empirical": emp, "theory": theory})
        print(f"{m:>5}  {emp:>+22.6f}  {theory:>+22.6f}  {abs(emp-theory):>10.5f}")
    with open("results/paper_theorem2.json", "w") as f:
        json.dump(out, f)
    print()
    print("Saved results/paper_theorem2.json")


if __name__ == "__main__":
    main()
