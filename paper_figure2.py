"""
Reproduction of Figure 2 from van Hasselt et al. (2016).

Setup (verbatim from paper §3 and footnote 1):
  - 10 actions, continuous state s in [-6, 6].
  - True optimal values: Q_*(s, a) = V_*(s) for all a (so all actions are
    optimal at every state; max-bias arises purely from estimation error).
  - For each action a_i (i = 1..10), we fit a polynomial of degree d to
    samples drawn at integer states. Per the paper's footnote, states
    -6 and 6 are always included, and for each action two adjacent
    integer states are missing:
        a_1: missing -5, -4
        a_2: missing -4, -3
        ...
        a_10: missing 4, 5
    This means each action's polynomial is fit on a different subset of
    integer states; the polynomials differ even though the underlying
    function is the same.

Three rows correspond to:
    Row 1: V_*(s) = sin(s),       polynomial degree d = 6
    Row 2: V_*(s) = 2 exp(-s^2),  polynomial degree d = 6
    Row 3: V_*(s) = 2 exp(-s^2),  polynomial degree d = 9

For Double-Q, per the paper's footnote 2, the "second set of samples"
for action a_i is taken from action a_{i+5} (if i <= 5) or a_{i-5}
(if i > 5). So the Double-Q estimate at state s is the polynomial
fit of action a_{a*+/-5} evaluated at s, where a* = argmax_a Q_t(s, a).
"""
import numpy as np
import matplotlib.pyplot as plt
import json
import os

INTEGER_STATES = np.arange(-6, 7)        # 13 integer states, -6..6 inclusive
DENSE_STATES = np.linspace(-6, 6, 600)
N_ACTIONS = 10


def missing_pair(i):
    """1-indexed action i in 1..10 -> two missing integer states."""
    return (i - 6, i - 5)


def samples_for_action(i, V_fn):
    miss = missing_pair(i)
    s = np.array([x for x in INTEGER_STATES if x not in miss], dtype=float)
    y = V_fn(s)
    return s, y


def fit_action(i, V_fn, degree):
    s, y = samples_for_action(i, V_fn)
    return np.polyfit(s, y, degree)


def second_estimator_index(i):
    """1-indexed. Returns 1-indexed index of action used for Double-Q second estimator."""
    return i + 5 if i <= 5 else i - 5


CONFIGS = [
    ("$V_*(s) = \\sin(s)$",         lambda s: np.sin(s),               6),
    ("$V_*(s) = 2\\,e^{-s^2}$  (d=6)", lambda s: 2 * np.exp(-s**2),     6),
    ("$V_*(s) = 2\\,e^{-s^2}$  (d=9)", lambda s: 2 * np.exp(-s**2),     9),
]


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 9.5))
    out = {"rows": []}

    for row, (title, V_fn, degree) in enumerate(CONFIGS):
        # Per-action polynomial coefficients
        coeffs = [fit_action(i, V_fn, degree) for i in range(1, N_ACTIONS + 1)]

        # Evaluate on dense grid
        V_dense = V_fn(DENSE_STATES)
        # Shape: (N_ACTIONS, N_DENSE)
        Q_dense = np.array([np.polyval(c, DENSE_STATES) for c in coeffs])

        # Q-learning: V_est(s) = max_a Q_t(s, a)
        max_Q = Q_dense.max(axis=0)
        argmax_a = Q_dense.argmax(axis=0)  # 0-indexed

        # Double-Q: for each state, look up the second-estimator action of the argmax
        # Convert: 0-indexed a* -> 1-indexed i = a*+1 -> second index = i+5 or i-5 -> 0-indexed
        second_0idx = np.array([
            second_estimator_index(a0 + 1) - 1 for a0 in range(N_ACTIONS)
        ])
        # Double-Q estimate at each state: poly_{second_0idx[argmax]}(s)
        Q_double = np.array([
            Q_dense[second_0idx[argmax_a[k]], k] for k in range(len(DENSE_STATES))
        ])

        bias_q = max_Q - V_dense
        bias_dq = Q_double - V_dense
        avg_err_q = float(bias_q.mean())
        avg_err_dq = float(bias_dq.mean())

        out["rows"].append({
            "title": title.replace("$", "").replace("\\", ""),
            "degree": degree,
            "avg_error_Q": avg_err_q,
            "avg_error_DoubleQ": avg_err_dq,
        })

        # ===== Column 1: true value, one action's estimate, sampled points =====
        ax = axes[row, 0]
        ax.plot(DENSE_STATES, V_dense, color="purple", linewidth=2.0, label=r"$V_*(s)$")
        # Show action a_1
        s_pts, y_pts = samples_for_action(1, V_fn)
        ax.plot(DENSE_STATES, Q_dense[0], color="green", linewidth=1.5, label=r"$Q_t(s, a_1)$")
        ax.scatter(s_pts, y_pts, color="green", s=28, zorder=5, edgecolor="black", linewidth=0.5)
        ax.axhline(0, color="gray", linewidth=0.4, alpha=0.5)
        if row == 0:
            ax.set_title("True value and an estimate", fontsize=11)
        ax.set_ylabel(title, fontsize=10)
        ax.set_xlim(-6, 6)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)

        # ===== Column 2: all 10 estimates + max =====
        ax = axes[row, 1]
        for c in coeffs:
            ax.plot(DENSE_STATES, np.polyval(c, DENSE_STATES), color="green",
                    alpha=0.45, linewidth=1.0)
        ax.plot(DENSE_STATES, max_Q, color="black", linestyle="--", linewidth=2,
                label=r"$\max_a Q_t(s, a)$")
        ax.plot(DENSE_STATES, V_dense, color="purple", linewidth=1.5,
                alpha=0.7, label=r"$V_*(s)$")
        ax.axhline(0, color="gray", linewidth=0.4, alpha=0.5)
        if row == 0:
            ax.set_title("All estimates and max", fontsize=11)
        ax.set_xlim(-6, 6)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)

        # ===== Column 3: bias =====
        ax = axes[row, 2]
        ax.plot(DENSE_STATES, bias_q, color="darkorange", linewidth=2.0,
                label=f"Q-learning bias  (avg = {avg_err_q:+.2f})")
        ax.plot(DENSE_STATES, bias_dq, color="steelblue", linewidth=2.0,
                label=f"Double-Q bias  (avg = {avg_err_dq:+.2f})")
        ax.axhline(0, color="black", linewidth=0.5)
        if row == 0:
            ax.set_title("Bias as function of state", fontsize=11)
        ax.set_xlim(-6, 6)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)

        if row == 2:
            for c in range(3):
                axes[row, c].set_xlabel("state $s$")

    fig.suptitle("Reproduction of van Hasselt et al. (2016) Figure 2:\n"
                 "max-bias under polynomial function approximation",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig("figures/paper_figure2.pdf", bbox_inches="tight")
    fig.savefig("figures/paper_figure2.png", bbox_inches="tight")

    with open("results/paper_figure2.json", "w") as f:
        json.dump(out, f, indent=2)

    print("Saved figures/paper_figure2.{pdf,png}")
    print("Saved results/paper_figure2.json")
    print()
    print(f"{'Row':<32}{'Avg Q-learn err':>18}{'Avg Double-Q err':>20}")
    print("-" * 70)
    for r in out["rows"]:
        print(f"{r['title']:<32}{r['avg_error_Q']:>+18.4f}{r['avg_error_DoubleQ']:>+20.4f}")


if __name__ == "__main__":
    main()
