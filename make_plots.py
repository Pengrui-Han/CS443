"""
Generate figures from results/.

Produces:
  figures/learning_curves.{pdf,png}    - Learning curves for each env
  figures/overestimation.{pdf,png}     - V_estimate vs Monte Carlo true return,
                                         and the bias, for each env
  figures/summary.txt                  - Final-stage summary table
"""
import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt

RES = os.path.join(os.path.dirname(__file__), "results")
FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 120,
})

COLORS = {"DQN": "#d62728", "Double DQN": "#1f77b4"}


def load_runs(env_id, noisy=False):
    suffix = "_noisy" if noisy else ""
    pattern = os.path.join(RES, f"{env_id}{suffix}_*.json")
    files = sorted(glob.glob(pattern))
    runs = {"DQN": [], "Double DQN": []}
    for f in files:
        with open(f) as fh:
            h = json.load(fh)
        if h.get("noisy_reward", False) != noisy:
            continue
        key = "Double DQN" if h["double"] else "DQN"
        runs[key].append(h)
    return runs


def aligned_learning_curve(runs, n_bins=60):
    if not runs:
        return None, None, None
    max_step = min(max(r["step"]) for r in runs if r["step"])
    edges = np.linspace(0, max_step, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    binned = []
    for r in runs:
        steps = np.asarray(r["step"])
        rets = np.asarray(r["episode_return"])
        idx = np.digitize(steps, edges) - 1
        means = []
        for b in range(n_bins):
            mask = idx == b
            means.append(rets[mask].mean() if mask.any() else np.nan)
        binned.append(means)
    binned = np.array(binned)
    for row in binned:
        last = np.nan
        for i in range(len(row)):
            if np.isnan(row[i]):
                row[i] = last
            else:
                last = row[i]
    mean = np.nanmean(binned, axis=0)
    std = np.nanstd(binned, axis=0)
    return centers, mean, std


def plot_learning_curves(runs, ax, title):
    for label in ["DQN", "Double DQN"]:
        if not runs[label]:
            continue
        x, m, s = aligned_learning_curve(runs[label])
        if x is None:
            continue
        ax.plot(x, m, label=f"{label} (n={len(runs[label])})", color=COLORS[label], linewidth=2)
        ax.fill_between(x, m - s, m + s, color=COLORS[label], alpha=0.2)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Episode return")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)


def plot_overestimation(runs, ax_est, ax_bias, title):
    for label in ["DQN", "Double DQN"]:
        if not runs[label]:
            continue
        eval_steps = np.array(runs[label][0]["eval_step"])
        v_ests = np.array([r["v_estimate"] for r in runs[label]])
        true_rets = np.array([r["true_return"] for r in runs[label]])
        biases = v_ests - true_rets

        v_mean, v_std = v_ests.mean(0), v_ests.std(0)
        t_mean = true_rets.mean(0)
        b_mean, b_std = biases.mean(0), biases.std(0)

        ax_est.plot(eval_steps, v_mean, color=COLORS[label], linewidth=2,
                    label=f"{label}: V estimate")
        ax_est.fill_between(eval_steps, v_mean - v_std, v_mean + v_std,
                            color=COLORS[label], alpha=0.15)
        ax_est.plot(eval_steps, t_mean, color=COLORS[label], linewidth=2,
                    linestyle="--", label=f"{label}: MC true return")

        ax_bias.plot(eval_steps, b_mean, color=COLORS[label], linewidth=2, label=label)
        ax_bias.fill_between(eval_steps, b_mean - b_std, b_mean + b_std,
                             color=COLORS[label], alpha=0.2)

    ax_est.set_xlabel("Environment steps")
    ax_est.set_ylabel("Value")
    ax_est.set_title(f"{title}: V(s0) estimate vs MC return")
    ax_est.legend(loc="best", fontsize=8)
    ax_est.grid(alpha=0.3)

    ax_bias.axhline(0, color="black", linewidth=0.7, linestyle=":")
    ax_bias.set_xlabel("Environment steps")
    ax_bias.set_ylabel("Bias = V_est - true return")
    ax_bias.set_title(f"{title}: Overestimation bias")
    ax_bias.legend(loc="best")
    ax_bias.grid(alpha=0.3)


def plot_toy_mdp():
    path = os.path.join(RES, "toy_mdp.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        d = json.load(f)
    q = np.array(d["q_learning_left_pct"])
    dq = np.array(d["double_q_left_pct"])
    floor = d["eps_greedy_floor"]
    eps = np.arange(1, len(q) + 1)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(eps, q, color=COLORS["DQN"], linewidth=2,
            label=f"Q-learning  (final {d['final_q_left_pct']*100:.1f}%)")
    ax.plot(eps, dq, color=COLORS["Double DQN"], linewidth=2,
            label=f"Double Q-learning  (final {d['final_dq_left_pct']*100:.1f}%)")
    ax.axhline(floor, color="black", linestyle=":", linewidth=1,
               label=f"Optimal (eps/2 = {floor*100:.0f}%)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("P(choose 'left' from A)")
    ax.set_title(f"Sutton & Barto Ex. 6.7  -  max bias  (avg over {d['n_runs']} runs)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, max(q.max(), dq.max()) * 1.1)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "toy_mdp.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "toy_mdp.png"), bbox_inches="tight")
    print("Saved figures/toy_mdp.{pdf,png}")
    return True


def plot_paper_theorem2():
    path = os.path.join(RES, "paper_theorem2.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        d = json.load(f)
    ms = np.array([r["m"] for r in d["results"]])
    emp = np.array([r["empirical"] for r in d["results"]])
    th = np.array([r["theory"] for r in d["results"]])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(ms, th, "k--", linewidth=1.5, label=r"Theory:  $(m{-}1)/(m{+}1)$")
    ax.plot(ms, emp, "o", color=COLORS["DQN"], markersize=8,
            label=f"Empirical ({d['n_trials']:,} trials)")
    ax.set_xscale("log")
    ax.set_xticks(ms)
    ax.set_xticklabels([str(m) for m in ms], rotation=0)
    ax.set_xlabel("Number of actions  m")
    ax.set_ylabel(r"$E[\max_a \varepsilon_a]$")
    ax.set_title("Theorem 2: uniform errors on $[-1,1]$")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "paper_theorem2.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "paper_theorem2.png"), bbox_inches="tight")
    print("Saved figures/paper_theorem2.{pdf,png}")
    return True


def plot_paper_figure1():
    path = os.path.join(RES, "paper_figure1.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        d = json.load(f)
    ms = np.array([r["m"] for r in d["results"]])
    q_mean = np.array([r["q_bias_mean"] for r in d["results"]])
    q_std = np.array([r["q_bias_std"] for r in d["results"]])
    dq_mean = np.array([r["double_q_bias_mean"] for r in d["results"]])
    dq_std = np.array([r["double_q_bias_std"] for r in d["results"]])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.4
    x = np.arange(len(ms))
    se_q = q_std / np.sqrt(d["n_trials"])
    se_dq = dq_std / np.sqrt(d["n_trials"])
    ax.bar(x - width/2, q_mean, width, yerr=se_q, color=COLORS["DQN"],
           label="Q-learning: max_a Q(s, a) - V_*(s)", capsize=3)
    ax.bar(x + width/2, dq_mean, width, yerr=se_dq, color=COLORS["Double DQN"],
           label="Double-Q:   Q'(s, argmax_a Q(s, a)) - V_*(s)", capsize=3)
    ax.axhline(0, color="black", linewidth=0.5)
    # Asymptotic reference line: E[max of m IID N(0,1)] ~ sqrt(2 ln m)
    ax.plot(x, np.sqrt(2 * np.log(ms)), "k--", linewidth=1, alpha=0.7,
            label=r"Asymptotic bound  $\sqrt{2\,\ln m}$")
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlabel("Number of actions  m")
    ax.set_ylabel("Bias  (Q estimate $-$ true value)")
    ax.set_title("Reproduction of van Hasselt et al. (2016) Figure 1\n"
                 f"({d['n_trials']:,} trials per bar)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "paper_figure1.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "paper_figure1.png"), bbox_inches="tight")
    print("Saved figures/paper_figure1.{pdf,png}")
    return True


def plot_toy_mdp_scan():
    path = os.path.join(RES, "toy_mdp_scan.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        d = json.load(f)
    ns = np.array([r["n_b"] for r in d["results"]])
    q_bias = np.array([r["q_learning_Q_A_left"] for r in d["results"]])
    dq_bias = np.array([r["double_q_Q_A_left"] for r in d["results"]])
    q_left = np.array([r["q_learning_pct_left"] for r in d["results"]])
    dq_left = np.array([r["double_q_pct_left"] for r in d["results"]])
    floor = d["eps_greedy_floor"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    ax.plot(ns, q_bias, "o-", color=COLORS["DQN"], linewidth=2, label="Q-learning")
    ax.plot(ns, dq_bias, "s-", color=COLORS["Double DQN"], linewidth=2, label="Double Q-learning")
    ax.axhline(-0.1, color="black", linestyle=":", linewidth=1, label="True Q(A, left) = -0.1")
    ax.axhline(0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("Number of actions in state B")
    ax.set_ylabel("Converged Q(A, left)")
    ax.set_title("Max-bias scales with action count\n(van Hasselt 2016, Thm. 1)")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels(ns)

    ax = axes[1]
    ax.plot(ns, q_left * 100, "o-", color=COLORS["DQN"], linewidth=2, label="Q-learning")
    ax.plot(ns, dq_left * 100, "s-", color=COLORS["Double DQN"], linewidth=2, label="Double Q-learning")
    ax.axhline(floor * 100, color="black", linestyle=":", linewidth=1,
               label=f"Optimal (eps/2 = {floor*100:.0f}%)")
    ax.set_xlabel("Number of actions in state B")
    ax.set_ylabel("P(choose 'left' from A)  [%]")
    ax.set_title("Policy-level consequence of max-bias")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels(ns)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "toy_mdp_scan.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "toy_mdp_scan.png"), bbox_inches="tight")
    print("Saved figures/toy_mdp_scan.{pdf,png}")
    return True


def main():
    plot_paper_theorem2()
    plot_paper_figure1()
    plot_toy_mdp()
    plot_toy_mdp_scan()
    settings = []
    for env, noisy, label in [
        ("CartPole-v1",   False, "CartPole (standard)"),
        ("CartPole-v1",   True,  "CartPole (noisy reward)"),
        ("LunarLander-v3", False, "LunarLander"),
    ]:
        runs = load_runs(env, noisy=noisy)
        if any(runs.values()):
            settings.append((label, runs))

    if not settings:
        print("No results found in", RES)
        return

    n = len(settings)

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    for col, (label, runs) in enumerate(settings):
        plot_learning_curves(runs, axes[0, col], label)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "learning_curves.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "learning_curves.png"), bbox_inches="tight")
    print(f"Saved figures/learning_curves.{{pdf,png}}  ({n} settings)")

    fig, axes = plt.subplots(2, n, figsize=(5 * n, 7), squeeze=False)
    for col, (label, runs) in enumerate(settings):
        plot_overestimation(runs, axes[0, col], axes[1, col], label)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "overestimation.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "overestimation.png"), bbox_inches="tight")
    print(f"Saved figures/overestimation.{{pdf,png}}    ({n} settings)")

    lines = []
    header = f"{'Setting':<28}{'Method':<14}{'V_est':>10}{'TrueRet':>10}{'Bias':>10}{'FinalRet':>10}{'Seeds':>8}"
    lines.append(header)
    lines.append("-" * len(header))
    for label, runs in settings:
        for method in ["DQN", "Double DQN"]:
            if not runs[method]:
                continue
            v_est = np.mean([np.mean(r["v_estimate"][-3:]) for r in runs[method]])
            tr = np.mean([np.mean(r["true_return"][-3:]) for r in runs[method]])
            bias = v_est - tr
            fr = np.mean([np.mean(r["episode_return"][-20:]) for r in runs[method]])
            n_seeds = len(runs[method])
            lines.append(
                f"{label:<28}{method:<14}{v_est:>10.2f}{tr:>10.2f}{bias:>+10.2f}{fr:>10.2f}{n_seeds:>8d}"
            )
    table = "\n".join(lines)
    print("\n" + table)
    with open(os.path.join(FIG, "summary.txt"), "w") as f:
        f.write(table + "\n")
    print(f"\nSaved figures/summary.txt")


if __name__ == "__main__":
    main()
