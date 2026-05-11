"""
Training loop. Tracks:
  - Episode return (learning curve)
  - Estimated V(s) at start states (the agent's prediction)
  - True discounted return from start states (Monte Carlo)
  -> overestimation = estimate - true
"""
import os
import json
import numpy as np
import gymnasium as gym
from agent import DQNAgent
from env_utils import make_env


def evaluate_true_return(env_id, agent, n_episodes=10, gamma=0.99, max_steps=1000):
    """
    Run greedy policy from initial states; compute Monte Carlo discounted return
    AND the agent's estimate of V(s_0). Compare them to measure overestimation.
    """
    env = gym.make(env_id)
    estimates, true_returns = [], []
    for _ in range(n_episodes):
        s, _ = env.reset()
        v_est = agent.estimate_value(s)
        estimates.append(v_est)

        G, discount = 0.0, 1.0
        for _ in range(max_steps):
            a = agent.select_action(s, greedy=True)
            s, r, terminated, truncated, _ = env.step(a)
            G += discount * r
            discount *= gamma
            if terminated or truncated:
                break
        true_returns.append(G)
    env.close()
    return float(np.mean(estimates)), float(np.mean(true_returns))


def train(
    env_id,
    double=False,
    seed=0,
    total_steps=30_000,
    eval_every=2_000,
    log_every=1_000,
    eps_decay_steps=15_000,
    buffer_warmup=1_000,
    noisy_reward=False,
    noise_sigma=1.0,
    verbose=True,
):
    env = make_env(env_id, noisy=noisy_reward, sigma=noise_sigma, seed=seed)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    agent = DQNAgent(
        obs_dim=obs_dim,
        n_actions=n_actions,
        double=double,
        eps_decay_steps=eps_decay_steps,
        seed=seed,
    )

    history = {
        "env_id": env_id,
        "double": double,
        "seed": seed,
        "noisy_reward": noisy_reward,
        "noise_sigma": noise_sigma if noisy_reward else 0.0,
        "total_steps": total_steps,
        "step": [],
        "episode_return": [],
        "eval_step": [],
        "v_estimate": [],
        "true_return": [],
        "overestimation": [],
    }

    s, _ = env.reset(seed=seed)
    ep_return = 0.0
    ep_count = 0
    recent_returns = []

    for step in range(1, total_steps + 1):
        a = agent.select_action(s)
        s2, r, terminated, truncated, _ = env.step(a)
        done = terminated or truncated
        agent.buffer.push(s, a, r, s2, float(terminated))
        s = s2
        ep_return += r

        if len(agent.buffer) >= buffer_warmup:
            agent.update()

        if done:
            recent_returns.append(ep_return)
            history["step"].append(step)
            history["episode_return"].append(ep_return)
            ep_return = 0.0
            ep_count += 1
            s, _ = env.reset()

        if verbose and step % log_every == 0:
            avg = np.mean(recent_returns[-20:]) if recent_returns else 0.0
            tag = "DDQN" if double else "DQN "
            print(
                f"  [{tag}|seed={seed}] step={step:6d} eps={agent.epsilon():.3f} "
                f"avg_return(last20)={avg:7.2f} eps_done={ep_count}"
            )

        if step % eval_every == 0:
            v_est, true_ret = evaluate_true_return(env_id, agent, n_episodes=10)
            history["eval_step"].append(step)
            history["v_estimate"].append(v_est)
            history["true_return"].append(true_ret)
            history["overestimation"].append(v_est - true_ret)
            if verbose:
                print(f"      eval -> V_est={v_est:7.2f} true_return={true_ret:7.2f} bias={v_est - true_ret:+7.2f}")

    env.close()
    return history


def save_history(history, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    suffix = "_noisy" if history.get("noisy_reward") else ""
    name = f"{history['env_id']}{suffix}_{'ddqn' if history['double'] else 'dqn'}_seed{history['seed']}.json"
    path = os.path.join(out_dir, name)
    with open(path, "w") as f:
        json.dump(history, f)
    return path
