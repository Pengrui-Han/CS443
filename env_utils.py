"""
Reward-noise wrapper. The original Double DQN paper shows that the
overestimation bias is caused by max over noisy estimates. To make this
phenomenon clearly visible in toy environments, we add Gaussian noise
to the reward signal at training time. The noise has zero mean, so the
optimal policy is unchanged, but standard DQN's max operator amplifies
the noise into a positive bias in V(s).
"""
import gymnasium as gym
import numpy as np


class NoisyRewardWrapper(gym.Wrapper):
    def __init__(self, env, sigma=1.0, seed=0):
        super().__init__(env)
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        noise = self.rng.normal(0.0, self.sigma)
        return obs, reward + noise, terminated, truncated, info


def make_env(env_id, noisy=False, sigma=1.0, seed=0):
    env = gym.make(env_id)
    if noisy:
        env = NoisyRewardWrapper(env, sigma=sigma, seed=seed)
    return env
