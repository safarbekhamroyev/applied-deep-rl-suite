"""
Model 05: Cross-Region Cloud Workload Transfer RL (KL-Regularized Fine-Tuning)
B-Tech AIML Reinforcement Learning Suite — Safarbek Hamroyev
"""
import argparse, json, os
import numpy as np


class VolatileRegionEnv:
    def __init__(self, burst_scale: float = 1.0, steps: int = 120, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.burst_scale, self.steps = burst_scale, steps
        self.reset()

    def reset(self) -> np.ndarray:
        self.t, self.nodes, self.load = 0, 8, 0.6
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.array([self.load, self.nodes / 25.0, self.burst_scale / 3.0, 1.0])

    def step(self, action: int):
        self.nodes = int(np.clip(self.nodes + [-1, 0, 1][action], 2, 25))
        rps = 520.0 * self.burst_scale + 220.0 * np.sin(self.t / 10.0) + self.rng.normal(0, 45.0 * self.burst_scale)
        self.load = float(np.clip(rps / (self.nodes * 85.0), 0.05, 2.0))
        self.t += 1
        return self._obs(), -0.15 * self.nodes - 16.0 * (max(0.0, self.load - 0.82) ** 2), self.t >= self.steps


class SoftmaxPolicyAgent:
    def __init__(self, obs_dim: int = 4, n_actions: int = 3, W_init=None, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W = W_init.copy() if W_init is not None else rng.normal(0, 0.05, size=(n_actions, obs_dim))
        self.rng = rng

    def probs(self, s: np.ndarray) -> np.ndarray:
        e = np.exp((self.W @ s) - np.max(self.W @ s))
        return e / np.sum(e)

    def train_episode(self, env: VolatileRegionEnv, lr: float = 0.03, W_anchor=None, beta_kl: float = 0.0):
        s, traj = env.reset(), []
        while True:
            p = self.probs(s)
            a = int(self.rng.choice(len(p), p=p))
            s_next, r, done = env.step(a)
            traj.append((s, a, r, p))
            s = s_next
            if done:
                break
        G, returns = 0.0, []
        for _, _, r, _ in reversed(traj):
            G = r + 0.96 * G
            returns.append(G)
        adv = (np.array(list(reversed(returns))) - np.mean(returns)) / (np.std(returns) + 1e-6)
        for (s_t, a_t, _, p_t), a_norm in zip(traj, adv):
            grad = -np.outer(p_t, s_t)
            grad[a_t] += s_t
            self.W += lr * a_norm * grad
            if W_anchor is not None and beta_kl > 0:
                e_src = np.exp((W_anchor @ s_t) - np.max(W_anchor @ s_t))
                self.W += lr * beta_kl * np.outer((e_src / np.sum(e_src)) - p_t, s_t)
        return float(np.sum([x[2] for x in traj]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=80)
    episodes = parser.parse_args().episodes
    src_env, src_agent = VolatileRegionEnv(burst_scale=1.0, seed=10), SoftmaxPolicyAgent(seed=10)
    for _ in range(100):
        src_agent.train_episode(src_env, lr=0.035)
    tgt_tr, tr_agent = VolatileRegionEnv(burst_scale=2.2, seed=20), SoftmaxPolicyAgent(W_init=src_agent.W, seed=20)
    tr_rets = [tr_agent.train_episode(tgt_tr, lr=0.025, W_anchor=src_agent.W, beta_kl=0.35 * np.exp(-0.04 * ep)) for ep in range(episodes)]
    tgt_sc, sc_agent = VolatileRegionEnv(burst_scale=2.2, seed=20), SoftmaxPolicyAgent(seed=20)
    sc_rets = [sc_agent.train_episode(tgt_sc, lr=0.025) for _ in range(episodes)]
    os.makedirs("outputs", exist_ok=True)
    metrics = {"model": "05_transfer_rl_multi_region_cloud",
               "jumpstart_transfer_return": round(float(np.mean(tr_rets[:5])), 2),
               "jumpstart_scratch_return": round(float(np.mean(sc_rets[:5])), 2),
               "final_transfer_return": round(float(np.mean(tr_rets[-15:])), 2)}
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
