"""
Model 04: Cloud Cluster Autoscaling via Conservative Q-Learning (Offline CQL)
B-Tech AIML Reinforcement Learning Suite — Safarbek Hamroyev
"""
import argparse, json, os
import numpy as np


class CloudClusterEnv:
    def __init__(self, steps: int = 180, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.steps = steps
        self.actions = [-1, 0, 1, 2]
        self.reset()

    def reset(self) -> np.ndarray:
        self.t, self.nodes, self.rps = 0, 6, 300.0
        return self._obs()

    def _obs(self) -> np.ndarray:
        util = np.clip(self.rps / (self.nodes * 80.0), 0.0, 2.0)
        return np.array([util, self.nodes / 20.0, self.rps / 1200.0, np.sin(2 * np.pi * self.t / 60.0)])

    def step(self, action_idx: int):
        self.nodes = int(np.clip(self.nodes + self.actions[action_idx], 2, 24))
        self.rps = float(np.clip(450.0 + 320.0 * np.sin(2 * np.pi * self.t / 60.0) + self.rng.normal(0, 35.0), 80.0, 1400.0))
        util = self.rps / (self.nodes * 80.0)
        reward = -0.18 * self.nodes - 14.0 * (max(0.0, util - 0.85) ** 2)
        self.t += 1
        return self._obs(), reward, self.t >= self.steps, {"sla_violation": float(util > 0.85), "nodes": self.nodes}


def collect_offline_logs(n_transitions: int = 4000, seed: int = 42):
    env = CloudClusterEnv(steps=n_transitions, seed=seed)
    s, logs = env.reset(), []
    for _ in range(n_transitions):
        a = 2 if s[0] > 0.80 else (0 if s[0] < 0.45 else 1)
        s_next, r, done, _ = env.step(a)
        logs.append((s, a, r, s_next))
        s = env.reset() if done else s_next
    return logs


class CQLOfflineAgent:
    def __init__(self, obs_dim: int = 4, n_actions: int = 4, alpha: float = 0.6, lr: float = 0.01, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.05, size=(n_actions, obs_dim))
        self.alpha, self.lr = alpha, lr

    def train_offline(self, logs, epochs: int = 25):
        losses = []
        for _ in range(epochs):
            ep_loss = 0.0
            for s, a, r, s_next in logs:
                q_all = self.W @ s
                td_err = np.clip(r + 0.95 * np.max(self.W @ s_next) - q_all[a], -5.0, 5.0)
                exp_q = np.exp(q_all - np.max(q_all))
                probs = exp_q / np.sum(exp_q)
                self.W[a] += self.lr * (td_err + self.alpha) * s
                for act_i in range(len(probs)):
                    self.W[act_i] -= self.lr * self.alpha * probs[act_i] * s
                ep_loss += float(td_err ** 2)
            losses.append(ep_loss / len(logs))
        return losses

    def act(self, s: np.ndarray) -> int:
        return int(np.argmax(self.W @ s))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    epochs = parser.parse_args().epochs
    agent = CQLOfflineAgent()
    losses = agent.train_offline(collect_offline_logs(), epochs=epochs)
    eval_env = CloudClusterEnv(steps=180, seed=99)
    s, sla_flags, node_counts = eval_env.reset(), [], []
    for _ in range(eval_env.steps):
        s, _, done, info = eval_env.step(agent.act(s))
        sla_flags.append(info["sla_violation"]); node_counts.append(info["nodes"])
        if done:
            break
    os.makedirs("outputs", exist_ok=True)
    metrics = {"model": "04_cloud_autoscaling_cql_offline", "offline_epochs": epochs,
               "final_td_loss": round(float(losses[-1]), 4),
               "eval_sla_violation_pct": round(100.0 * float(np.mean(sla_flags)), 2),
               "mean_active_nodes": round(float(np.mean(node_counts)), 2)}
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
