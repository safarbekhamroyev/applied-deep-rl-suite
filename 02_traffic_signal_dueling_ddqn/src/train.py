"""
Model 02: Adaptive Urban Traffic Signal Control (Dueling Double DQN)
B-Tech AIML Reinforcement Learning Suite — Safarbek Hamroyev
"""
import argparse, json, os
import numpy as np


class FourWayIntersectionEnv:
    def __init__(self, max_steps: int = 240, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.n_phases = 4
        self.reset()

    def reset(self) -> np.ndarray:
        self.queues = self.rng.integers(2, 10, size=8).astype(float)
        self.phase, self.phase_timer, self.step_count = 0, 0, 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.queues / 30.0, [self.phase_timer / 20.0], np.eye(self.n_phases)[self.phase]])

    def step(self, action: int):
        arrivals = self.rng.poisson(np.array([0.85, 0.75, 0.35, 0.30, 0.80, 0.70, 0.30, 0.35]))
        switch_penalty = 0.0
        if action != self.phase and self.phase_timer >= 2:
            self.phase, self.phase_timer, switch_penalty = action, 0, 1.5
        else:
            self.phase_timer += 1
        discharged = np.zeros(8)
        discharged[self.phase * 2] = min(self.queues[self.phase * 2], 3.5)
        discharged[self.phase * 2 + 1] = min(self.queues[self.phase * 2 + 1], 3.5)
        self.queues = np.clip(self.queues - discharged + arrivals, 0.0, 50.0)
        total_wait = float(np.sum(self.queues))
        self.step_count += 1
        return self._obs(), -0.1 * total_wait - switch_penalty, self.step_count >= self.max_steps, {"total_queue": total_wait}


class DuelingDoubleQAgent:
    def __init__(self, obs_dim: int = 13, n_actions: int = 4, lr: float = 0.015, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W_val = rng.normal(0, 0.05, size=(obs_dim,))
        self.W_adv = rng.normal(0, 0.05, size=(n_actions, obs_dim))
        self.W_val_t, self.W_adv_t = self.W_val.copy(), self.W_adv.copy()
        self.lr, self.n_actions, self.rng = lr, n_actions, rng

    def q_values(self, obs: np.ndarray, target: bool = False) -> np.ndarray:
        wv, wa = (self.W_val_t, self.W_adv_t) if target else (self.W_val, self.W_adv)
        adv = wa @ obs
        return float(wv @ obs) + (adv - np.mean(adv))

    def select_action(self, obs: np.ndarray, eps: float) -> int:
        return int(self.rng.integers(0, self.n_actions)) if self.rng.random() < eps else int(np.argmax(self.q_values(obs)))

    def update(self, s: np.ndarray, a: int, r: float, s_next: np.ndarray):
        best_next = int(np.argmax(self.q_values(s_next, target=False)))
        y = r + 0.96 * float(self.q_values(s_next, target=True)[best_next])
        td = np.clip(y - float(self.q_values(s, target=False)[a]), -5.0, 5.0)
        self.W_val += self.lr * td * s
        self.W_adv[a] += self.lr * td * s
        self.W_adv -= (self.lr * td / self.n_actions) * s
        self.W_val_t = 0.98 * self.W_val_t + 0.02 * self.W_val
        self.W_adv_t = 0.98 * self.W_adv_t + 0.02 * self.W_adv


def train(episodes: int = 120):
    env, agent, avg_queues = FourWayIntersectionEnv(), DuelingDoubleQAgent(), []
    for ep in range(episodes):
        obs, eps, ep_q = env.reset(), max(0.05, 0.5 * (1.0 - ep / episodes)), []
        for _ in range(env.max_steps):
            act = agent.select_action(obs, eps)
            next_obs, rew, done, info = env.step(act)
            agent.update(obs, act, rew, next_obs)
            obs = next_obs
            ep_q.append(info["total_queue"])
            if done:
                break
        avg_queues.append(float(np.mean(ep_q)))
    os.makedirs("outputs", exist_ok=True)
    metrics = {"model": "02_traffic_signal_dueling_ddqn", "episodes": episodes,
               "final_mean_queue": round(float(np.mean(avg_queues[-20:])), 2),
               "queue_reduction_pct": round(100.0 * (1.0 - np.mean(avg_queues[-20:]) / np.mean(avg_queues[:10])), 2)}
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=120)
    train(episodes=parser.parse_args().episodes)
