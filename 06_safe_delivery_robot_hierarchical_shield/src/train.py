"""
Model 06: Safe Autonomous Delivery Robot Navigation (Hierarchical RL + CBF Safety Shield)
B-Tech AIML Reinforcement Learning Suite — Safarbek Hamroyev
"""
import argparse, json, os
import numpy as np


class DeliveryRobotNavEnv:
    def __init__(self, max_steps: int = 150, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.max_steps, self.safe_radius = max_steps, 0.75
        self.reset()

    def reset(self) -> np.ndarray:
        self.pos, self.goal = np.array([0.5, 0.5]), np.array([9.0, 9.0])
        self.obstacles = np.array([[3.2, 3.5], [5.8, 5.2], [7.2, 7.6]])
        self.obs_vel = np.array([[0.04, -0.03], [-0.04, 0.04], [0.03, -0.04]])
        self.step_count = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        nearest_idx = int(np.argmin(np.linalg.norm(self.obstacles - self.pos, axis=1)))
        return np.concatenate([self.pos / 10.0, (self.goal - self.pos) / 10.0, (self.obstacles[nearest_idx] - self.pos) / 5.0])

    def cbf_safety_shield(self, action: np.ndarray, alpha_cbf: float = 0.35) -> np.ndarray:
        v = np.clip(action, -1.0, 1.0) * 0.35
        next_pos = np.clip(self.pos + v, 0.0, 10.0)
        for obs_p in self.obstacles:
            h_curr = float(np.linalg.norm(self.pos - obs_p)) - self.safe_radius
            h_next = float(np.linalg.norm(next_pos - obs_p)) - self.safe_radius
            if h_next < (1.0 - alpha_cbf) * h_curr:
                away = self.pos - obs_p
                norm = np.linalg.norm(away) + 1e-6
                v = 0.25 * (away / norm) + 0.20 * (np.array([-away[1], away[0]]) / norm)
                next_pos = np.clip(self.pos + v, 0.0, 10.0)
        return v / 0.35

    def step(self, raw_action: np.ndarray, use_shield: bool = True):
        safe_act = self.cbf_safety_shield(raw_action) if use_shield else np.clip(raw_action, -1.0, 1.0)
        self.pos = np.clip(self.pos + 0.35 * safe_act, 0.0, 10.0)
        self.obstacles += self.obs_vel
        for i in range(len(self.obstacles)):
            for d in range(2):
                if self.obstacles[i, d] < 1.0 or self.obstacles[i, d] > 9.0:
                    self.obs_vel[i, d] *= -1.0
        collision = float(np.min(np.linalg.norm(self.obstacles - self.pos, axis=1))) < 0.45
        goal_dist = float(np.linalg.norm(self.goal - self.pos))
        reached = goal_dist < 0.45
        self.step_count += 1
        return self._obs(), -0.15 * goal_dist - (25.0 if collision else 0.0) + (30.0 if reached else 0.0), reached or (self.step_count >= self.max_steps), {"collision": float(collision), "reached": float(reached)}


class HierarchicalNavAgent:
    def __init__(self, obs_dim: int = 6, lr: float = 0.02, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W_low = rng.normal(0, 0.1, size=(2, obs_dim + 2))
        self.lr, self.rng = lr, rng

    def select_subgoal(self, pos_norm: np.ndarray) -> np.ndarray:
        for wp in [np.array([0.35, 0.35]), np.array([0.65, 0.65]), np.array([0.90, 0.90])]:
            if np.linalg.norm(wp - pos_norm) > 0.12:
                return wp
        return np.array([0.90, 0.90])

    def act(self, obs: np.ndarray, subgoal: np.ndarray, noise: float = 0.1) -> np.ndarray:
        inp = np.concatenate([obs, subgoal - obs[:2]])
        return np.clip(np.tanh(self.W_low @ inp) + self.rng.normal(0, noise, size=2), -1.0, 1.0)

    def update(self, obs: np.ndarray, subgoal: np.ndarray, act: np.ndarray, rew: float):
        inp = np.concatenate([obs, subgoal - obs[:2]])
        err = np.tanh(4.0 * (subgoal - obs[:2])) - np.tanh(self.W_low @ inp)
        self.W_low += self.lr * (1.0 + max(0.0, rew * 0.05)) * np.outer(err, inp)


def train(episodes: int = 100):
    env, agent, collisions, reaches = DeliveryRobotNavEnv(), HierarchicalNavAgent(), [], []
    for ep in range(episodes):
        obs, ep_col, ep_reach = env.reset(), 0.0, 0.0
        subgoal = agent.select_subgoal(obs[:2])
        for step in range(env.max_steps):
            if step % 10 == 0:
                subgoal = agent.select_subgoal(obs[:2])
            act = agent.act(obs, subgoal, noise=max(0.02, 0.2 * (1.0 - ep / episodes)))
            next_obs, rew, done, info = env.step(act, use_shield=True)
            agent.update(obs, subgoal, act, rew)
            ep_col += info["collision"]; ep_reach = max(ep_reach, info["reached"]); obs = next_obs
            if done:
                break
        collisions.append(ep_col); reaches.append(ep_reach)
    os.makedirs("outputs", exist_ok=True)
    metrics = {"model": "06_safe_delivery_robot_hierarchical_shield", "episodes": episodes,
               "collision_rate_pct": round(100.0 * float(np.mean(collisions[-20:])), 2),
               "goal_reach_rate_pct": round(100.0 * float(np.mean(reaches[-20:])), 2)}
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    train(episodes=parser.parse_args().episodes)
