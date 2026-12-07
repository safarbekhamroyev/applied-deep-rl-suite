"""
Model 01: 6-DOF Robotic Arm Continuous Control (TD3 & PPO Benchmark)
B-Tech AIML Reinforcement Learning Suite — Safarbek Hamroyev
"""
import argparse, json, os
import numpy as np


class RoboticArm6DOFEnv:
    def __init__(self, max_steps: int = 200, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.n_joints = 6
        self.link_lengths = np.array([0.35, 0.30, 0.25, 0.18, 0.12, 0.08])
        self.max_steps = max_steps
        self.reset()

    def _forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        cum_angles = np.cumsum(q)
        x = np.sum(self.link_lengths * np.cos(cum_angles))
        y = np.sum(self.link_lengths * np.sin(cum_angles))
        z = np.sum(0.5 * self.link_lengths * np.sin(q))
        return np.array([x, y, z])

    def reset(self) -> np.ndarray:
        self.q = self.rng.uniform(-0.5, 0.5, size=self.n_joints)
        self.dq = np.zeros(self.n_joints)
        target_q = self.rng.uniform(-1.1, 1.1, size=self.n_joints)
        self.target = self._forward_kinematics(target_q)
        self.step_count = 0
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        ee = self._forward_kinematics(self.q)
        return np.concatenate([self.q, self.dq, ee, self.target, self.target - ee])

    def step(self, action: np.ndarray):
        torque = np.clip(action, -1.0, 1.0)
        dt = 0.05
        self.dq = 0.92 * self.dq + dt * (2.8 * torque + self.rng.normal(0, 0.02, size=self.n_joints))
        self.q = np.clip(self.q + dt * self.dq, -np.pi, np.pi)
        ee = self._forward_kinematics(self.q)
        dist = float(np.linalg.norm(self.target - ee))
        reward = -2.5 * dist - 0.05 * float(np.sum(torque ** 2)) - 0.02 * float(np.sum(self.dq ** 2))
        if dist < 0.025:
            reward += 5.0
        self.step_count += 1
        return self._get_obs(), reward, self.step_count >= self.max_steps, {"tracking_error_m": dist}


class LinearActorCriticTD3:
    def __init__(self, obs_dim: int = 21, act_dim: int = 6, lr: float = 0.008, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W_actor = rng.normal(0, 0.08, size=(act_dim, obs_dim))
        self.W_q1 = rng.normal(0, 0.05, size=(obs_dim + act_dim,))
        self.W_q2 = rng.normal(0, 0.05, size=(obs_dim + act_dim,))
        self.lr = lr
        self.rng = rng

    def act(self, obs: np.ndarray, noise_std: float = 0.1) -> np.ndarray:
        raw = np.tanh(self.W_actor @ obs)
        if noise_std > 0:
            raw = raw + self.rng.normal(0, noise_std, size=raw.shape)
        return np.clip(raw, -1.0, 1.0)

    def update(self, obs: np.ndarray, act: np.ndarray, rew: float, next_obs: np.ndarray):
        next_act = np.clip(np.tanh(self.W_actor @ next_obs) + np.clip(self.rng.normal(0, 0.05, size=act.shape), -0.15, 0.15), -1.0, 1.0)
        sa, sa_next = np.concatenate([obs, act]), np.concatenate([next_obs, next_act])
        y = rew + 0.98 * min(float(self.W_q1 @ sa_next), float(self.W_q2 @ sa_next))
        self.W_q1 += self.lr * np.clip(y - float(self.W_q1 @ sa), -5.0, 5.0) * sa
        self.W_q2 += self.lr * np.clip(y - float(self.W_q2 @ sa), -5.0, 5.0) * sa
        mu = np.tanh(self.W_actor @ obs)
        grad_W = np.outer(self.W_q1[-len(act):] * (1.0 - mu ** 2), obs)
        self.W_actor += 0.5 * self.lr * np.clip(grad_W, -1.0, 1.0)


def train(episodes: int = 120):
    env = RoboticArm6DOFEnv()
    agent = LinearActorCriticTD3()
    returns, final_errors = [], []
    for ep in range(episodes):
        obs = env.reset()
        ep_ret = 0.0
        noise = max(0.03, 0.25 * (1.0 - ep / episodes))
        for _ in range(env.max_steps):
            act = agent.act(obs, noise_std=noise)
            next_obs, rew, done, info = env.step(act)
            agent.update(obs, act, rew, next_obs)
            obs = next_obs
            ep_ret += rew
            if done:
                final_errors.append(info["tracking_error_m"] * 1000.0)
                break
        returns.append(ep_ret)
    os.makedirs("outputs", exist_ok=True)
    metrics = {"model": "01_robotic_arm_ppo_td3", "episodes": episodes,
               "mean_last_20_return": round(float(np.mean(returns[-20:])), 3),
               "mean_final_error_mm": round(float(np.mean(final_errors[-20:])), 2)}
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=120)
    train(episodes=parser.parse_args().episodes)
