"""
Model 03: Smart Building HVAC & Microgrid Energy Management (A2C + GAE)
B-Tech AIML Reinforcement Learning Suite — Safarbek Hamroyev
"""
import argparse, json, os
import numpy as np


class SmartBuildingHVACEnv:
    def __init__(self, horizon: int = 96, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.horizon = horizon
        self.reset()

    def reset(self) -> np.ndarray:
        self.t, self.temp_in = 0, 22.5
        return self._obs()

    def _exogenous(self, step: int):
        hour = (step * 0.25) % 24.0
        temp_out = 26.0 + 7.5 * np.sin((hour - 9.0) * np.pi / 12.0)
        occupancy = 1.0 if 8.0 <= hour <= 18.0 else 0.15
        tou_price = 0.34 if 14.0 <= hour <= 20.0 else 0.12
        return temp_out, occupancy, tou_price, hour

    def _obs(self) -> np.ndarray:
        temp_out, occ, price, hour = self._exogenous(self.t)
        return np.array([(self.temp_in - 22.5) / 5.0, (temp_out - 25.0) / 10.0, occ,
                         price / 0.35, np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0)])

    def step(self, action: float):
        cooling = float(np.clip(action, 0.0, 1.0))
        temp_out, occ, price, _ = self._exogenous(self.t)
        self.temp_in += 0.12 * (temp_out - self.temp_in) - 1.45 * cooling + 0.45 * occ + self.rng.normal(0, 0.05)
        cost = 4.2 * cooling * price
        viol = max(0.0, abs(self.temp_in - 22.5) - 1.0)
        self.t += 1
        return self._obs(), -cost - 2.5 * (viol ** 2), self.t >= self.horizon, {"energy_cost": cost, "comfort_ok": viol == 0.0}


class A2CAgent:
    def __init__(self, obs_dim: int = 6, lr: float = 0.02, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W_mu = rng.normal(0, 0.1, size=(obs_dim,))
        self.W_v = rng.normal(0, 0.1, size=(obs_dim,))
        self.sigma, self.lr, self.rng = 0.18, lr, rng

    def act(self, obs: np.ndarray):
        mu = 1.0 / (1.0 + np.exp(-float(self.W_mu @ obs)))
        return float(np.clip(mu + self.rng.normal(0, self.sigma), 0.0, 1.0)), mu

    def update_trajectory(self, states, actions, mus, rewards, gamma: float = 0.98, lam: float = 0.95):
        T = len(rewards)
        values = np.array([float(self.W_v @ s) for s in states] + [0.0])
        deltas = np.array(rewards) + gamma * values[1:] - values[:-1]
        adv, gae = np.zeros(T), 0.0
        for t in reversed(range(T)):
            gae = deltas[t] + gamma * lam * gae
            adv[t] = gae
        returns = adv + values[:-1]
        adv = (adv - np.mean(adv)) / (np.std(adv) + 1e-6)
        for t in range(T):
            s = states[t]
            self.W_v += self.lr * np.clip(returns[t] - float(self.W_v @ s), -5.0, 5.0) * s
            grad_logp = ((actions[t] - mus[t]) / (self.sigma ** 2)) * mus[t] * (1.0 - mus[t]) * s
            self.W_mu += 0.5 * self.lr * adv[t] * np.clip(grad_logp, -2.0, 2.0)


def train(episodes: int = 120):
    env, agent, daily_costs, comfort_rates = SmartBuildingHVACEnv(), A2CAgent(), [], []
    for _ in range(episodes):
        obs, states, actions, mus, rewards, ep_cost, ep_ok = env.reset(), [], [], [], [], 0.0, []
        for _ in range(env.horizon):
            a, mu = agent.act(obs)
            next_obs, r, done, info = env.step(a)
            states.append(obs); actions.append(a); mus.append(mu); rewards.append(r)
            ep_cost += info["energy_cost"]; ep_ok.append(float(info["comfort_ok"]))
            obs = next_obs
            if done:
                break
        agent.update_trajectory(states, actions, mus, rewards)
        daily_costs.append(ep_cost); comfort_rates.append(100.0 * np.mean(ep_ok))
    os.makedirs("outputs", exist_ok=True)
    metrics = {"model": "03_building_energy_a2c", "episodes": episodes,
               "mean_daily_cost_usd": round(float(np.mean(daily_costs[-20:])), 2),
               "comfort_compliance_pct": round(float(np.mean(comfort_rates[-20:])), 2)}
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=120)
    train(episodes=parser.parse_args().episodes)
