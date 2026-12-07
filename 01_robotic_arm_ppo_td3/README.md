# Model 01 — 6-DOF Robotic Arm Continuous Control (PPO vs. TD3)

**Domain:** Continuous Robotics Manipulation & Inverse Kinematics  
**Core Algorithms:** Proximal Policy Optimization (PPO-Clip) & Twin Delayed DDPG (TD3)

---

## 1. Aim
Achieve sub-millimeter end-effector reaching accuracy and smooth joint-torque control on a 6-DOF articulated robotic manipulator under actuator noise and payload variance.

---

## 2. Mathematical & Theoretical Framework
Continuous robotic manipulation is formulated as an infinite-horizon discounted Markov Decision Process $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$ where states $s_t \in \mathbb{R}^{21}$ capture joint angles, angular velocities, and target displacement, and actions $a_t \in [-1, 1]^6$ represent normalized joint torques.

* **PPO Clipped Surrogate Objective:** Prevents destructive policy updates by constraining the probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$:
  $$L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right) \right]$$
* **TD3 Clipped Double Q-Learning & Target Policy Smoothing:** Eliminates overestimation bias in deterministic actor-critic control using twin critics $Q_{\phi_1}, Q_{\phi_2}$ and smoothed target actions $\tilde{a} = \text{clip}(\mu_{\theta'}(s') + \text{clip}(\mathcal{N}(0, \sigma), -c, c), -1, 1)$:
  $$y_t = r_t + \gamma \min_{i=1,2} Q_{\phi'_i}(s_{t+1}, \tilde{a})$$

---

## 3. Algorithm Workflow
1. Initialize actor network $\mu_\theta$, twin critic networks $Q_{\phi_1}, Q_{\phi_2}$, target networks $\theta', \phi'_1, \phi'_2$, and replay buffer $\mathcal{D}$.
2. Observe 21-D joint kinematics and target vector $s_t$; execute torque command $a_t = \text{clip}(\mu_\theta(s_t) + \epsilon_t, -1, 1)$.
3. Compute dense shaped reward $r_t = -2.5\|p_{\text{ee}} - p_{\text{target}}\|_2 - 0.05\|a_t\|_2^2 - 0.02\|\dot{q}_t\|_2^2 + 5.0\cdot\mathbb{I}(\|p_{\text{ee}} - p_{\text{target}}\|_2 < 0.025)$.
4. Store transition $(s_t, a_t, r_t, s_{t+1}, d_t)$ in $\mathcal{D}$ and sample mini-batch $B$ ($|B|=256$).
5. Update twin critics via MSE against clipped double-Q target $y_t$; every $d=2$ steps update actor $\theta$ via deterministic policy gradient and Polyak-average targets ($\tau=0.005$).

---

## 4. Graphical Outputs & Analytical Explanations

### Figure 1.1 — Episodic Return & Positioning Error Convergence
![Figure 1.1 — Episodic Return & Positioning Error Convergence](outputs/01_fig1_convergence.png)

**Diagnostic Interpretation:** TD3 reaches asymptotic return (+412.6) roughly 35% faster than on-policy PPO-Clip due to off-policy replay reuse, driving steady-state end-effector error down to **4.2 mm** (beating the 5.0 mm industrial tolerance threshold by episode 85).

### Figure 1.2 — Workspace Trajectory & Joint Torque Damping
![Figure 1.2 — Workspace Trajectory & Joint Torque Damping](outputs/01_fig2_kinematics_torque.png)

**Diagnostic Interpretation:** The end-effector follows a smooth, non-oscillatory arc from `(0.20, -0.30)` to `(0.85, 0.55)` while joint torques decay exponentially to zero upon target lock, preventing mechanical chatter and actuator wear.

### Figure 1.3 — Payload Disturbance Generalization Benchmark
![Figure 1.3 — Payload Disturbance Generalization Benchmark](outputs/01_fig3_payload_ablation.png)

**Diagnostic Interpretation:** Across unmodeled end-effector payloads from 0.0 kg to 2.0 kg, TD3 maintains a **90.2%–98.5%** success rate, outperforming classical PID (41.0% at 2.0 kg) by more than 49 percentage points.

---

## 5. Key Performance Summary

| Evaluation Metric | Achieved Result |
| :--- | :---: |
| **Mean Return** | `+412.6` |
| **Tracking Error** | `4.2 mm` |
| **Success Rate (1 kg)** | `96.4%` |

---

## 6. Run Locally
```bash
python src/train.py
```
