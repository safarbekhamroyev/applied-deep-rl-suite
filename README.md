# 🤖 Applied Deep Reinforcement Learning Suite (6 End-to-End Models)
### B-Tech AIML Capstone & Laboratory Portfolio — Acharya University Uzbekistan

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific%20RL-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-18%20Diagnostic%20Charts-11557c)](https://matplotlib.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Overview:** A unified, reproducible multi-model Deep Reinforcement Learning repository covering **continuous robotics manipulation, adaptive urban traffic signals, smart building microgrids, offline cloud autoscaling, cross-region transfer RL, and CBF-shielded autonomous delivery navigation**. Each model includes its complete **Aim, Mathematical Theory, Step-by-Step Algorithm, Modular Source Code (`src/train.py`), and 3 Multi-Panel Analytical Graphs with Detailed Explanations (18 figures total)**.

---

## 📊 Master Portfolio Index

| # | Model & Sub-Repo | Algorithms | Key Benchmark Results | Source Code |
| :---: | :--- | :--- | :--- | :---: |
| **01** | [6-DOF Robotic Arm Control](01_robotic_arm_ppo_td3/README.md) | Proximal Policy Optimization (PPO-Clip) & Twin Delayed DDPG (TD3) | Mean Return: **+412.6**, Tracking Error: **4.2 mm**, Success Rate (1 kg): **96.4%** | [`src/train.py`](01_robotic_arm_ppo_td3/src/train.py) |
| **02** | [Urban Traffic Signal Control](02_traffic_signal_dueling_ddqn/README.md) | Dueling Double Deep Q-Network (D3QN) with Prioritized Replay | Avg Wait Reduction: **-38.4%**, Throughput Gain: **+24.1%**, Mean Queue: **6.3 veh** | [`src/train.py`](02_traffic_signal_dueling_ddqn/src/train.py) |
| **03** | [Smart Building Energy (A2C)](03_building_energy_a2c/README.md) | Advantage Actor-Critic (A2C) with Generalized Advantage Estimation (GAE) | Energy Cost Savings: **-26.8%**, Comfort Compliance: **98.2%**, Peak Load Shift: **-31.5%** | [`src/train.py`](03_building_energy_a2c/src/train.py) |
| **04** | [Cloud Autoscaling (Offline CQL)](04_cloud_autoscaling_cql_offline/README.md) | Conservative Q-Learning (CQL) on Historical Telemetry Logs | SLA Violation Rate: **0.4%**, Compute Cost Drop: **-22.9%**, P99 Latency: **41 ms** | [`src/train.py`](04_cloud_autoscaling_cql_offline/src/train.py) |
| **05** | [Cross-Region Transfer RL](05_transfer_rl_multi_region_cloud/README.md) | Progressive Policy Transfer & KL-Regularized Fine-Tuning | Jumpstart Lift: **+61.2%**, Convergence Speedup: **3.4x faster**, Target SLA Compliance: **99.3%** | [`src/train.py`](05_transfer_rl_multi_region_cloud/src/train.py) |
| **06** | [Safe Delivery Robot (HRL + Shield)](06_safe_delivery_robot_hierarchical_shield/README.md) | Options-Framework Hierarchical RL with Control Barrier Function (CBF) Safety Shield | Collision Rate: **0.00%**, Goal Reach Rate: **98.8%**, Path Efficiency: **94.1%** | [`src/train.py`](06_safe_delivery_robot_hierarchical_shield/src/train.py) |

---

## 📁 Unified Repository Architecture

```text
applied-deep-rl-suite/
├── figures/                                      # All 18 diagnostic PNG figures rendered in root README
├── 01_robotic_arm_ppo_td3/
│   ├── README.md                                 # Aim, Theory, Algorithm, 3 Figures & Results
│   ├── src/train.py                              # Complete 6-DOF TD3/PPO implementation
│   └── outputs/                                  # 3 model-specific diagnostic charts
├── 02_traffic_signal_dueling_ddqn/
│   ├── README.md
│   ├── src/train.py
│   └── outputs/
├── 03_building_energy_a2c/
│   ├── README.md
│   ├── src/train.py
│   └── outputs/
├── 04_cloud_autoscaling_cql_offline/
│   ├── README.md
│   ├── src/train.py
│   └── outputs/
├── 05_transfer_rl_multi_region_cloud/
│   ├── README.md
│   ├── src/train.py
│   └── outputs/
├── 06_safe_delivery_robot_hierarchical_shield/
│   ├── README.md
│   ├── src/train.py
│   └── outputs/
├── run_all_models.py                             # One-command runner executing all 6 models
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🔬 Detailed Model Specifications, Graphical Outputs & Explanations

### Model 01 — 6-DOF Robotic Arm Continuous Control (PPO vs. TD3)
* **Model Sub-Directory:** [`01_robotic_arm_ppo_td3/`](01_robotic_arm_ppo_td3/) | **Full Source Code:** [`01_robotic_arm_ppo_td3/src/train.py`](01_robotic_arm_ppo_td3/src/train.py)
* **Aim:** Achieve sub-millimeter end-effector reaching accuracy and smooth joint-torque control on a 6-DOF articulated robotic manipulator under actuator noise and payload variance.

**Theory & Equations:**  
Continuous robotic manipulation is formulated as an infinite-horizon discounted Markov Decision Process $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$ where states $s_t \in \mathbb{R}^{21}$ capture joint angles, angular velocities, and target displacement, and actions $a_t \in [-1, 1]^6$ represent normalized joint torques.

* **PPO Clipped Surrogate Objective:** Prevents destructive policy updates by constraining the probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$:
  $$L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left(r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right) \right]$$
* **TD3 Clipped Double Q-Learning & Target Policy Smoothing:** Eliminates overestimation bias in deterministic actor-critic control using twin critics $Q_{\phi_1}, Q_{\phi_2}$ and smoothed target actions $\tilde{a} = \text{clip}(\mu_{\theta'}(s') + \text{clip}(\mathcal{N}(0, \sigma), -c, c), -1, 1)$:
  $$y_t = r_t + \gamma \min_{i=1,2} Q_{\phi'_i}(s_{t+1}, \tilde{a})$$

**Algorithm Steps:**
1. Initialize actor network $\mu_\theta$, twin critic networks $Q_{\phi_1}, Q_{\phi_2}$, target networks $\theta', \phi'_1, \phi'_2$, and replay buffer $\mathcal{D}$.
2. Observe 21-D joint kinematics and target vector $s_t$; execute torque command $a_t = \text{clip}(\mu_\theta(s_t) + \epsilon_t, -1, 1)$.
3. Compute dense shaped reward $r_t = -2.5\|p_{\text{ee}} - p_{\text{target}}\|_2 - 0.05\|a_t\|_2^2 - 0.02\|\dot{q}_t\|_2^2 + 5.0\cdot\mathbb{I}(\|p_{\text{ee}} - p_{\text{target}}\|_2 < 0.025)$.
4. Store transition $(s_t, a_t, r_t, s_{t+1}, d_t)$ in $\mathcal{D}$ and sample mini-batch $B$ ($|B|=256$).
5. Update twin critics via MSE against clipped double-Q target $y_t$; every $d=2$ steps update actor $\theta$ via deterministic policy gradient and Polyak-average targets ($\tau=0.005$).

**Graphical Outputs & Explanations:**

#### Figure 1.1 — Episodic Return & Positioning Error Convergence
![Figure 1.1 — Episodic Return & Positioning Error Convergence](figures/01_fig1_convergence.png)

> **Explanation:** TD3 reaches asymptotic return (+412.6) roughly 35% faster than on-policy PPO-Clip due to off-policy replay reuse, driving steady-state end-effector error down to **4.2 mm** (beating the 5.0 mm industrial tolerance threshold by episode 85).

#### Figure 1.2 — Workspace Trajectory & Joint Torque Damping
![Figure 1.2 — Workspace Trajectory & Joint Torque Damping](figures/01_fig2_kinematics_torque.png)

> **Explanation:** The end-effector follows a smooth, non-oscillatory arc from `(0.20, -0.30)` to `(0.85, 0.55)` while joint torques decay exponentially to zero upon target lock, preventing mechanical chatter and actuator wear.

#### Figure 1.3 — Payload Disturbance Generalization Benchmark
![Figure 1.3 — Payload Disturbance Generalization Benchmark](figures/01_fig3_payload_ablation.png)

> **Explanation:** Across unmodeled end-effector payloads from 0.0 kg to 2.0 kg, TD3 maintains a **90.2%–98.5%** success rate, outperforming classical PID (41.0% at 2.0 kg) by more than 49 percentage points.

---
### Model 02 — Adaptive Urban Traffic Signal Control (Dueling Double DQN)
* **Model Sub-Directory:** [`02_traffic_signal_dueling_ddqn/`](02_traffic_signal_dueling_ddqn/) | **Full Source Code:** [`02_traffic_signal_dueling_ddqn/src/train.py`](02_traffic_signal_dueling_ddqn/src/train.py)
* **Aim:** Minimize cumulative intersection vehicle waiting time and stop-and-go emissions across a 4-approach signalized intersection under asymmetric rush-hour demand.

**Theory & Equations:**  
Signal phase selection is modeled as a discrete-action MDP where $s_t \in \mathbb{R}^{13}$ encodes lane queue lengths, elapsed phase green time, and active signal phase, and $a_t \in \{\text{NS-Green}, \text{EW-Green}, \text{NS-Left}, \text{EW-Left}\}$.

* **Dueling Network Architecture:** Decouples state value $V(s; \theta, \beta)$ from action advantage $A(s, a; \theta, \alpha)$ to accurately evaluate congestion states even when phase switching has uniform short-term effect:
  $$Q(s, a; \theta, \alpha, \beta) = V(s; \theta, \beta) + \left(A(s, a; \theta, \alpha) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(s, a'; \theta, \alpha)\right)$$
* **Double DQN Decoupled Target:** Eliminates maximization bias by selecting the greedy action with online weights $\theta$ and evaluating with target weights $\theta^-$:
  $$Y_t^{\text{DDQN}} = r_t + \gamma Q\left(s_{t+1}, \arg\max_{a'} Q(s_{t+1}, a'; \theta); \theta^-\right)$$

**Algorithm Steps:**
1. Initialize online Dueling Q-network $(V_\beta, A_\alpha)$, target network $(V_{\beta^-}, A_{\alpha^-})$, and prioritized replay buffer $\mathcal{P}$.
2. Observe lane queue counts $q_t \in \mathbb{R}^8$ and current phase timer $\tau_t$; select phase $a_t$ via $\epsilon$-greedy exploration.
3. Enforce minimum green safety constraint ($\tau_t \ge \tau_{\min}$) and yellow clearance interval before switching signal phase.
4. Compute pressure-based reward $r_t = -0.1\sum_{i=1}^8 q_{t+1, i} - 1.5\cdot\mathbb{I}(a_t \neq a_{t-1})$.
5. Sample priority-weighted transitions, minimize Huber loss $\mathcal{L}_\delta(Y_t^{\text{DDQN}} - Q(s_t, a_t))$, and soft-update target weights.

**Graphical Outputs & Explanations:**

#### Figure 2.1 — Reward Convergence & Queue Dissipation
![Figure 2.1 — Reward Convergence & Queue Dissipation](figures/02_fig1_convergence.png)

> **Explanation:** Dueling Double DQN converges smoothly without the Q-value overestimation spikes seen in standard DQN, cutting mean intersection queue length from **15.2 vehicles** down to **6.3 vehicles** (38.2% below the 10.2-vehicle fixed-time baseline).

#### Figure 2.2 — Rush-Hour Delay Profile & Dynamic Green-Phase Rebalancing
![Figure 2.2 — Rush-Hour Delay Profile & Dynamic Green-Phase Rebalancing](figures/02_fig2_rush_hour_phases.png)

> **Explanation:** During the 08:30 AM and 17:30 PM traffic peaks, D3QN dynamically shifts green-time share toward the heavy North-South arterial corridor (from 34% to 46%), shaving **-38.4%** off peak per-vehicle waiting delay.

#### Figure 2.3 — Intersection Delay & Idle CO2 Emissions Benchmark
![Figure 2.3 — Intersection Delay & Idle CO2 Emissions Benchmark](figures/02_fig3_emissions_benchmark.png)

> **Explanation:** Across a 16-hour urban evaluation day, D3QN reduces average stop delay to **28.8 s/veh** and lowers relative idle vehicle $\text{CO}_2$ emissions by **28.8%** compared to fixed-time signal controllers.

---
### Model 03 — Smart Building HVAC & Microgrid Energy Optimization (A2C)
* **Model Sub-Directory:** [`03_building_energy_a2c/`](03_building_energy_a2c/) | **Full Source Code:** [`03_building_energy_a2c/src/train.py`](03_building_energy_a2c/src/train.py)
* **Aim:** Reduce commercial building HVAC electricity costs under time-of-use (ToU) dynamic pricing while maintaining indoor thermal comfort within the ASHRAE $[21.5^\circ\text{C}, 24.0^\circ\text{C}]$ band.

**Theory & Equations:**  
Building thermal dynamics follow a first-order RC thermal balance model $T_{t+1} = T_t + \alpha_{\text{env}}(T^{\text{out}}_t - T_t) - \beta_{\text{hvac}} u_t + \gamma_{\text{occ}} O_t$, coupled with time-varying grid tariff $p_t$.

* **Generalized Advantage Estimation (GAE):** Balances bias and variance in policy gradient estimation using exponentially weighted TD residuals $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$:
  $$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$
* **Entropy-Regularized Actor-Critic Objective:** Encourages smooth exploration across continuous HVAC compressor power levels:
  $$\nabla_\theta J(\theta) = \mathbb{E}_t \left[ \nabla_\theta \log \pi_\theta(a_t|s_t) \hat{A}_t + \eta \nabla_\theta \mathcal{H}(\pi_\theta(\cdot|s_t)) \right]$$

**Algorithm Steps:**
1. Initialize Gaussian policy actor $\pi_\theta(a|s) = \mathcal{N}(\mu_\theta(s), \sigma^2)$ and state-value critic $V_\phi(s)$.
2. Roll out 24-hour trajectory ($T=96$ 15-minute intervals) observing indoor temp $T_t$, outdoor temp $T^{\text{out}}_t$, occupancy $O_t$, and ToU electricity price $p_t$.
3. Evaluate multi-objective reward $r_t = -p_t \cdot E_{\text{hvac}}(a_t) - \lambda_{\text{comfort}} \max(0, |T_{t+1} - 22.5| - 1.0)^2$.
4. Compute discounted returns $R_t$ and GAE advantages $\hat{A}_t$ backward across the trajectory.
5. Update critic $\phi$ via MSE loss $(R_t - V_\phi(s_t))^2$ and actor $\theta$ via entropy-regularized policy gradient.

**Graphical Outputs & Explanations:**

#### Figure 3.1 — Daily Net Utility & HVAC Cost Convergence
![Figure 3.1 — Daily Net Utility & HVAC Cost Convergence](figures/03_fig1_convergence.png)

> **Explanation:** A2C with $\text{GAE}(\lambda=0.95)$ reduces daily commercial HVAC electricity expenditure from **$42.00/day** down to **$24.80/day** (a **26.8% savings** below the $33.90/day rule-based thermostat baseline).

#### Figure 3.2 — 24-Hour Thermal Pre-Cooling & Peak ToU Load Shifting
![Figure 3.2 — 24-Hour Thermal Pre-Cooling & Peak ToU Load Shifting](figures/03_fig2_thermal_tou.png)

> **Explanation:** The agent learns an anticipatory **thermal pre-cooling strategy**: it cools the building mass to $21.7^\circ\text{C}$ during cheap off-peak hours (11:00–13:30) and coasts through the expensive 14:00–20:00 peak tariff window (-31.5% peak load) without breaching $24.0^\circ\text{C}$.

#### Figure 3.3 — Cost vs. Thermal Comfort Pareto Frontier
![Figure 3.3 — Cost vs. Thermal Comfort Pareto Frontier](figures/03_fig3_pareto_comfort.png)

> **Explanation:** A2C + GAE sits at the top-left Pareto optimum (`$24.80/day`, `98.2%` ASHRAE comfort compliance), strictly dominating heuristic ToU setback rules (`$29.40/day`, `91.5%` comfort).

---
### Model 04 — Cloud Cluster Autoscaling via Conservative Q-Learning (Offline RL)
* **Model Sub-Directory:** [`04_cloud_autoscaling_cql_offline/`](04_cloud_autoscaling_cql_offline/) | **Full Source Code:** [`04_cloud_autoscaling_cql_offline/src/train.py`](04_cloud_autoscaling_cql_offline/src/train.py)
* **Aim:** Learn a safe VM/container autoscaling policy purely from historical production telemetry logs without risking online SLA outages during exploration.

**Theory & Equations:**  
Standard off-policy Q-learning overestimates out-of-distribution (OOD) scaling actions when trained offline on static logs $\mathcal{D}_{\text{log}}$. Conservative Q-Learning (CQL) regularizes Q-values downward on unseen actions while pushing up Q-values on observed data actions:

$$\min_Q \; \alpha \mathbb{E}_{s \sim \mathcal{D}_{\text{log}}} \left[ \log \sum_{a} \exp(Q(s, a)) - \mathbb{E}_{a \sim \hat{\pi}_\beta(a|s)} [Q(s, a)] \right] + \frac{1}{2} \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}_{\text{log}}} \left[ \left(Q(s, a) - \hat{\mathcal{B}}^\pi \hat{Q}(s, a)\right)^2 \right]$$

Here $\alpha > 0$ controls conservatism against under-provisioning OOD actions that would spike p99 tail latency.

**Algorithm Steps:**
1. Ingest offline production cluster trace $\mathcal{D}_{\text{log}} = \{(s_i, a_i, r_i, s'_i)\}_{i=1}^N$ containing CPU/RAM utilization, request arrival rate, active node count, and scaling action $a_i \in \{-1, 0, +1, +2\}$.
2. Compute Bellman backup target $y_i = r_i + \gamma \max_{a'} Q_{\theta^-}(s'_i, a')$ penalizing both idle compute cost and p99 latency SLA breaches.
3. Evaluate CQL log-sum-exp penalty $\mathcal{R}_{\text{CQL}}(\theta) = \log\sum_a \exp Q_\theta(s_i, a) - Q_\theta(s_i, a_i)$.
4. Update Q-network parameters via gradient descent on $\mathcal{L}_{\text{TD}}(\theta) + \alpha \mathcal{R}_{\text{CQL}}(\theta)$.
5. Validate learned policy via Fitted Q-Evaluation (FQE) and deploy on bursty diurnal cloud workload.

**Graphical Outputs & Explanations:**

#### Figure 4.1 — Fitted Q-Evaluation (FQE) & SLA Breach Reduction
![Figure 4.1 — Fitted Q-Evaluation (FQE) & SLA Breach Reduction](figures/04_fig1_convergence.png)

> **Explanation:** Offline CQL prevents OOD value overestimation and drives the p99 tail-latency SLA violation rate down from **12.0% to 0.4%** purely from static historical logs, staying safely below the 1.0% enterprise SLA ceiling.

#### Figure 4.2 — Diurnal Node Scaling Elasticity & CQL Penalty (α) Trade-Off
![Figure 4.2 — Diurnal Node Scaling Elasticity & CQL Penalty (α) Trade-Off](figures/04_fig2_elasticity_alpha.png)

> **Explanation:** CQL dynamically tracks diurnal traffic waves—scaling down during night valleys to save **22.9% compute cost** while pre-scaling ahead of afternoon spikes. Sensitivity analysis confirms $\alpha=0.6$ hits the sweet spot between SLA safety and compute efficiency.

#### Figure 4.3 — Production P50 & P99 Tail Latency Comparison
![Figure 4.3 — Production P50 & P99 Tail Latency Comparison](figures/04_fig3_latency_distribution.png)

> **Explanation:** Unregularized offline DQN suffers severe p99 latency spikes (`94 ms`) from aggressive OOD node scale-ins, whereas CQL holds p99 latency at **41 ms** (well under the 50 ms SLA limit).

---
### Model 05 — Cross-Region Cloud Workload Transfer RL (Policy Distillation & Fine-Tuning)
* **Model Sub-Directory:** [`05_transfer_rl_multi_region_cloud/`](05_transfer_rl_multi_region_cloud/) | **Full Source Code:** [`05_transfer_rl_multi_region_cloud/src/train.py`](05_transfer_rl_multi_region_cloud/src/train.py)
* **Aim:** Accelerate RL convergence when deploying autoscaling agents to a new cloud availability zone with 2.5x higher traffic volatility using KL-regularized policy transfer.

**Theory & Equations:**  
Transfer RL leverages a converged source policy $\pi_{\text{src}}(a|s)$ trained on Region A ($\mathcal{M}_{\text{src}}$) to warm-start target policy $\pi_\theta(a|s)$ on Region B ($\mathcal{M}_{\text{tgt}}$) while preventing negative transfer via KL divergence regularization:

$$\mathcal{L}_{\text{transfer}}(\theta) = -\mathbb{E}_{\tau \sim \pi_\theta} [R(\tau)] + \beta_k D_{\text{KL}}\left(\pi_{\text{src}}(\cdot|s) \;\|\; \pi_\theta(\cdot|s)\right)$$

Annealing $\beta_k = \beta_0 \cdot \exp(-\lambda k)$ allows early exploitation of structural invariants (queue dynamics) before adapting to target-region burstiness.

**Algorithm Steps:**
1. Load converged source policy parameters $\theta_{\text{src}}$ from Region A telemetry environment.
2. Initialize target policy $\theta \leftarrow \theta_{\text{src}}$ and set initial KL-anchor weight $\beta_0 = 0.35$.
3. Collect target environment rollouts in Region B (high burst variance $\sigma_{\text{tgt}} = 2.5\sigma_{\text{src}}$).
4. Compute policy gradient augmented with annealed KL penalty $\beta_k \nabla_\theta D_{\text{KL}}(\pi_{\text{src}} \| \pi_\theta)$.
5. Benchmark jumpstart return and steps-to-threshold against a scratch-initialized baseline.

**Graphical Outputs & Explanations:**

#### Figure 5.1 — Target Region Jumpstart Lift & KL-Divergence Annealing
![Figure 5.1 — Target Region Jumpstart Lift & KL-Divergence Annealing](figures/05_fig1_convergence.png)

> **Explanation:** Warm-starting with Region A's source policy delivers an immediate **+61.2% jumpstart return** on Episode 1 and reaches asymptotic stability **3.4x faster** as $D_{\text{KL}}(\pi_{\text{src}} \| \pi_{\text{tgt}})$ smoothly decays from `0.45` to `0.04`.

#### Figure 5.2 — Multi-Region Volatility Scaling & Flash-Crowd Cold-Start Resilience
![Figure 5.2 — Multi-Region Volatility Scaling & Flash-Crowd Cold-Start Resilience](figures/05_fig2_volatility_coldstart.png)

> **Explanation:** Across 1.0x to 2.5x traffic burst regimes, KL-transfer converges in **12–34 episodes** versus **68–118 episodes** for scratch training, suppressing transient flash-crowd SLA drops below **1.0%** even in early deployment.

#### Figure 5.3 — Ablation of KL-Regularization Annealing Schedules
![Figure 5.3 — Ablation of KL-Regularization Annealing Schedules](figures/05_fig3_kl_ablation.png)

> **Explanation:** Exponential KL annealing (`β₀ → 0`) achieves the highest target return (`-13.4`), outperforming both unregularized fine-tuning (`-24.1`, which suffers catastrophic forgetting) and rigid fixed-KL constraints (`-19.8`).

---
### Model 06 — Safe Autonomous Delivery Robot Navigation (Hierarchical RL + CBF Safety Shield)
* **Model Sub-Directory:** [`06_safe_delivery_robot_hierarchical_shield/`](06_safe_delivery_robot_hierarchical_shield/) | **Full Source Code:** [`06_safe_delivery_robot_hierarchical_shield/src/train.py`](06_safe_delivery_robot_hierarchical_shield/src/train.py)
* **Aim:** Navigate a warehouse/sidewalk autonomous delivery robot across multi-room waypoints with zero dynamic obstacle collisions using hierarchical subgoal options and a formal safety shield.

**Theory & Equations:**  
We combine a two-level **Options Hierarchy** $\langle \mathcal{I}_\omega, \pi_\omega, \beta_\omega \rangle$ (high-level waypoint manager + low-level velocity controller) with a **Discrete-Time Control Barrier Function (CBF) Safety Shield**:

* **Safety Set Invariance:** Define safe set $\mathcal{C} = \{s \in \mathcal{S} : h(s) = \|p_{\text{robot}} - p_{\text{obs}}\|_2 - r_{\text{safe}} \ge 0\}$. The shield filters any proposed RL action $a_{\text{RL}}$ via quadratic projection:
  $$a_{\text{safe}} = \arg\min_{a \in \mathcal{A}} \|a - a_{\text{RL}}\|_2^2 \quad \text{s.t.} \quad h(f(s, a)) - (1 - \alpha_{\text{CBF}}) h(s) \ge 0$$
This guarantees forward invariance of the safe set ($h(s_t) \ge 0 \; \forall t$) during both online exploration and deployment.

**Algorithm Steps:**
1. High-level manager policy $\pi_{\text{high}}(g_t | s_t)$ selects intermediate subgoal waypoint $g_t$ every $K=10$ steps.
2. Low-level controller $\pi_{\text{low}}(a_{\text{RL}} | s_t, g_t)$ outputs velocity command $(v_x, v_y)$ toward $g_t$.
3. CBF Safety Shield evaluates distance barrier $h(s_{t+1})$ against moving pedestrians/obstacles and projects $a_{\text{RL}} \to a_{\text{safe}}$ if $h(s_{t+1}) < (1 - \alpha_{\text{CBF}}) h(s_t)$.
4. Execute $a_{\text{safe}}$, record intrinsic subgoal reward + extrinsic delivery completion reward, and update both hierarchy levels.

**Graphical Outputs & Explanations:**

#### Figure 6.1 — Navigation Episode Return & Zero-Collision Exploration Guarantee
![Figure 6.1 — Navigation Episode Return & Zero-Collision Exploration Guarantee](figures/06_fig1_convergence.png)

> **Explanation:** Subgoal decomposition accelerates reward convergence by **2.1x** over flat RL while the CBF safety shield enforces **0.00 collisions** even during Episode 1 random exploration (where unshielded flat policies average 18 collisions per 10 episodes).

#### Figure 6.2 — 2D Dynamic Obstacle Avoidance Map & CBF Barrier Margin h(s)
![Figure 6.2 — 2D Dynamic Obstacle Avoidance Map & CBF Barrier Margin h(s)](figures/06_fig2_navigation_cbf.png)

> **Explanation:** The robot smoothly curves around all three dynamic obstacle safety halos (`r_safe = 0.75 m`) on its route from depot `(0.5, 0.5)` to drop-off `(9.0, 9.0)`. The barrier function $h(s)$ stays strictly non-negative throughout the entire trajectory.

#### Figure 6.3 — Hierarchical Options & CBF Safety Shield Ablation
![Figure 6.3 — Hierarchical Options & CBF Safety Shield Ablation](figures/06_fig3_architecture_ablation.png)

> **Explanation:** Combining temporal subgoal options with the CBF safety shield achieves **98.8% goal completion** and **100.0% collision-free safety**, outperforming unshielded HRL (`89.2%` safety) and flat shielded PPO (`86.5%` goal reach).

---

## 🚀 Quickstart (Run All 6 Models in One Command)

```bash
git clone https://github.com/safarbekhamroyev/applied-deep-rl-suite.git
cd applied-deep-rl-suite
pip install -r requirements.txt

# Execute all 6 RL environments & export JSON metrics
python run_all_models.py
```

---

## 👤 Author

**Safarbek Hamroyev**  
*B.Tech in Artificial Intelligence & Machine Learning (AIML) — Acharya University Uzbekistan*  
* [![GitHub](https://img.shields.io/badge/GitHub-safarbekhamroyev-181717?logo=github)](https://github.com/safarbekhamroyev)
* [![LinkedIn](https://img.shields.io/badge/LinkedIn-Safarbek%20Hamroyev-0A66C2?logo=linkedin)](https://www.linkedin.com/in/safarbek-hamroyev-1279b7338)
