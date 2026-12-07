# Model 02 — Adaptive Urban Traffic Signal Control (Dueling Double DQN)

**Domain:** Intelligent Transportation Systems & Queue Minimization  
**Core Algorithms:** Dueling Double Deep Q-Network (D3QN) with Prioritized Replay

---

## 1. Aim
Minimize cumulative intersection vehicle waiting time and stop-and-go emissions across a 4-approach signalized intersection under asymmetric rush-hour demand.

---

## 2. Mathematical & Theoretical Framework
Signal phase selection is modeled as a discrete-action MDP where $s_t \in \mathbb{R}^{13}$ encodes lane queue lengths, elapsed phase green time, and active signal phase, and $a_t \in \{\text{NS-Green}, \text{EW-Green}, \text{NS-Left}, \text{EW-Left}\}$.

* **Dueling Network Architecture:** Decouples state value $V(s; \theta, \beta)$ from action advantage $A(s, a; \theta, \alpha)$ to accurately evaluate congestion states even when phase switching has uniform short-term effect:
  $$Q(s, a; \theta, \alpha, \beta) = V(s; \theta, \beta) + \left(A(s, a; \theta, \alpha) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(s, a'; \theta, \alpha)\right)$$
* **Double DQN Decoupled Target:** Eliminates maximization bias by selecting the greedy action with online weights $\theta$ and evaluating with target weights $\theta^-$:
  $$Y_t^{\text{DDQN}} = r_t + \gamma Q\left(s_{t+1}, \arg\max_{a'} Q(s_{t+1}, a'; \theta); \theta^-\right)$$

---

## 3. Algorithm Workflow
1. Initialize online Dueling Q-network $(V_\beta, A_\alpha)$, target network $(V_{\beta^-}, A_{\alpha^-})$, and prioritized replay buffer $\mathcal{P}$.
2. Observe lane queue counts $q_t \in \mathbb{R}^8$ and current phase timer $\tau_t$; select phase $a_t$ via $\epsilon$-greedy exploration.
3. Enforce minimum green safety constraint ($\tau_t \ge \tau_{\min}$) and yellow clearance interval before switching signal phase.
4. Compute pressure-based reward $r_t = -0.1\sum_{i=1}^8 q_{t+1, i} - 1.5\cdot\mathbb{I}(a_t \neq a_{t-1})$.
5. Sample priority-weighted transitions, minimize Huber loss $\mathcal{L}_\delta(Y_t^{\text{DDQN}} - Q(s_t, a_t))$, and soft-update target weights.

---

## 4. Graphical Outputs & Analytical Explanations

### Figure 2.1 — Reward Convergence & Queue Dissipation
![Figure 2.1 — Reward Convergence & Queue Dissipation](outputs/02_fig1_convergence.png)

**Diagnostic Interpretation:** Dueling Double DQN converges smoothly without the Q-value overestimation spikes seen in standard DQN, cutting mean intersection queue length from **15.2 vehicles** down to **6.3 vehicles** (38.2% below the 10.2-vehicle fixed-time baseline).

### Figure 2.2 — Rush-Hour Delay Profile & Dynamic Green-Phase Rebalancing
![Figure 2.2 — Rush-Hour Delay Profile & Dynamic Green-Phase Rebalancing](outputs/02_fig2_rush_hour_phases.png)

**Diagnostic Interpretation:** During the 08:30 AM and 17:30 PM traffic peaks, D3QN dynamically shifts green-time share toward the heavy North-South arterial corridor (from 34% to 46%), shaving **-38.4%** off peak per-vehicle waiting delay.

### Figure 2.3 — Intersection Delay & Idle CO2 Emissions Benchmark
![Figure 2.3 — Intersection Delay & Idle CO2 Emissions Benchmark](outputs/02_fig3_emissions_benchmark.png)

**Diagnostic Interpretation:** Across a 16-hour urban evaluation day, D3QN reduces average stop delay to **28.8 s/veh** and lowers relative idle vehicle $\text{CO}_2$ emissions by **28.8%** compared to fixed-time signal controllers.

---

## 5. Key Performance Summary

| Evaluation Metric | Achieved Result |
| :--- | :---: |
| **Avg Wait Reduction** | `-38.4%` |
| **Throughput Gain** | `+24.1%` |
| **Mean Queue** | `6.3 veh` |

---

## 6. Run Locally
```bash
python src/train.py
```
