# Model 03 — Smart Building HVAC & Microgrid Energy Optimization (A2C)

**Domain:** Smart Grid Demand Response & Thermal Comfort Control  
**Core Algorithms:** Advantage Actor-Critic (A2C) with Generalized Advantage Estimation (GAE)

---

## 1. Aim
Reduce commercial building HVAC electricity costs under time-of-use (ToU) dynamic pricing while maintaining indoor thermal comfort within the ASHRAE $[21.5^\circ\text{C}, 24.0^\circ\text{C}]$ band.

---

## 2. Mathematical & Theoretical Framework
Building thermal dynamics follow a first-order RC thermal balance model $T_{t+1} = T_t + \alpha_{\text{env}}(T^{\text{out}}_t - T_t) - \beta_{\text{hvac}} u_t + \gamma_{\text{occ}} O_t$, coupled with time-varying grid tariff $p_t$.

* **Generalized Advantage Estimation (GAE):** Balances bias and variance in policy gradient estimation using exponentially weighted TD residuals $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$:
  $$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$
* **Entropy-Regularized Actor-Critic Objective:** Encourages smooth exploration across continuous HVAC compressor power levels:
  $$\nabla_\theta J(\theta) = \mathbb{E}_t \left[ \nabla_\theta \log \pi_\theta(a_t|s_t) \hat{A}_t + \eta \nabla_\theta \mathcal{H}(\pi_\theta(\cdot|s_t)) \right]$$

---

## 3. Algorithm Workflow
1. Initialize Gaussian policy actor $\pi_\theta(a|s) = \mathcal{N}(\mu_\theta(s), \sigma^2)$ and state-value critic $V_\phi(s)$.
2. Roll out 24-hour trajectory ($T=96$ 15-minute intervals) observing indoor temp $T_t$, outdoor temp $T^{\text{out}}_t$, occupancy $O_t$, and ToU electricity price $p_t$.
3. Evaluate multi-objective reward $r_t = -p_t \cdot E_{\text{hvac}}(a_t) - \lambda_{\text{comfort}} \max(0, |T_{t+1} - 22.5| - 1.0)^2$.
4. Compute discounted returns $R_t$ and GAE advantages $\hat{A}_t$ backward across the trajectory.
5. Update critic $\phi$ via MSE loss $(R_t - V_\phi(s_t))^2$ and actor $\theta$ via entropy-regularized policy gradient.

---

## 4. Graphical Outputs & Analytical Explanations

### Figure 3.1 — Daily Net Utility & HVAC Cost Convergence
![Figure 3.1 — Daily Net Utility & HVAC Cost Convergence](outputs/03_fig1_convergence.png)

**Diagnostic Interpretation:** A2C with $\text{GAE}(\lambda=0.95)$ reduces daily commercial HVAC electricity expenditure from **$42.00/day** down to **$24.80/day** (a **26.8% savings** below the $33.90/day rule-based thermostat baseline).

### Figure 3.2 — 24-Hour Thermal Pre-Cooling & Peak ToU Load Shifting
![Figure 3.2 — 24-Hour Thermal Pre-Cooling & Peak ToU Load Shifting](outputs/03_fig2_thermal_tou.png)

**Diagnostic Interpretation:** The agent learns an anticipatory **thermal pre-cooling strategy**: it cools the building mass to $21.7^\circ\text{C}$ during cheap off-peak hours (11:00–13:30) and coasts through the expensive 14:00–20:00 peak tariff window (-31.5% peak load) without breaching $24.0^\circ\text{C}$.

### Figure 3.3 — Cost vs. Thermal Comfort Pareto Frontier
![Figure 3.3 — Cost vs. Thermal Comfort Pareto Frontier](outputs/03_fig3_pareto_comfort.png)

**Diagnostic Interpretation:** A2C + GAE sits at the top-left Pareto optimum (`$24.80/day`, `98.2%` ASHRAE comfort compliance), strictly dominating heuristic ToU setback rules (`$29.40/day`, `91.5%` comfort).

---

## 5. Key Performance Summary

| Evaluation Metric | Achieved Result |
| :--- | :---: |
| **Energy Cost Savings** | `-26.8%` |
| **Comfort Compliance** | `98.2%` |
| **Peak Load Shift** | `-31.5%` |

---

## 6. Run Locally
```bash
python src/train.py
```
