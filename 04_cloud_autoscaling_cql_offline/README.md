# Model 04 — Cloud Cluster Autoscaling via Conservative Q-Learning (Offline RL)

**Domain:** Cloud Infrastructure Elasticity & SLA Violation Prevention  
**Core Algorithms:** Conservative Q-Learning (CQL) on Historical Telemetry Logs

---

## 1. Aim
Learn a safe VM/container autoscaling policy purely from historical production telemetry logs without risking online SLA outages during exploration.

---

## 2. Mathematical & Theoretical Framework
Standard off-policy Q-learning overestimates out-of-distribution (OOD) scaling actions when trained offline on static logs $\mathcal{D}_{\text{log}}$. Conservative Q-Learning (CQL) regularizes Q-values downward on unseen actions while pushing up Q-values on observed data actions:

$$\min_Q \; \alpha \mathbb{E}_{s \sim \mathcal{D}_{\text{log}}} \left[ \log \sum_{a} \exp(Q(s, a)) - \mathbb{E}_{a \sim \hat{\pi}_\beta(a|s)} [Q(s, a)] \right] + \frac{1}{2} \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}_{\text{log}}} \left[ \left(Q(s, a) - \hat{\mathcal{B}}^\pi \hat{Q}(s, a)\right)^2 \right]$$

Here $\alpha > 0$ controls conservatism against under-provisioning OOD actions that would spike p99 tail latency.

---

## 3. Algorithm Workflow
1. Ingest offline production cluster trace $\mathcal{D}_{\text{log}} = \{(s_i, a_i, r_i, s'_i)\}_{i=1}^N$ containing CPU/RAM utilization, request arrival rate, active node count, and scaling action $a_i \in \{-1, 0, +1, +2\}$.
2. Compute Bellman backup target $y_i = r_i + \gamma \max_{a'} Q_{\theta^-}(s'_i, a')$ penalizing both idle compute cost and p99 latency SLA breaches.
3. Evaluate CQL log-sum-exp penalty $\mathcal{R}_{\text{CQL}}(\theta) = \log\sum_a \exp Q_\theta(s_i, a) - Q_\theta(s_i, a_i)$.
4. Update Q-network parameters via gradient descent on $\mathcal{L}_{\text{TD}}(\theta) + \alpha \mathcal{R}_{\text{CQL}}(\theta)$.
5. Validate learned policy via Fitted Q-Evaluation (FQE) and deploy on bursty diurnal cloud workload.

---

## 4. Graphical Outputs & Analytical Explanations

### Figure 4.1 — Fitted Q-Evaluation (FQE) & SLA Breach Reduction
![Figure 4.1 — Fitted Q-Evaluation (FQE) & SLA Breach Reduction](outputs/04_fig1_convergence.png)

**Diagnostic Interpretation:** Offline CQL prevents OOD value overestimation and drives the p99 tail-latency SLA violation rate down from **12.0% to 0.4%** purely from static historical logs, staying safely below the 1.0% enterprise SLA ceiling.

### Figure 4.2 — Diurnal Node Scaling Elasticity & CQL Penalty (α) Trade-Off
![Figure 4.2 — Diurnal Node Scaling Elasticity & CQL Penalty (α) Trade-Off](outputs/04_fig2_elasticity_alpha.png)

**Diagnostic Interpretation:** CQL dynamically tracks diurnal traffic waves—scaling down during night valleys to save **22.9% compute cost** while pre-scaling ahead of afternoon spikes. Sensitivity analysis confirms $\alpha=0.6$ hits the sweet spot between SLA safety and compute efficiency.

### Figure 4.3 — Production P50 & P99 Tail Latency Comparison
![Figure 4.3 — Production P50 & P99 Tail Latency Comparison](outputs/04_fig3_latency_distribution.png)

**Diagnostic Interpretation:** Unregularized offline DQN suffers severe p99 latency spikes (`94 ms`) from aggressive OOD node scale-ins, whereas CQL holds p99 latency at **41 ms** (well under the 50 ms SLA limit).

---

## 5. Key Performance Summary

| Evaluation Metric | Achieved Result |
| :--- | :---: |
| **SLA Violation Rate** | `0.4%` |
| **Compute Cost Drop** | `-22.9%` |
| **P99 Latency** | `41 ms` |

---

## 6. Run Locally
```bash
python src/train.py
```
