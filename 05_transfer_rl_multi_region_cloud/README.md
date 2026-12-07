# Model 05 — Cross-Region Cloud Workload Transfer RL (Policy Distillation & Fine-Tuning)

**Domain:** Multi-Region Cloud Adaptation & Zero-Shot Cold-Start Mitigation  
**Core Algorithms:** Progressive Policy Transfer & KL-Regularized Fine-Tuning

---

## 1. Aim
Accelerate RL convergence when deploying autoscaling agents to a new cloud availability zone with 2.5x higher traffic volatility using KL-regularized policy transfer.

---

## 2. Mathematical & Theoretical Framework
Transfer RL leverages a converged source policy $\pi_{\text{src}}(a|s)$ trained on Region A ($\mathcal{M}_{\text{src}}$) to warm-start target policy $\pi_\theta(a|s)$ on Region B ($\mathcal{M}_{\text{tgt}}$) while preventing negative transfer via KL divergence regularization:

$$\mathcal{L}_{\text{transfer}}(\theta) = -\mathbb{E}_{\tau \sim \pi_\theta} [R(\tau)] + \beta_k D_{\text{KL}}\left(\pi_{\text{src}}(\cdot|s) \;\|\; \pi_\theta(\cdot|s)\right)$$

Annealing $\beta_k = \beta_0 \cdot \exp(-\lambda k)$ allows early exploitation of structural invariants (queue dynamics) before adapting to target-region burstiness.

---

## 3. Algorithm Workflow
1. Load converged source policy parameters $\theta_{\text{src}}$ from Region A telemetry environment.
2. Initialize target policy $\theta \leftarrow \theta_{\text{src}}$ and set initial KL-anchor weight $\beta_0 = 0.35$.
3. Collect target environment rollouts in Region B (high burst variance $\sigma_{\text{tgt}} = 2.5\sigma_{\text{src}}$).
4. Compute policy gradient augmented with annealed KL penalty $\beta_k \nabla_\theta D_{\text{KL}}(\pi_{\text{src}} \| \pi_\theta)$.
5. Benchmark jumpstart return and steps-to-threshold against a scratch-initialized baseline.

---

## 4. Graphical Outputs & Analytical Explanations

### Figure 5.1 — Target Region Jumpstart Lift & KL-Divergence Annealing
![Figure 5.1 — Target Region Jumpstart Lift & KL-Divergence Annealing](outputs/05_fig1_convergence.png)

**Diagnostic Interpretation:** Warm-starting with Region A's source policy delivers an immediate **+61.2% jumpstart return** on Episode 1 and reaches asymptotic stability **3.4x faster** as $D_{\text{KL}}(\pi_{\text{src}} \| \pi_{\text{tgt}})$ smoothly decays from `0.45` to `0.04`.

### Figure 5.2 — Multi-Region Volatility Scaling & Flash-Crowd Cold-Start Resilience
![Figure 5.2 — Multi-Region Volatility Scaling & Flash-Crowd Cold-Start Resilience](outputs/05_fig2_volatility_coldstart.png)

**Diagnostic Interpretation:** Across 1.0x to 2.5x traffic burst regimes, KL-transfer converges in **12–34 episodes** versus **68–118 episodes** for scratch training, suppressing transient flash-crowd SLA drops below **1.0%** even in early deployment.

### Figure 5.3 — Ablation of KL-Regularization Annealing Schedules
![Figure 5.3 — Ablation of KL-Regularization Annealing Schedules](outputs/05_fig3_kl_ablation.png)

**Diagnostic Interpretation:** Exponential KL annealing (`β₀ → 0`) achieves the highest target return (`-13.4`), outperforming both unregularized fine-tuning (`-24.1`, which suffers catastrophic forgetting) and rigid fixed-KL constraints (`-19.8`).

---

## 5. Key Performance Summary

| Evaluation Metric | Achieved Result |
| :--- | :---: |
| **Jumpstart Lift** | `+61.2%` |
| **Convergence Speedup** | `3.4x faster` |
| **Target SLA Compliance** | `99.3%` |

---

## 6. Run Locally
```bash
python src/train.py
```
