# Numerical Convergence Advantage of Random Start (Ablation Study)

| Optimization Metric | Condition A (Random Start OFF / Pure C&W) | Condition B (Random Start ON / Ours eta=4/255) | Numerical Advantage |
|---|:---:|:---:|:---:|
| **Saturated Pixel Initial Grad Norm (x<0.05 or x>0.95)** | 7.87 | **8.24** | **1.0x Gradient Recovery** |
| **Steps to Reach Target Tau (tau_a = -0.50)** | 24.0 steps | **23.0 steps** | **1.0x Faster Convergence** |
| **s_arc_eot at Step 10** | 0.0521 | **0.0347** | **0.0174 Deeper Drop** |
| **s_arc_eot at Step 20** | -0.4204 | **-0.4275** | **0.0072 Deeper Drop** |
| **s_arc_eot at Step 50** | -0.6269 | **-0.6401** | **0.0132 Deeper Drop** |
| **s_arc_eot at Step 100** | -0.6090 | **-0.6141** | **0.0051 Deeper Drop** |
| **s_arc_eot at Step 200 (Final)** | -0.6159 | **-0.6480** | Saturated Convergence |
