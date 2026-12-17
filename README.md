# watermark3 — PilotBind

**PilotBind**: *Pilot-Coupled Spectral Gaussian CDMA Forgery-Evident Watermarking for Diffusion Models*.

## Core Mechanism

PilotBind replaces discrete bit binarization + Polar ECC magnitude embedding (Tripwire-WM / DCT-128) with **zero-decode continuous spectral-waterfilling Gaussian CDMA** on top of an untouched blind GS++ sign layer:

1. **Exact $\mathcal{N}(0, I_d)$ Distribution Preservation (Zero Statistical Distance, Multi-Query IND\$-CPA)**:
   In the orthonormal 2D-DCT domain $w = \operatorname{DCT2}(z_T)$, each image derives an independent domain-separated Gaussian pilot $g^{(0)} \sim \mathcal{N}(0, I_d)$ and keyed Gaussian projection matrices $G_i^{(k)} \sim \mathcal{N}(0, 1)^{d \times m_k}$ for $K$ unit-norm visual descriptors $v^{(k)} \in \mathbb{S}^{m_k - 1}$:
   $$g^{\text{wm}}_j = \sqrt{1 - \gamma(r_j)^2}\, g^{(0)}_j + \gamma(r_j) \sum_{k=1}^{K} \sqrt{\alpha_k}\, \bigl(G_i^{(k)} v^{(k)}\bigr)_j, \qquad a^{\text{wm}}_j = F_{\text{HN}}^{-1}\!\bigl(\Phi(g^{\text{wm}}_j)\bigr).$$
   Because $\|v^{(k)}\|_2 \equiv 1$ and $G_i^{(k)}$ is independent of $(g^{(0)}, \sigma, y)$, the released latent $z_{\text{wm}} = \operatorname{IDCT2}(\sigma \odot a^{\text{wm}})$ is **exact $\mathcal{N}(0, I_d)$** with zero sampler modification and zero fallback branch.

2. **Spectral Waterfilling + Pilot-Calibrated Bussgang Wiener Readout**:
   Low frequencies ($r < 12$) stay frozen ($\gamma = 0$), mid-low ($12 \le r < 24$) use small coupling ($\gamma = 0.30$), and higher shells ramp smoothly ($\gamma = 0.45, 0.55$). The built-in pilot $g^{(0)}$ measures exact per-band channel gain $\hat{c}_b$ and residual variance $\hat{v}_b$, cancelling pilot interference and automatically shifting Wiener weights to intact low/mid bands under `JPEG25` and `Blur3`—eliminating Polar ECC cliffs while yielding analytical per-image confidence intervals for 4-state (`Watermarked / Forged / Unverified / Unwatermarked`) verdicts.

3. **Zero-Extra-Bit 4-Channel CDMA Superposition**:
   - **SSCD (512-d)**: instance-level forgery resistance (Same-Prompt Sibling Imprint).
   - **DINOv2 CLS (256-d reduced)**: semantic robustness under heavy distortions.
   - **$4 \times 4$ DINOv2 Local Patch Grid (16 × 128-d)**: blind database-free local tamper heatmap.
   - **$16 \times 16$ Physical Low-Frequency Luminance (256-d)**: closed-form Lipschitz geometric certificate against $\ell_\infty$-bounded white-box adaptive PGD/BPDA without Purification Consistency (PC).

## Structure

- `pilotbind/carrier.py`: Standalone Blind GS++ sign layer & orthonormal 2D-DCT utilities.
- `pilotbind/channel.py`: Spectral-waterfilling Gaussian CDMA encoder & Bussgang Wiener estimator.
- `pilotbind/descriptors.py`: Multi-granular descriptors & exact closed-form Lipschitz certificate.
- `pilotbind/verifier.py`: Unified 4-state blind verifier with CI-aware `Forged` vs `Unverified` separation.
- `pilotbind/baselines.py`: Head-to-head `Tripwire-WM Appendix D` and `DCT-128` comparators.
- `experiments/sim_verify.py`: Pure-CPU mathematical verification (Theorems 1–3).
- `experiments/run_sd21_pilot.py`: Real SD 2.1 (`512×512`) head-to-head verification on remote RTX 3090 GPUs.
- `pilotbind/v2_channel.py`: PilotBind v2 data-driven Eigen-Waterfilling ($O(4)$ cross-channel orthogonal rotations + convex Lagrangian waterfilling), 5G MIMO joint MMSE decorrelation, and FISTA 2D TV-LASSO sparse localization (`4×4` / `8×8`, SD 2.1 & SDXL).
- `pilotbind/v2_descriptors.py`: Linear Opponent-Color (`Y, O1, O2`) `16×16` Lipschitz physical core & automatic synthetic occlusion masking (`erasing25` fix).
- `pilotbind/v2_verifier.py`: Correlation-free E-Value multi-channel aggregator + Split-Conformal finite-sample 4-state Benign FFR guarantee + spectral-slope pilot tamper veto.
- `experiments/run_pilotbind_v2_benchmark.py`: Head-to-head real GPU benchmark (`PilotBind v1` vs `PilotBind v2` on SD 2.1 + zero-shot SDXL `1024×1024` scaling).
- `tests/test_pilotbind.py`, `tests/test_pilotbind_v2.py`: CPU unit tests (`10/10` passing).
- `docs/pilotbind_v2_cross_domain_roadmap.md`: Cross-domain breakthroughs and PilotBind v2 / ZK-PilotBind research roadmap.

## Quick Verification (CPU)

```bash
python -m unittest discover -s tests -v
python -m experiments.sim_verify
```

## Real SD 2.1 (`512×512`) Head-to-Head Verification Summary

See [reports/sd21_v1/sd21_pilot_report.md](reports/sd21_v1/sd21_pilot_report.md) and [pass1_vs_pass2_montage.jpg](reports/sd21_v1/pass1_vs_pass2_montage.jpg) (zero-overlap `cal20 → test20`, Live 150-step Imprint `N=10`, 40-step White-Box PGD without PC, Null-100 COCO photos):

| Arm | Energy $\|z'-z\|^2$ ↓ | Clean ↑ (FFR ↓) | Dist-9 ↑ (Benign FFR ↓) | `AUROC(Dist9 vs Sib)` ↑ | Live Sibling Imprint ↓ | Local 12.5% Heatmap AUROC ↑ | White-Box PGD (No PC, `4/8/12`) ↓ | Null-100 FP ↓ |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tripwire_appD` | `11,024` | `85.0%` (`15.0%`) | `81.7%` (`8.9%`) | `0.5528` | `8/10` (`80%`) | N/A | *(crop-mismatched)* | `0/100` |
| `dct_128` (`watermark2`) | `3,179` | `95.0%` (`5.0%`) | `83.9%` (`6.7%`) | `0.8817` | `1/10` (`10%`) | N/A | `80% / 40% / 30%` | `0/100` |
| **`pilotbind_k1_sscd`** | **`1,755`** | **`100.0%` (`0.0%`)** | **`87.2%` (`0.6%`)** | **`0.9333`** | **`0/10` (`0%`)** | N/A | `80% / 40% / 40%` | **`0/100`** |
| **`pilotbind_k4_full`** | **`1,746`** | **`95.0%` (`5.0%`)** | `80.6%` (`3.3%`) | **`0.9361`** | **`0/10` (`0%`)** | **`0.793` (Det `0.815`)** | **`0% / 0% / 0%` (0 Lip. viol.)** | **`0/100`** |

## PilotBind v2 vs v1 Head-to-Head + Zero-Shot SDXL (`1024×1024`) Scaling

See [reports/v2_benchmark/pilotbind_v2_report.md](reports/v2_benchmark/pilotbind_v2_report.md) (locked `cal24 → test32`, matched Pass-1→2 energy `1755 vs 1768`, `cos_z = 0.946`):

| Metric (SD 2.1 `test32`) | `PilotBind v1` | **`PilotBind v2`** | Delta |
| :--- | :---: | :---: | :---: |
| Clean (`WM` ↑ / Benign `FFR` ↓) | `93.8%` (`6.3%` FFR) | **`96.9%` (`0.0%` FFR)** | **+3.1 pp · 0% FFR** |
| Dist-9 Pooled (`WM` ↑ / Benign `FFR` ↓) | `74.7%` (`8.3%` FFR) | **`82.6%` (`0.0%` FFR)** | **+7.9 pp · 0% FFR** |
| JPEG25 | `81.2%` (`6.3%` FFR) | **`96.9%` (`0.0%` FFR)** | **+15.7 pp** |
| Blur3 / Noise005 | `90.6% / 84.4%` | **`93.8% / 93.8%` (`0%` FFR)** | **+3.2 / +9.4 pp** |
| Erasing25 (25% Cutout) | `43.8%` (`34.4%` FFR) | **`84.4%` (`0.0%` FFR)** | **+40.6 pp · 0% FFR** |
| Live Imprint / Reprompt / Scrub / Reflect | `0%` bypass | **`0%` bypass (`AUROC 1.000 / 0.999`)** | Preserved |
| Real COCO Null FPR | `0/64` | **`0/64`** (SDXL: **`0/16`**) | Zero FP |
| Zero-Shot SDXL `1024×1024` (`d=65,536`) | N/A | **Clean/JPEG25/Blur3 `10/10` · `6.25%` `8×8` TV-LASSO `AUROC = 0.8946`** | Cross-backbone proven |
