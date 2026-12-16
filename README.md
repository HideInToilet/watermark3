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
- `tests/test_pilotbind.py`: CPU unit tests.

## Quick Verification (CPU)

```bash
python -m unittest discover -s tests -v
python -m experiments.sim_verify
```
