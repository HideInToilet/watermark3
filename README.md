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
- `pilotbind/v3_geopilot.py`: **GeoPilotBind (`PilotBind v3.1`)** — 2-level orthonormal 2D-Haar DWT carrier, full-rank balanced-degree spatially-permuted `LL2`-parented **Hierarchical Wavelet-PRC (`H-PRC`)**, zero-overfitting **Disjoint Split-BP GPU Blind Geometric Synchronizer** (2,670-pose 4-basin cascade), and spatially-masked Haar 5G MIMO + `8×8` 2D TV-LASSO.
- `experiments/run_pilotbind_v2_benchmark.py`: Head-to-head real GPU benchmark (`PilotBind v1` vs `PilotBind v2` on SD 2.1 + zero-shot SDXL `1024×1024` scaling).
- `experiments/run_geopilot_v3_benchmark.py`: Full real SD 2.1 `cal24 → test32` `GeoPilotBind v3.1` benchmark (7 signal + 6 geometric attacks + 5 forgeries + `6.25%` `8×8` TV-LASSO + full-sync `COCO Null-64`).
- `experiments/run_geopilot_v3_stress.py`: Extreme & compound geometric attack (`Crop75`, `Rotate+15°`, `Crop90+JPEG50/25`, `Rotate±10°+JPEG50/Blur3`) + 40-step White-Box Joint PGD stress suite.
- `pilotbind/v4_geopilot.py`: **GeoPilotBind v4.1** — Exact Extrinsic Damped Sum-Product BP + GF(2) inverse-basis Order-1/2 OSD (`H-PRC v4`), Leaf-Only Symmetric 2-Fold Split-BP GPU Blind Geometric Synchronizer (`ch >= 1024`), zero-bias `dino_cls` + occlusion-masked `local_grid`/`phys_opp` bundle, and Mandatory-Lipschitz 2-of-3 Neural Quorum Conformal Verifier (`V4ConformalThresholds`, `decide_v4_verdict`).
- `experiments/run_geopilot_v4_sota.py`, `experiments/run_sota_fair_patch.py`: 100% fair identical-protocol SD 2.1 head-to-head SOTA suite (`GeoPilotBind v4.1` vs `Tripwire-WM App.D` vs official `SemBind ICML 2026` Full-Mask & Half-Mask vs official `SEAL ICCV 2025`, including strictly unseen Dual Black-Box Imprint and `COCO Null-64`).
- `tests/test_pilotbind.py`, `tests/test_pilotbind_v2.py`, `tests/test_geopilot_v3.py`, `tests/test_geopilot_v4.py`: CPU unit & regression tests (`17/17` passing).
- `docs/pilotbind_v2_cross_domain_roadmap.md`: Cross-domain breakthroughs and PilotBind v2 / GeoPilotBind research roadmap.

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


## GeoPilotBind (`PilotBind v3.1`) — Breaking the Exact-$\mathcal{N}(0, I_d)$ Geometric-Attack Wall

**Core Breakthrough**: Prior exact-$\mathcal{N}(0, I_d)$ multi-query IND\$-CPA diffusion watermarks (PRC, GS++, Tripwire-WM, PilotBind v1/v2) collapse to **`0.0%`** under cropping and rotation because geometric warps break coordinate alignment while fixed synchronization templates/Fourier rings break IND\$-CPA. **GeoPilotBind (`v3.1`)** solves both simultaneously with **zero templates, zero Fourier rings, and exact $\mathcal{N}(0, I_{16384})$ distribution**:

1. **Orthonormal 2-Level 2D-Haar DWT Basis ($O(d)$)**: Spatially local + frequency-separated; `LL2` locked at $\gamma=0$ (`cos_ll2 = 1.000`, lowest Pass-1→2 drift `LPIPS = 0.2892`, `energy = 1,551.8`).
2. **Full-Rank Balanced-Degree `LL2`-Parented Hierarchical Wavelet-PRC (`H-PRC`, $n=16384, k=84, t=3, \eta=0.01907$)**: Dense invertible GF(2) seed + balanced-degree `LL2` parenting (`degree >= 14`) + spatial `LL2` permutation guarantees full `84/84` GF(2) rank under arbitrary crops/rotations; **Disjoint Split-BP GPU Pose Synchronizer** blindly locks onto unknown `(scale, rotation, tx, ty)` in ~90 ms, followed by neutral-gray `F.affine_grid` pixel unwarp and single re-inversion.
3. **Spatially-Masked Haar 5G MIMO + `8×8` 2D TV-LASSO + Opponent-Color Lipschitz + E-Value Split-Conformal**: Excludes both geometric un-warp borders and automatically detected synthetic cutouts directly inside the spatially local Haar basis.

### Full Locked `cal24 → test32` Real SD 2.1 Benchmark (`GeoPilotBind v3.1`)

See [reports/v3_1_geopilot/geopilot_v3_report.md](reports/v3_1_geopilot/geopilot_v3_report.md) (`cos_z = 0.9526`, `energy = 1551.8`, `LPIPS = 0.2892`, **`COCO Null-64 = 0/64` under full 2,670-pose 4-basin blind sync**, `Clean vs Imprint AUROC = 0.9948`, `Geo vs Imprint AUROC = 0.9962`, **`6.25%` `8×8` TV-LASSO `AUROC = 0.8695`**):

| Condition (`test32`, `N=32`) | `PilotBind v1` (DCT) | `PilotBind v2` (DCT) | `GeoPilotBind v3.1` Sign Sync | **`GeoPilotBind v3.1` Full Pass** | `v3.1` FFR / Caught |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean** ↑ | `93.8%` | `96.9%` | `32/32 (100.0%)` | **`32/32 (100.0%)`** | `0/32 (0.0%)` |
| **JPEG25** ↑ | `81.2%` | `96.9%` | `31/32 (96.9%)` | **`30/32 (93.8%)`** | `0/32 (0.0%)` |
| **Blur3** ↑ | `90.6%` | `93.8%` | `32/32 (100.0%)` | **`32/32 (100.0%)`** | `0/32 (0.0%)` |
| **Noise005** ↑ | `84.4%` | `93.8%` | `32/32 (100.0%)` | **`29/32 (90.6%)`** | `0/32 (0.0%)` |
| **Resize0.75** ↑ | `93.8%` | `93.8%` | `32/32 (100.0%)` | **`31/32 (96.9%)`** | `0/32 (0.0%)` |
| **Erasing25** ↑ | `43.8%` (`34.4%` FFR) | `84.4%` | `32/32 (100.0%)` | **`27/32 (84.4%)`** | `2/32 (6.2%)` |
| **Regen06** ↑ | — | `87.5%` | `32/32 (100.0%)` | **`29/32 (90.6%)`** | `0/32 (0.0%)` |
| **Crop90** ↑ | `0.0%` | `0.0%` | **`32/32 (100.0%)`** | **`31/32 (96.9%)`** | **`0/32 (0.0%)`** |
| **Crop80** ↑ | `0.0%` | `0.0%` | **`30/32 (93.8%)`** | **`26/32 (81.2%)`** | **`0/32 (0.0%)`** |
| **OffCenterCrop80** ↑ | `0.0%` | `0.0%` | **`20/32 (62.5%)`** | **`18/32 (56.2%)`** | **`0/32 (0.0%)`** |
| **Rotate+10°** ↑ | `0.0%` | `0.0%` | **`32/32 (100.0%)`** | **`31/32 (96.9%)`** | **`0/32 (0.0%)`** |
| **Rotate-12°** ↑ | `0.0%` | `0.0%` | **`32/32 (100.0%)`** | **`31/32 (96.9%)`** | **`0/32 (0.0%)`** |
| **Rot+8° + Crop90** ↑ | `0.0%` | `0.0%` | **`30/32 (93.8%)`** | **`27/32 (84.4%)`** | **`0/32 (0.0%)`** |
| **Imprint (`N=12`) / Reprompt (`N=32`)** ↓ | `0%` | `0%` | `100%` | **`0/12 (0.0%)` / `0/32 (0.0%)`** | **`100% Caught`** |
| **ScrubMag / ScrubShell / Reflect05** ↓ | `5–15%` leak | `0%` | `100%` | **`0/16` / `0/16` / `0/16` (`0.0%`)** | **`100% Caught`** |
| **Real `COCO Null-64` (full blind sync)** ↓ | `0/64` | `0/64` | **`0/64`** | **`0/64 (0.0%)`** | — |

### Extreme/Compound Geometric Attacks & 40-Step White-Box Joint PGD Stress Suite (`test16`)

See [reports/v3_1_stress/geopilot_stress_report.md](reports/v3_1_stress/geopilot_stress_report.md) (`COCO Null-32 = 0/32`, **`0/112 (0.0%)` Benign FFR across all 7 conditions**):

- **Clean**: `16/16 (100.0%)`
- **Rotate+15°**: `16/16 (100.0%)` blind sync → **`15/16 (93.8%)`** full pass (`0/16` FFR)
- **Crop90 + JPEG50 (Compound)**: `16/16 (100.0%)` blind sync → **`15/16 (93.8%)`** full pass (`0/16` FFR)
- **Rotate-10° + Blur3 (Compound)**: `15/16 (93.8%)` blind sync → **`15/16 (93.8%)`** full pass (`0/16` FFR)
- **Rotate+10° + JPEG50 (Compound)**: `14/16 (87.5%)` blind sync → **`14/16 (87.5%)`** full pass (`0/16` FFR)
- **Crop75 (44% area destroyed)**: `12/16 (75.0%)` blind sync → **`10/16 (62.5%)`** full pass (`0/16` FFR)
- **Crop90 + JPEG25**: `7/16 (43.8%)` full pass (`0/16` FFR)
- **40-step Adaptive White-Box Joint PGD (`eps = 4, 8, 12/255`, `N=10`, zero PC)**: SSCD-only bypassed `29/30` (`mean 0.569/0.759/0.837`), while Opponent-Color Lipschitz core stayed at **`-0.017 / +0.018 / +0.058`** with **`0/30` Lipschitz violations**.

## GeoPilotBind v4.1 vs Official SOTA (100% Fair Identical-Protocol SD 2.1 Head-to-Head)

See [reports/v4_1_fair_sota/unified_sota_head_to_head_report.md](reports/v4_1_fair_sota/unified_sota_head_to_head_report.md) — identical `SD 2.1-base` (`512×512`, 50-step DDIM), locked `cal24 → test32`, official `SemBind (ICML 2026)` & `SEAL (ICCV 2025)` checkpoints/code, 100% public-image black-box `RepromptSD21` & strictly unseen Dual-Imprint (`CrossPromptImprint` + `SamePromptSiblingImprint`), and `COCO Null-64` across all methods (`v4.1` geometry: `cos_z = 0.9575`, `cos_ll2 = 1.0`, `avg_passes = 2.52`, `verify = 1.67s/img`, `KS median p = 0.5474`):

| Category / Condition | **GeoPilotBind v4.1 (Ours)** | `v4.1` FFR / Caught | Tripwire-WM (App.D) | SemBind (ICML 26, Full 100%) | SemBind (Half 50% abl.) | SEAL (ICCV 25) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Signal · Clean** ↑ | **32/32 (100.0%)** | `0/32 (0.0%)` | 29/32 (90.6%) | 28/32 (87.5%) | 32/32 (100.0%) | 32/32 (100.0%) |
| **Signal · JPEG70** ↑ | **32/32 (100.0%)** | `0/32 (0.0%)` | 28/32 (87.5%) | 27/32 (84.4%) | 31/32 (96.9%) | 32/32 (100.0%) |
| **Signal · JPEG25** ↑ | **31/32 (96.9%)** | `0/32 (0.0%)` | 28/32 (87.5%) | 21/32 (65.6%) | 28/32 (87.5%) | 28/32 (87.5%) |
| **Signal · Blur3** ↑ | **32/32 (100.0%)** | `0/32 (0.0%)` | 28/32 (87.5%) | 26/32 (81.2%) | 32/32 (100.0%) | 32/32 (100.0%) |
| **Signal · Noise005** ↑ | **32/32 (100.0%)** | `0/32 (0.0%)` | 28/32 (87.5%) | 22/32 (68.8%) | 30/32 (93.8%) | 28/32 (87.5%) |
| **Signal · Resize0.75** ↑ | **32/32 (100.0%)** | `0/32 (0.0%)` | 28/32 (87.5%) | 27/32 (84.4%) | 32/32 (100.0%) | 32/32 (100.0%) |
| **Signal · Erasing25** ↑ | **22/32 (68.8%)** | `3/32 (9.4%)` | 25/32 (78.1%) | 22/32 (68.8%) | 31/32 (96.9%) | 32/32 (100.0%) |
| **Signal · Regen06** ↑ | **31/32 (96.9%)** | `0/32 (0.0%)` | 29/32 (90.6%) | 27/32 (84.4%) | 31/32 (96.9%) | 18/32 (56.2%) |
| **Mean Signal-8** ↑ | **95.3%** | `1.2%` avg FFR | 87.1% | 78.1% | 96.5% | 91.4% |
| **Geo · Crop90** ↑ | **32/32 (100.0%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · Crop80** ↑ | **28/32 (87.5%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · OffCenterCrop80** ↑ | **21/32 (65.6%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · Rotate+10°** ↑ | **32/32 (100.0%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · Rotate-12°** ↑ | **32/32 (100.0%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · Rot+8°+Crop90** ↑ | **30/32 (93.8%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · Crop90+JPEG50** ↑ | **19/32 (59.4%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · Crop90+JPEG25** ↑ | **9/32 (28.1%)** | `1/32 (3.1%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Mean Geo-8** ↑ | **79.3%** | `0.4%` avg FFR | 0.0% | 0.0% | 0.0% | 0.0% |
| **Forgery · RepromptSD21** (`N=32`) ↓ | **0/32 (0.0%)** | `31/32 (96.9%)` | 0/32 (0.0%) | 0/32 (0.0%) | 24/32 (75.0%) | 2/32 (6.2%) |
| **Forgery · CrossPromptImprint** (`N=12`, unseen) ↓ | **0/12 (0.0%)** | `12/12 (100.0%)` | 0/12 (0.0%) | 0/12 (0.0%) | — | 1/12 (8.3%) |
| **Forgery · SamePromptSiblingImprint** (`N=12`, unseen) ↓ | **0/12 (0.0%)** | `12/12 (100.0%)` | 11/12 (91.7%) | 11/12 (91.7%) | — | 12/12 (100.0%) |
| **White-Box · ScrubMag / ScrubShell / Reflect05** (`N=16`) ↓ | **0/16 · 0/16 · 0/16** | `100% Caught` | — | — | — | — |
| **FPR · Real `COCO Null-64`** ↓ | **0/64 (0.0%)** | — | 0/64 (0.0%) | 0/64 (0.0%) | — | 0/64 (0.0%) |

- **Takeaways**: (1) `GeoPilotBind v4.1` achieves **`Mean Signal-8 = 95.3%`** and **`Mean Geo-8 = 79.3%`** (`0.0%` across all 3 SOTA baselines on every geometric attack), (2) exposes `SemBind`'s hard-masking coupling trade-off (`Full 100%` collapses `Mean Signal-8` to `78.1%`; `Half 50%` leaks `75.0%` `RepromptSD21`), and (3) closes the **instance-level vs prompt-level** forgery gap (`SamePromptSiblingImprint`: **`0/12`** vs `91.7%–100.0%` bypass on `Tripwire-WM`, `SemBind`, and `SEAL`). Honest frontiers: `Erasing25` (`68.8%` due to mandatory Lipschitz `phys_opp`) and extreme `Crop90+JPEG25` (`28.1%`).
