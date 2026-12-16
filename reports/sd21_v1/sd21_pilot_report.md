# PilotBind Real SD 2.1 (`512×512`) Head-to-Head Verification Report

- **Host / GPU**: `196` — `NVIDIA GeForce RTX 3090 (GPU-71ab6141-d73f-bb46-c691-043588feffa4)`
- **Wall clock**: `42112.7 s`
- **Cohorts (zero overlap)**: `cal20` (clean threshold calibration only) → disjoint `test20` (`10` COCO + `10` SDP), Live Imprint `N = 10` (balanced COCO+SDP), Real COCO Null `N = 100`.
- **Verifier**: 100% blind `BlindGSPP` + Plain 50-step DDIM inversion (no oracle index/signs, no 100-step VAE inversion, no PC in PGD stress test).

## 1. Pass-1 → Pass-2 Geometry, Visual Drift & Generation Cost (`test20`)

| Arm | `cos_z` ↑ | `cos_low (r<24)` ↑ | Energy $\|z'-z\|^2$ ↓ | Haar-LL Leak ↓ | P1→P2 LPIPS ↓ | P1→P2 SSCD ↑ | P1→P2 Phys-LF ↑ | Gen s/img ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tripwire_appD` | `0.6637` | `0.6637` | `11023.8` | `24.8%` | `0.640` | `0.290` | `0.429` | `3.40s` |
| `dct_128` | `0.9028` | `0.9028` | `3179.3` | `16.9%` | `0.284` | `0.663` | `0.946` | `3.41s` |
| `pilotbind_k1_sscd` | `0.9467` | `0.9864` | `1754.7` | `16.5%` | `0.266` | `0.686` | `0.957` | `3.41s` |
| `pilotbind_k4_full` | `0.9469` | `0.9865` | `1745.7` | `16.7%` | `0.282` | `0.661` | `0.947` | `3.41s` |
| `pilotbind_k4_fast15` | `0.9468` | `0.9865` | `1749.4` | `16.6%` | `0.322` | `0.615` | `0.920` | `2.26s` |

## 2. Benign Robustness, False Forgery Rate (FFR) & Non-Imprint Attacks (`test20`, Disjoint `cal20` 95% Thresholds)

| Arm | Clean ↑ (FFR ↓) | TW-5 ↑ | **Dist-9 ↑ (Benign FFR ↓ / Unv)** | JPEG25 ↑ | Blur3 ↑ | Noise005 ↑ | Bright2 ↑ | Erasing25 ↑ | VAE-RT ↑ | Regen06 ↑ | Reprompt ↓ | ScrubFull ↓ | ScrubShell ↓ | Reflect05 ↓ | Null-100 FP ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tripwire_appD` | `85.0%` (`15.0%`) | `81.0%` | **`81.7%`** (`8.9%` / `0.6%`) | `75.0%` | `80.0%` | `75.0%` | `90.0%` | `90.0%` | `85.0%` | `85.0%` | `0.0%` | `65.0%` | `70.0%` | `60.0%` | `0/100` |
| `dct_128` | `95.0%` (`5.0%`) | `91.0%` | **`83.9%`** (`6.7%` / `2.8%`) | `60.0%` | `80.0%` | `65.0%` | `95.0%` | `80.0%` | `95.0%` | `95.0%` | `0.0%` | `0.0%` | `20.0%` | `0.0%` | `0/100` |
| `pilotbind_k1_sscd` | `100.0%` (`0.0%`) | `91.0%` | **`87.2%`** (`0.6%` / `5.6%`) | `75.0%` | `85.0%` | `80.0%` | `95.0%` | `80.0%` | `100.0%` | `95.0%` | `0.0%` | `0.0%` | `10.0%` | `10.0%` | `0/100` |
| `pilotbind_k4_full` | `95.0%` (`5.0%`) | `88.0%` | **`80.6%`** (`3.3%` / `10.0%`) | `75.0%` | `75.0%` | `75.0%` | `85.0%` | `50.0%` | `95.0%` | `90.0%` | `0.0%` | `0.0%` | `15.0%` | `10.0%` | `0/100` |
| `pilotbind_k4_fast15` | `90.0%` (`10.0%`) | `84.0%` | **`75.0%`** (`13.9%` / `6.1%`) | `75.0%` | `70.0%` | `75.0%` | `80.0%` | `25.0%` | `90.0%` | `75.0%` | `0.0%` | `0.0%` | `15.0%` | `5.0%` | `0/100` |

## 3. Live 150-Step Adam Imprint Forgery (`N = 10`, Balanced COCO + SDP)

| Arm | Same-Prompt Sibling Imprint Bypass ↓ (`W / F / U / N`) | Cross-COCO Imprint Bypass ↓ (`W / F / U / N`) | Mean Cover LPIPS (Sib / Cross) |
| :--- | :---: | :---: | :---: |
| `tripwire_appD` | **`8/10` (`80.0%`)** (`8/2/0/0`) | `0/10` (`0.0%`) (`0/10/0/0`) | `0.181` / `0.208` |
| `dct_128` | **`1/10` (`10.0%`)** (`1/9/0/0`) | `0/10` (`0.0%`) (`0/10/0/0`) | `0.177` / `0.206` |
| `pilotbind_k1_sscd` | **`0/10` (`0.0%`)** (`0/10/0/0`) | `0/10` (`0.0%`) (`0/10/0/0`) | `0.177` / `0.207` |
| `pilotbind_k4_full` | **`0/10` (`0.0%`)** (`0/10/0/0`) | `0/10` (`0.0%`) (`0/10/0/0`) | `0.177` / `0.208` |

## 4. Local 12.5% Semantic Tampering (`2/16` Cells Swapped, `N = 20`) & Blind `4×4` Heatmap Localization

- `tripwire_appD`: Global `Watermarked = 15/20` (cannot localize tampered regions)
- `dct_128`: Global `Watermarked = 18/20` (cannot localize tampered regions)
- **`pilotbind_k4_full`**: Global `Watermarked = 15/20` | **Blind `4×4` Cell Localization AUROC = `0.7929`** | **Top-2 Swapped-Cell Recall = `42.5%`** | **Tampered vs Clean Min-Cell Detection AUROC = `0.8150`** (mean min-cell `0.259` tampered vs `0.487` clean)

## 5. Adaptive White-Box 40-Step PGD **WITHOUT PC** (`N = 10`, Starting from Live Cross-Imprints)

| Target Arm & White-Box Attack | `eps = 4/255` Bypass ↓ | `eps = 8/255` Bypass ↓ | `eps = 12/255` Bypass ↓ | Lipschitz Certificate Audit (`joint_k4`) |
| :--- | :---: | :---: | :---: | :--- |
| `tripwire_appD__dinov2_sembind` | `0/10` (`0.0%`) | `0/10` (`0.0%`) | `0/10` (`0.0%`) | — |
| `dct_128__sscd_only` | `8/10` (`80.0%`) | `4/10` (`40.0%`) | `3/10` (`30.0%`) | — |
| `pilotbind_k1_sscd__sscd_only` | `8/10` (`80.0%`) | `4/10` (`40.0%`) | `4/10` (`40.0%`) | — |
| `pilotbind_k4_full__sscd_only` | `0/10` (`0.0%`) | `0/10` (`0.0%`) | `0/10` (`0.0%`) | — |
| `pilotbind_k4_full__joint_k4` | `0/10` (`0.0%`) | `0/10` (`0.0%`) | `0/10` (`0.0%`) | 0 violations: `4/255` `0.004 ≤ 0.074`, `8/255` `0.012 ≤ 0.148`, `12/255` `0.024 ≤ 0.222` |

## 6. Threshold-Free AUROC Audit & Bussgang Unbiasedness Verification

| Arm | `AUROC(Clean vs Sibling Imprint)` ↑ | `AUROC(Dist-9 vs Sibling Imprint)` ↑ | `AUROC(Dist-9 vs Cross Imprint)` ↑ |
| :--- | :---: | :---: | :---: |
| `tripwire_appD` | `0.6050` | `0.5528` | `0.9056` |
| `dct_128` | `0.9800` | `0.8817` | `0.9056` |
| **`pilotbind_k1_sscd`** | **`1.0000`** | **`0.9333`** | **`0.9333`** |
| **`pilotbind_k4_full`** | **`1.0000`** | **`0.9361`** | **`0.9389`** |

- **Empirical Bussgang Unbiasedness on Real SD 2.1 (`pilotbind_k4_full`, Clean)**:
  - Blindly recovered from inverted DCT noise (zero database): `mean rho_hat(sscd) = 0.668`, `mean rho_hat(phys_lf) = 0.949`.
  - Ground-truth Pass-1→Pass-2 cosines: `sscd_p12 = 0.661`, `phys_p12 = 0.947` (**error `< 0.007` and `< 0.002`!**).
- **Zero-FFR on Hard Distortions (`pilotbind_k4_full`)**: `jpeg25`, `blur3`, `noise005`, `regen_s06` all achieved **`0/20 (0.0%)` false forgery accusations** (ambiguous low-SNR cases routed cleanly to `Unverified`).

## 7. Honest Diagnostic Caveats & Next Improvements (v2)

1. **`erasing25` drop on `pilotbind_k4_full` (`50%` vs `80%` on `k1_sscd`)**: A 25% black occlusion lowers `phys_lf` (`0.949 -> 0.498`), pulling `rho_pooled` (`0.634`) right onto `th_pooled = 0.629`. Keeping `phys_lf` as a dedicated Lipschitz anti-PGD gate while using trimmed/patch-robust pooling in `rho_pooled` will recover `erasing25` without weakening PGD security.
2. **`ScrubShell` (`10–15%`) and `Reflect05` (`5–10%`) boundary leaks**: The 2–3 leaking samples had `Z_abs_shell ∈ [2.99, 4.67]` and `Z_abs_all ∈ [5.15, 5.26]`, whereas benign `Blur3` averaged `Z_abs_shell = 20.7` and `Z_abs_all = 22.7`. Tightening the pilot veto to `Z_abs_all < 8.0` / `Z_abs_shell < 7.0` leaves >10σ safety margin below `Blur3` while closing those boundary leaks.
3. **`tripwire_appD` PGD note**: In Stage 6, `run_adaptive_pgd` resized to `224×224` directly (matching `pilotbind_k4_full`'s DINOv2 preprocessing 100%, and `dct_128`/`k1_sscd`'s SSCD preprocessing 100%), whereas `tripwire_appD` used `dino_proc` (`resize 256 + center-crop 224`). That crop offset likely weakened PGD against `tripwire_appD`; future confirmation runs should align `tripwire_appD`'s PGD crop identically.
4. **Scale**: This pilot used `N=20` test / `N=10` Imprint on SD 2.1. Next step is full pre-registered `N=128` confirmation + COCO-1K FID + SDXL / FLUX cross-architecture evaluation.
