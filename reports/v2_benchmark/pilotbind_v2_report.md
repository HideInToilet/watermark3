# PilotBind v2 (`watermark3`) vs PilotBind v1 Head-to-Head Real GPU Benchmark

- **Elapsed**: `7278.2s` (+ `146.0s` real COCO Null supplement) · **SD 2.1**: `cal=24 -> test=32`, `Imprint=12`, `PGD=10`, `Null=64` · **SDXL `1024×1024`**: `N=10`, `Null=16`
- **Geometry**: `v1: cos_z=0.9465, energy=1754.6, LPIPS=0.2912` vs **`v2: cos_z=0.9462, energy=1768.1, LPIPS=0.3031`**
- **COCO Null FPR**: `v1 = 0/64`, **`v2 = 0/64`** (SDXL `1024×1024`: **`0/16`**)

## Part A: SD 2.1 (`512×512`) Head-to-Head (`PilotBind v1` vs `PilotBind v2`)

| Condition | `PilotBind v1` (WM / Forged) | **`PilotBind v2` (WM / Forged)** | `v1` mean SE | **`v2` mean SE** |
| :--- | :---: | :---: | :---: | :---: |
| Clean | 30/32 (93.8%) · fg `2/32` | **31/32 (96.9%)** · fg `0/32` | 0.0158 | **0.0155** |
| Dist9_Pooled | 215/288 (74.7%) · fg `24/288` | **238/288 (82.6%)** · fg `0/288` | — | **—** |
| JPEG25 | 26/32 (81.2%) · fg `2/32` | **31/32 (96.9%)** · fg `0/32` | 0.0345 | **0.0329** |
| Blur3 | 29/32 (90.6%) · fg `1/32` | **30/32 (93.8%)** · fg `0/32` | 0.0209 | **0.0203** |
| Noise005 | 27/32 (84.4%) · fg `2/32` | **30/32 (93.8%)** · fg `0/32` | 0.0299 | **0.0288** |
| Erasing25 | 14/32 (43.8%) · fg `11/32` | **27/32 (84.4%)** · fg `0/32` | 0.0250 | **0.0247** |
| Crop90 | 0/32 (0.0%) · fg `0/32` | **0/32 (0.0%)** · fg `0/32` | nan | **nan** |
| Regen06 | 29/32 (90.6%) · fg `2/32` | **29/32 (90.6%)** · fg `0/32` | 0.0319 | **0.0303** |
| Imprint | 0/12 (0.0%) · fg `12/12` | **0/12 (0.0%)** · fg `11/12` | 0.0163 | **0.0163** |
| Reprompt | 0/32 (0.0%) · fg `32/32` | **0/32 (0.0%)** · fg `32/32` | 0.0155 | **0.0158** |
| ScrubMag | 0/16 (0.0%) · fg `16/16` | **0/16 (0.0%)** · fg `16/16` | nan | **0.8592** |
| ScrubShell | 0/16 (0.0%) · fg `16/16` | **0/16 (0.0%)** · fg `16/16` | 0.0896 | **0.1142** |
| Reflect05 | 0/16 (0.0%) · fg `16/16` | **0/16 (0.0%)** · fg `16/16` | 0.9538 | **0.6959** |

- **Separation AUROC**: `Clean vs Imprint`: v1=`1.0` vs **v2=`1.0`** | `Dist9 vs Imprint`: v1=`0.9997` vs **v2=`0.999`**
- **Blind Local Tamper Localization AUROC**:
  - `12.5%` patch: v1 (`4×4` matched filter) = `0.8605` vs **v2 (`8×8` MIMO) = `0.7829`** / **v2 (`8×8` MIMO + 2D TV-LASSO) = `0.8262`**
  - `6.25%` patch: v1 (`4×4` matched filter) = `0.8917` vs **v2 (`8×8` MIMO) = `0.8234`** / **v2 (`8×8` MIMO + 2D TV-LASSO) = `0.8874`**

## White-Box 40-Step Joint 4-Channel PGD (NO PC!)

| Budget (`eps/255`) | SSCD-only Bypass | v1 Grayscale Phys (Real / CertUB / Viol) | **v2 Opponent-Color Phys (Real / CertUB / Viol / Bypass)** |
| :---: | :---: | :---: | :---: |
| `4/255` | 10/10 (cos=0.7098) | -0.0082 / 0.046 / `0` | **-0.0052 / 0.1128 / `0` / `1/10`** |
| `8/255` | 10/10 (cos=0.8379) | 0.0451 / 0.1385 / `0` | **0.0454 / 0.2671 / `0` / `2/10`** |
| `12/255` | 10/10 (cos=0.8797) | 0.1029 / 0.231 / `0` | **0.1007 / 0.4217 / `0` / `3/10`** |

## Part B: Zero-Shot SDXL 1.0 (`1024×1024`, `d=65,536`) Scaling

- **Geometry**: `cos_z = 0.9466`, `cos_low = 0.9815`, `COCO Null-16 FP = 0/16`
- **`6.25%` Blind `8×8` Localization on SDXL `1024×1024`**: MIMO = `0.8579`, **MIMO + 2D TV-LASSO = `0.8946`**

| SDXL Condition | Sign Detected | Mean `rho_pooled` | Mean Analytical SE |
| :--- | :---: | :---: | :---: |
| Clean | 10/10 | `0.8246` | `0.0122` |
| JPEG25 | 10/10 | `0.812` | `0.0318` |
| Blur3 | 10/10 | `0.8253` | `0.0147` |
| Erasing25 | 10/10 | `0.6809` | `0.0162` |
| Local6.25% | 10/10 | `0.7607` | `0.0139` |
