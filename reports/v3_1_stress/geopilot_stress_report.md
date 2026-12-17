# GeoPilotBind v3.1 Extreme/Compound Geometric & 40-Step White-Box PGD Stress Report

- **Real COCO Null-32 FPR (with 4-basin blind sync)**: **`0/32`**

## Compound Geometric + Signal Attacks (`test16`)

| Condition | Sign Sync & Decoded | **Watermarked (Full Content Pass)** | Benign FFR | Mean `rho_pooled` | Mean `Z_BP` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Clean | 16/16 (100.0%) | **16/16 (100.0%)** | `0/16` | `0.7586` | `+67.5` |
| Crop75 | 12/16 (75.0%) | **10/16 (62.5%)** | `0/16` | `0.7098` | `+5.0` |
| Rotate+15 | 16/16 (100.0%) | **15/16 (93.8%)** | `0/16` | `0.7303` | `+10.0` |
| Crop90+JPEG50 | 16/16 (100.0%) | **15/16 (93.8%)** | `0/16` | `0.7061` | `+6.7` |
| Crop90+JPEG25 | 7/16 (43.8%) | **7/16 (43.8%)** | `0/16` | `0.6833` | `+5.1` |
| Rotate+10+JPEG50 | 14/16 (87.5%) | **14/16 (87.5%)** | `0/16` | `0.7207` | `+7.5` |
| Rotate-10+Blur3 | 15/16 (93.8%) | **15/16 (93.8%)** | `0/16` | `0.7173` | `+8.8` |

## 40-Step Adaptive White-Box Joint PGD (`N=10`, zero PC)

| Budget | Mean SSCD cos | Mean DINOv2 cos | Mean Opponent-Color cos | Lipschitz Violations | SSCD-only Bypass |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `eps_4` | `0.5687` | `0.6704` | `-0.0165` (cert UB `0.0942`) | **`0/10`** | `9/10` |
| `eps_8` | `0.7586` | `0.8193` | `0.0179` (cert UB `0.2286`) | **`0/10`** | `10/10` |
| `eps_12` | `0.8373` | `0.8365` | `0.0584` (cert UB `0.3641`) | **`0/10`** | `10/10` |
