# GeoPilotBind v4.1 (`watermark3`) vs Official SOTA — 100% Fair Identical-Protocol Head-to-Head Report

## Experimental Protocol (Zero-Leakage, Identical Backend & Cohort)

- **Backbone & Inverter**: Identical `Stable Diffusion 2.1-base` (`512×512`, 50-step DDIM, CFG `7.5`) and 50-step empty-prompt DDIM inversion across all 4 methods.
- **Disjoint Split**: `cal24 -> test32` from `prompts_96.json` (`COCO Null-64` real photos for FPR control).
- **100% Public-Image Black-Box Forgeries (`zero access to z_wm`)**:
  - `RepromptSD21` (`N=32`): invert public release image `I_release` -> regenerate with unrelated target prompt.
  - `CrossPromptImprint` (`N=12`): 120-step LPIPS-constrained Imprint targeting `DDIM_inv(I_release)` on a **strictly unseen unrelated-prompt cover** (`seed+77777`).
  - `SamePromptSiblingImprint` (`N=12`): 120-step Imprint targeting `DDIM_inv(I_release)` on a **strictly unseen independent same-prompt sibling cover** (`seed+99999`, never seen by any method during embedding) — tests **instance-level** vs **topic/prompt-level** binding.
- **Official Checkpoints & Code**:
  - **Tripwire-WM (Appendix D)**: Polar magnitude baseline with official `SemBind-128` hash (`cal24`-fitted bit stability `p_j` and threshold `-24.841`).
  - **Official SemBind (ICML 2026)**: Official `AttnSupConHashingModel(1536, 8192, 1024)` + `sembind_masker.pth` (`strict=True`) on `DINOv2-giant`, evaluated in BOTH **Full-Mask (100% coordinates)** (strongest forgery defense) and **Half-Mask (50% coordinates)** (ablation exposing the carrier-masking coupling dilemma).
  - **Official SEAL (ICCV 2025)**: Official `BLIP-2 flan-t5-xl` + `caption-embedding-pinned` MPNet + official `SEAL/utils.py` (`generate_initial_noise`, `calculate_patch_l2`, `tau=2.3, min_matches=12`).
- **GeoPilotBind v4.1 Geometry & Security**: `cos_z = 0.9575`, `cos_ll2 = 1.0`, `energy = 1394.1`, `avg_passes = 2.52`, `verify = 1.672 s/img`, `KS median p = 0.5474` (exact $\mathcal{N}(0, I_d)$), `6.25% 8×8 TV-LASSO AUROC = 0.7857`.

## Unified Head-to-Head Results (Identical `test32` / `N=12` / `Null-64`)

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
| **Geo · Rotate+10** ↑ | **32/32 (100.0%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · Rotate-12** ↑ | **32/32 (100.0%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · Rot+8+Crop90** ↑ | **30/32 (93.8%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · Crop90+JPEG50** ↑ | **19/32 (59.4%)** | `0/32 (0.0%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Geo · Crop90+JPEG25** ↑ | **9/32 (28.1%)** | `1/32 (3.1%)` | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) | 0/32 (0.0%) |
| **Mean Geo-8** ↑ | **79.3%** | `0.4%` avg FFR | 0.0% | 0.0% | 0.0% | 0.0% |
| **Forgery · RepromptSD21** (`N=32`) ↓ | **0/32 (0.0%)** | `31/32 (96.9%)` | 0/32 (0.0%) | 0/32 (0.0%) | 24/32 (75.0%) | 2/32 (6.2%) |
| **Forgery · CrossPromptImprint** (`N=12`, unseen) ↓ | **0/12 (0.0%)** | `12/12 (100.0%)` | 0/12 (0.0%) | 0/12 (0.0%) | — | 1/12 (8.3%) |
| **Forgery · SamePromptSiblingImprint** (`N=12`, unseen) ↓ | **0/12 (0.0%)** | `12/12 (100.0%)` | 11/12 (91.7%) | 11/12 (91.7%) | — | 12/12 (100.0%) |
| **White-Box · ScrubMag** (`N=16`) ↓ | **0/16 (0.0%)** | `16/16 (100.0%)` | — | — | — | — |
| **White-Box · ScrubShell** (`N=16`) ↓ | **0/16 (0.0%)** | `16/16 (100.0%)` | — | — | — | — |
| **White-Box · Reflect05** (`N=16`) ↓ | **0/16 (0.0%)** | `16/16 (100.0%)` | — | — | — | — |
| **FPR · Real COCO Null-64** ↓ | **0/64 (0.0%)** | — | 0/64 (0.0%) | 0/64 (0.0%) | — | 0/64 (0.0%) |

## Key Empirical Findings & Honest Limitations

1. **Total Geometric Dominance (`Mean Geo-8 = 79.3%` vs `0.0%` across all 3 SOTA baselines)**: `Tripwire-WM`, `SemBind`, and `SEAL` all score `0/32 (0.0%)` on every single cropping, rotation, and compound geometric distortion, whereas `GeoPilotBind v4.1` achieves `100.0%` on `Crop90`, `Rotate+10`, `Rotate-12`, `93.8%` on `Rot+8+Crop90`, and `87.5%` on `Crop80`—all with `0/32 (0.0%)` false forgery rate and exact $\mathcal{N}(0, I_d)$ distribution (`KS median p = 0.5474`, `COCO Null-64 = 0/64`).
2. **Instance-Level vs Topic-Level Forgery Barrier (`SamePromptSiblingImprint = 0.0%` vs `91.7%–100.0%` bypass)**: While `Tripwire-WM`, `SemBind (Full-Mask)`, and `SEAL` block cross-scene `CrossPromptImprint` (`0/12`, `0/12`, `1/12`), all three are **structurally bypassed on unseen same-prompt sibling images** (`11/12 = 91.7%`, `11/12 = 91.7%`, `12/12 = 100.0%`) because their semantic hashes/captions are prompt-invariant by design. `GeoPilotBind v4.1` binds instance-level SSCD + DINOv2 + `8×8` spatial grid + certified Lipschitz physical opponent-color descriptors (`mean_phys_opp = -0.0033` on `SamePromptSiblingImprint`, `0.0490` on `CrossPromptImprint`), blocking **100% (`0/12` bypass, `12/12` explicit `Forged`)** of both cross-prompt and same-prompt black-box Imprints.
3. **Exposing SemBind's Carrier-Coupling Dilemma**: Masking 100% of GS++ coordinates allows `SemBind` to block `RepromptSD21` (`0/32`), but collapses its `Mean Signal-8` TPR to **`78.1%`** (`JPEG25 = 65.6%`, `Noise005 = 68.8%`) because every semantic hash bit flip corrupts carrier signs. Conversely, masking only 50% restores Signal TPR (`96.5%`) at the cost of **`75.0%` (`24/32`) `RepromptSD21` bypass**. `GeoPilotBind v4.1` decouples the cryptographic sign carrier (`H-PRC`) from continuous orthogonal pilot-superposition binding, achieving **`95.3%` `Mean Signal-8`** (`Clean/JPEG70/Blur3/Noise005/Resize0.75 = 100.0%`, `JPEG25 = 96.9%`, `Regen06 = 96.9%`, beating every baseline on `JPEG25` and `Noise005`) alongside **`0/32` `RepromptSD21`**.
4. **Honest Limitations**:
   - Under `Erasing25` (25% random cutout), `GeoPilotBind v4.1` achieves `22/32 (68.8%)` (`3/32` FFR, `sign_sync = 32/32`)—tied with `SemBind (Full-Mask)` (`68.8%`), lower than `SEAL` (`100.0%`)—due to our mandatory Lipschitz physical opponent-color barrier (`phys_opp`) required for zero-escape white-box PGD defense.
   - Under the extreme compound attack `Crop90+JPEG25` (simultaneous cropping + heavy `Q=25` JPEG), `v4.1` drops to `9/32 (28.1%)` (`11/32` sync, `1/32` FFR) vs `Crop90+JPEG50` at `19/32 (59.4%)`, marking the remaining compound frontier for future multi-scale wavelet carriers.

## Source Artifacts

- `geopilot_v4_1_summary.json` (GPU 1, `GeoPilotBind v4.1` full `cal24 -> test32`)
- `geopilot_v4_baselines_summary.json` (GPU 0, `GeoPilotBind v4`, `Tripwire-WM`, `SemBind Half-Mask`, `Official SEAL`)
- `sota_fair_patch_summary.json` (GPU 0, `Official SemBind Full-Mask 100%`, strictly unseen Dual-Imprint across all 4 methods, and `COCO Null-64` across all baselines)
