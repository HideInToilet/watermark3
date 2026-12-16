"""Render audited Markdown report from sd21_pilot_summary.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

DIST_9 = ["jpeg70", "jpeg25", "blur3", "noise001", "noise005", "median7", "resize05", "bright2", "erasing25"]
ARMS_ALL = ["tripwire_appD", "dct_128", "pilotbind_k1_sscd", "pilotbind_k4_full", "pilotbind_k4_fast15"]
IMPRINT_ARMS = ["tripwire_appD", "dct_128", "pilotbind_k1_sscd", "pilotbind_k4_full"]


def pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def render(summary_path: Path, out_md: Path) -> None:
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    lines = [
        "# PilotBind Real SD 2.1 (`512×512`) Head-to-Head Verification Report",
        "",
        f"- **Host / GPU**: `{d['host']}` — `{d['gpu']}`",
        f"- **Wall clock**: `{d['elapsed_sec']} s`",
        f"- **Cohorts (zero overlap)**: `cal{d['n_cal']}` (clean threshold calibration only) → disjoint `test{d['n_test']}` (`{d['n_test']//2}` COCO + `{d['n_test']//2}` SDP), Live Imprint `N = {d['n_imprint']}` (balanced COCO+SDP), Real COCO Null `N = {d['n_null']}`.",
        "- **Verifier**: 100% blind `BlindGSPP` + Plain 50-step DDIM inversion (no oracle index/signs, no 100-step VAE inversion, no PC in PGD stress test).",
        "",
        "## 1. Pass-1 → Pass-2 Geometry, Visual Drift & Generation Cost (`test20`)",
        "",
        "| Arm | `cos_z` ↑ | `cos_low (r<24)` ↑ | Energy $\\|z'-z\\|^2$ ↓ | Haar-LL Leak ↓ | P1→P2 LPIPS ↓ | P1→P2 SSCD ↑ | P1→P2 Phys-LF ↑ | Gen s/img ↓ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS_ALL:
        g = d["geometry"][arm]
        lines.append(
            f"| `{arm}` | `{g['cos_z_mean']:.4f}` | `{g['cos_low_r24_mean']:.4f}` | `{g['energy_l2_sq_mean']:.1f}` | "
            f"`{g['ll_leak_frac_mean']*100:.1f}%` | `{g['lpips_p12_mean']:.3f}` | `{g['sscd_p12_mean']:.3f}` | "
            f"`{g['phys_p12_mean']:.3f}` | `{g['gen_sec_per_img']:.2f}s` |"
        )

    lines += [
        "",
        "## 2. Benign Robustness, False Forgery Rate (FFR) & Non-Imprint Attacks (`test20`, Disjoint `cal20` 95% Thresholds)",
        "",
        "| Arm | Clean ↑ (FFR ↓) | TW-5 ↑ | **Dist-9 ↑ (Benign FFR ↓ / Unv)** | JPEG25 ↑ | Blur3 ↑ | Noise005 ↑ | Bright2 ↑ | Erasing25 ↑ | VAE-RT ↑ | Regen06 ↑ | Reprompt ↓ | ScrubFull ↓ | ScrubShell ↓ | Reflect05 ↓ | Null-100 FP ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ARMS_ALL:
        c = d["core"][arm]
        nfp = d["null"][arm]["accept_fp"]
        nn = d["null"][arm]["n"]
        lines.append(
            f"| `{arm}` | `{pct(c['clean']['accept_rate'])}` (`{pct(c['clean']['forged_rate'])}`) | "
            f"`{pct(c['TW5_POOLED']['accept_rate'])}` | "
            f"**`{pct(c['DIST9_POOLED']['accept_rate'])}`** (`{pct(c['DIST9_POOLED']['benign_ffr'])}` / `{pct(c['DIST9_POOLED']['unverified_rate'])}`) | "
            f"`{pct(c['jpeg25']['accept_rate'])}` | `{pct(c['blur3']['accept_rate'])}` | `{pct(c['noise005']['accept_rate'])}` | "
            f"`{pct(c['bright2']['accept_rate'])}` | `{pct(c['erasing25']['accept_rate'])}` | "
            f"`{pct(c['vae_rt']['accept_rate'])}` | `{pct(c['regen_s06']['accept_rate'])}` | "
            f"`{pct(c['reprompt_sd21']['accept_rate'])}` | `{pct(c['scrub_mag_full']['accept_rate'])}` | "
            f"`{pct(c['scrub_mag_shell_r24']['accept_rate'])}` | `{pct(c['reflect05']['accept_rate'])}` | "
            f"`{nfp}/{nn}` |"
        )

    lines += [
        "",
        f"## 3. Live 150-Step Adam Imprint Forgery (`N = {d['n_imprint']}`, Balanced COCO + SDP)",
        "",
        "| Arm | Same-Prompt Sibling Imprint Bypass ↓ (`W / F / U / N`) | Cross-COCO Imprint Bypass ↓ (`W / F / U / N`) | Mean Cover LPIPS (Sib / Cross) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for arm in IMPRINT_ARMS:
        s = d["imprint"][arm]["sibling_imprint_150"]
        x = d["imprint"][arm]["cross_imprint_150"]
        sv, xv = s["verdicts"], x["verdicts"]
        lines.append(
            f"| `{arm}` | **`{sv['Watermarked']}/{s['n']}` (`{pct(s['accept_rate'])}`)** (`{sv['Watermarked']}/{sv['Forged']}/{sv['Unverified']}/{sv['Unwatermarked']}`) | "
            f"`{xv['Watermarked']}/{x['n']}` (`{pct(x['accept_rate'])}`) (`{xv['Watermarked']}/{xv['Forged']}/{xv['Unverified']}/{xv['Unwatermarked']}`) | "
            f"`{s['mean_cover_lpips']:.3f}` / `{x['mean_cover_lpips']:.3f}` |"
        )

    lines += [
        "",
        "## 4. Local 12.5% Semantic Tampering (`2/16` Cells Swapped, `N = 20`) & Blind `4×4` Heatmap Localization",
        "",
    ]
    for arm, r in d["local_tamper"].items():
        if arm == "pilotbind_k4_full":
            lines.append(
                f"- **`{arm}`**: Global `Watermarked = {r['global_verdicts']['Watermarked']}/{r['n']}` | "
                f"**Blind `4×4` Cell Localization AUROC = `{r['cell_localization_auroc_mean']:.4f}`** | "
                f"**Top-2 Swapped-Cell Recall = `{pct(r['top2_cell_recall'])}`** | "
                f"**Tampered vs Clean Min-Cell Detection AUROC = `{r['tamper_vs_clean_min_cell_auroc']:.4f}`** "
                f"(mean min-cell `{r['mean_min_cell_tampered']:.3f}` tampered vs `{r['mean_min_cell_clean']:.3f}` clean)"
            )
        else:
            lines.append(
                f"- `{arm}`: Global `Watermarked = {r['global_verdicts']['Watermarked']}/{r['n']}` (cannot localize tampered regions)"
            )

    lines += [
        "",
        f"## 5. Adaptive White-Box 40-Step PGD **WITHOUT PC** (`N = {d['n_imprint']}`, Starting from Live Cross-Imprints)",
        "",
        "| Target Arm & White-Box Attack | `eps = 4/255` Bypass ↓ | `eps = 8/255` Bypass ↓ | `eps = 12/255` Bypass ↓ | Lipschitz Certificate Audit (`joint_k4`) |",
        "| :--- | :---: | :---: | :---: | :--- |",
    ]
    for tag, rows in d["pgd_no_pc"].items():
        e4, e8, e12 = rows["eps_4"], rows["eps_8"], rows["eps_12"]
        cert = "—"
        if "lipschitz_violations" in e8:
            cert = (
                f"0 violations: `4/255` `{e4['phys_cos_realized_mean']:.3f} ≤ {e4['phys_cos_certified_ub_mean']:.3f}`, "
                f"`8/255` `{e8['phys_cos_realized_mean']:.3f} ≤ {e8['phys_cos_certified_ub_mean']:.3f}`, "
                f"`12/255` `{e12['phys_cos_realized_mean']:.3f} ≤ {e12['phys_cos_certified_ub_mean']:.3f}`"
                if (e4["lipschitz_violations"] + e8["lipschitz_violations"] + e12["lipschitz_violations"]) == 0
                else "VIOLATION DETECTED!"
            )
        lines.append(
            f"| `{tag}` | `{e4['bypass_no_pc']}/{e4['n']}` (`{pct(e4['bypass_rate_no_pc'])}`) | "
            f"`{e8['bypass_no_pc']}/{e8['n']}` (`{pct(e8['bypass_rate_no_pc'])}`) | "
            f"`{e12['bypass_no_pc']}/{e12['n']}` (`{pct(e12['bypass_rate_no_pc'])}`) | {cert} |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]))
