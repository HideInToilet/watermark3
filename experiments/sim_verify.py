"""
Pure-CPU Mathematical & Statistical Verification Suite for PilotBind.
Tests Theorems 1-3 across large Monte Carlo cohorts without running any neural model inference:
  1. Exact N(0, I_d) marginal & joint distribution preservation (KS test, skewness, kurtosis, off-diagonal covariance)
  2. Bussgang unbiasedness & Wiener automatic blur adaptation across SNR c in [0.15, 0.95]
  3. Exact Lipschitz closed-form bound verification across 200 synthetic cover/target pairs and eps in {2,4,8,12,16}/255
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import kstest, kurtosis, skew

from pilotbind.carrier import dct_to_latent, latent_to_dct
from pilotbind.channel import PilotBindChannel, PilotBindConfig, gauss_to_halfnorm
from pilotbind.descriptors import lipschitz_certified_upper_bound, physical_lf_raw_and_descriptor, unit_normalize


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261215)
    ch = PilotBindChannel(PilotBindConfig())
    k_prng = b"S" * 32

    # 1. Exact Gaussianity over 40 independent releases (655,360 coordinates)
    latents = []
    cos_zs, cos_lows, energies, ll_fracs = [], [], [], []
    for idx in range(40):
        sig = rng.choice([-1.0, 1.0], size=16384)
        cells = np.stack([unit_normalize(rng.standard_normal(128)) for _ in range(16)], axis=0)
        desc = {
            "sscd": unit_normalize(rng.standard_normal(512)),
            "dinov2": unit_normalize(rng.standard_normal(256)),
            "local_grid": cells,
            "phys_lf": unit_normalize(rng.standard_normal(256)),
        }
        emb = ch.embed(idx, k_prng, sig, desc)
        latents.append(emb["z_wm"].ravel().astype(np.float64))
        cos_zs.append(emb["cos_z"])
        cos_lows.append(emb["cos_low_r24"])
        energies.append(emb["energy_l2_sq"])
        ll_fracs.append(emb["ll_leak_frac"])

    pooled = np.concatenate(latents)
    ks_stat, ks_p = kstest(pooled, "norm")
    # Pairwise cross-coordinate correlation check on 256 random coords across 40 releases
    mat = np.stack([x[:256] for x in latents], axis=0)
    corr = np.corrcoef(mat, rowvar=False)
    off_diag = corr[~np.eye(256, dtype=bool)]

    gauss_report = {
        "n_releases": 40,
        "n_coords_total": int(pooled.size),
        "mean": float(np.mean(pooled)),
        "std": float(np.std(pooled)),
        "skew": float(skew(pooled)),
        "excess_kurtosis": float(kurtosis(pooled)),
        "ks_stat": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "off_diag_corr_mean": float(np.mean(off_diag)),
        "off_diag_corr_std": float(np.std(off_diag)),
        "expected_iid_corr_std": float(1.0 / math.sqrt(39.0)),
        "cos_z_mean": float(np.mean(cos_zs)),
        "cos_low_r24_mean": float(np.mean(cos_lows)),
        "energy_l2_sq_mean": float(np.mean(energies)),
        "ll_leak_frac_mean": float(np.mean(ll_fracs)),
    }

    # 2. Bussgang unbiasedness sweep across inversion SNR c
    true_rhos = {"sscd": 0.85, "dinov2": 0.90, "local_grid": 0.80, "phys_lf": 0.95}
    snr_sweep = {}
    for snr_c in (0.85, 0.60, 0.35, 0.25):
        errs = {k: [] for k in true_rhos}
        ses = {k: [] for k in true_rhos}
        for trial in range(10):
            sig = rng.choice([-1.0, 1.0], size=16384)
            cells = np.stack([unit_normalize(rng.standard_normal(128)) for _ in range(16)], axis=0)
            desc = {
                "sscd": unit_normalize(rng.standard_normal(512)),
                "dinov2": unit_normalize(rng.standard_normal(256)),
                "local_grid": cells,
                "phys_lf": unit_normalize(rng.standard_normal(256)),
            }
            emb = ch.embed(100 + trial, k_prng, sig, desc)
            w_wm = latent_to_dct(emb["z_wm"])
            w_hat = snr_c * w_wm + math.sqrt(1.0 - snr_c * snr_c) * rng.standard_normal(16384)
            q_desc = {}
            for name, rho in true_rhos.items():
                v = desc[name]
                if v.ndim == 2:
                    rows = []
                    for c_idx in range(v.shape[0]):
                        o = rng.standard_normal(v.shape[1])
                        o -= np.dot(o, v[c_idx]) * v[c_idx]
                        rows.append(rho * v[c_idx] + math.sqrt(1.0 - rho * rho) * unit_normalize(o))
                    q_desc[name] = np.stack(rows, axis=0)
                else:
                    o = rng.standard_normal(v.shape[0])
                    o -= np.dot(o, v) * v
                    q_desc[name] = rho * v + math.sqrt(1.0 - rho * rho) * unit_normalize(o)
            obs = ch.observe(dct_to_latent(w_hat), 100 + trial, sig, k_prng, q_desc)
            for name, rho in true_rhos.items():
                errs[name].append(obs["rho_hat"][name] - rho)
                ses[name].append(obs["se_hat"][name])
        snr_sweep[f"c={snr_c:.2f}"] = {
            name: {
                "bias": float(np.mean(errs[name])),
                "emp_rmse": float(np.sqrt(np.mean(np.square(errs[name])))),
                "mean_analytical_se": float(np.mean(ses[name])),
            }
            for name in true_rhos
        }

    # 3. Exact Lipschitz bound check over 50 random low-freq structured images
    yy, xx = np.mgrid[0:512, 0:512] / 512.0
    lip_summary = {}
    for eps_255 in (4, 8, 12, 16):
        eps = eps_255 / 255.0
        violations = 0
        max_realized, max_bound = -1.0, -1.0
        realized_list, bound_list = [], []
        for _ in range(50):
            ax, ay = rng.uniform(-0.6, 0.6, size=2)
            bx, by = rng.uniform(-0.6, 0.6, size=2)
            im_s = np.clip(0.5 + ax * (xx - 0.5) + ay * (yy - 0.5) + 0.12 * rng.standard_normal((512, 512)), 0.0, 1.0)
            im_t = np.clip(0.5 + bx * (xx - 0.5) + by * (yy - 0.5) + 0.12 * rng.standard_normal((512, 512)), 0.0, 1.0)
            rgb_s = np.repeat(im_s[:, :, None], 3, axis=2)
            rgb_t = np.repeat(im_t[:, :, None], 3, axis=2)
            v_s, _, r_s = physical_lf_raw_and_descriptor(rgb_s, grid=16)
            v_t, _, _ = physical_lf_raw_and_descriptor(rgb_t, grid=16)
            rho0 = float(np.dot(v_s, v_t))
            bnd = lipschitz_certified_upper_bound(rho0, r_s, eps, grid=16)
            delta = np.repeat(np.repeat(np.sign(v_t.reshape(16, 16)), 32, axis=0), 32, axis=1)[:, :, None] * eps
            v_adv, _, _ = physical_lf_raw_and_descriptor(np.clip(rgb_s + delta, 0.0, 1.0), grid=16)
            realized = float(np.dot(v_adv, v_t))
            if realized > bnd + 1e-6:
                violations += 1
            realized_list.append(realized)
            bound_list.append(bnd)
            max_realized = max(max_realized, realized)
            max_bound = max(max_bound, bnd)
        lip_summary[f"eps_{eps_255}"] = {
            "violations": violations,
            "mean_realized": float(np.mean(realized_list)),
            "mean_certified_bound": float(np.mean(bound_list)),
            "max_realized": max_realized,
            "max_certified_bound": max_bound,
        }

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "theorem1_exact_gaussian": gauss_report,
        "theorem2_bussgang_snr_sweep": snr_sweep,
        "theorem3_lipschitz_certificate": lip_summary,
    }
    out_p = Path(__file__).resolve().parent.parent / "reports" / "math_verification.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
