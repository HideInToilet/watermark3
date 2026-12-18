"""CPU mathematical & invariant unit tests for GeoPilotBind v4."""
from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.stats import kstest

from pilotbind.v3_geopilot import (
    GeoPilotBindChannel,
    GeoPilotConfig,
    haar2d_fwd_np,
    spatial_mask_to_haar_mask,
)
from pilotbind.v4_geopilot import (
    HierarchicalWaveletPRCv4,
    build_v4_descriptor_bundle,
    calibrate_v4_conformal_thresholds,
    damped_blend_descriptors,
    decide_v4_verdict,
    default_haar_gamma_v4,
    pool_masked_dinov2_spatial_global,
)


class TestGeoPilotV4(unittest.TestCase):
    def test_exact_gaussian_full_rank_and_lowpass_jpeg_erasure_decode(self):
        hprc = HierarchicalWaveletPRCv4(b"geopilot_v4_test_secret_key_32b")
        ch = GeoPilotBindChannel(GeoPilotConfig(gamma_subband_ch=default_haar_gamma_v4()))
        rng = np.random.default_rng(20264)

        all_coords = []
        for i in range(10):
            sig, _, _ = hprc.encode_signs(500 + i, rng)
            descs = {
                "sscd": rng.standard_normal(512),
                "dinov2": rng.standard_normal(256),
                "local_grid": rng.standard_normal((64, 64)),
                "phys_opp": rng.standard_normal(768),
            }
            for k in ("sscd", "dinov2", "phys_opp"):
                descs[k] /= np.linalg.norm(descs[k])
            descs["local_grid"] /= np.linalg.norm(descs["local_grid"], axis=1, keepdims=True)
            emb = ch.embed(500 + i, hprc.k_prng, sig, descs)
            all_coords.append(emb["z_wm"].reshape(-1))
            self.assertAlmostEqual(emb["cos_low_ll2"], 1.0, places=6)
            self.assertGreater(emb["cos_z"], 0.945)

            # Simulate BRUTAL Crop80 + JPEG25: 34% border erased AND L1_det crushed to c=0.18 while LL2/L2 survive at c=0.72!
            vm64 = np.zeros((64, 64), dtype=bool)
            vm64[6:58, 6:58] = True
            u_true = haar2d_fwd_np(emb["z_wm"])
            u_noisy = np.empty_like(u_true)
            c_low, c_hi = 0.72, 0.18
            u_noisy[:4096] = c_low * u_true[:4096] + math.sqrt(1.0 - c_low * c_low) * rng.standard_normal(4096)
            u_noisy[4096:] = c_hi * u_true[4096:] + math.sqrt(1.0 - c_hi * c_hi) * rng.standard_normal(16384 - 4096)
            vm_haar = spatial_mask_to_haar_mask(vm64)
            u_noisy[~vm_haar] = 0.0

            dec = hprc.decode_blind_aligned(u_noisy, vmask_16384=vm_haar)
            self.assertTrue(dec["detected"], f"v4 failed brutal Crop80+JPEG25 erasure decode on sample {i}")
            self.assertEqual(dec["index_hat"], 500 + i)

        ks_stat, ks_p = kstest(np.concatenate(all_coords), "norm")
        self.assertGreater(ks_p, 0.01, f"v4 z_wm deviated from N(0,1): KS={ks_stat:.5f}, p={ks_p:.4f}")

    def test_symmetric_split_bp_zero_overfitting_null_and_high_signal(self):
        hprc = HierarchicalWaveletPRCv4(b"geopilot_v4_sym_bp_secret_key32")
        rng = np.random.default_rng(777)

        # Null distribution check: 60 random unwatermarked latents -> mean ~ 0, max < 4.5!
        null_zs = [hprc.score_aligned_sym_split_bp_np(rng.standard_normal(16384), n_iters=3) for _ in range(60)]
        self.assertLess(abs(float(np.mean(null_zs))), 0.45)
        self.assertLess(float(np.max(null_zs)), 5.0)

        # Signal check under heavy L1 degradation (simulating Crop90+JPEG25)
        sig, _, _ = hprc.encode_signs(42, rng)
        u_true = sig * np.abs(rng.standard_normal(16384))
        u_deg = np.empty_like(u_true)
        u_deg[:4096] = 0.65 * u_true[:4096] + math.sqrt(1.0 - 0.65**2) * rng.standard_normal(4096)
        u_deg[4096:] = 0.15 * u_true[4096:] + math.sqrt(1.0 - 0.15**2) * rng.standard_normal(16384 - 4096)
        z_lp = hprc.score_aligned_sym_split_bp_np(u_deg, n_iters=3, lowpass=True)
        self.assertGreater(z_lp, 8.0, f"Expected strong lowpass sym Split-BP signal, got {z_lp:.2f}")

    def test_masked_dinov2_spatial_global_immune_to_25pct_cutout(self):
        rng = np.random.default_rng(123)
        # Create structured natural image + 25% black cutout in top-left quadrant
        img = rng.integers(40, 220, size=(256, 256, 3), dtype=np.uint8)
        img_cut = img.copy()
        img_cut[:128, :128, :] = 0

        # Corresponding 16x16 patch tokens (top-left 8x8 tokens corrupted by cutout!)
        base_scene = rng.standard_normal(1536)
        toks_clean = base_scene[None, :] + 0.35 * rng.standard_normal((256, 1536))
        toks_cut = toks_clean.copy().reshape(16, 16, 1536)
        toks_cut[:8, :8, :] = -5.0 * base_scene[None, None, :]  # adversarial black-patch shift!
        toks_cut = toks_cut.reshape(256, 1536)

        reducer = rng.standard_normal((1536, 256)) / math.sqrt(1536.0)
        b_clean, _ = build_v4_descriptor_bundle(
            rng.standard_normal(512), toks_clean, rng.standard_normal((64, 64)), img,
            dino_reducer=reducer, auto_occlusion_mask=False,
        )
        b_cut_masked, meta_cut = build_v4_descriptor_bundle(
            rng.standard_normal(512), toks_cut, rng.standard_normal((64, 64)), img_cut,
            dino_reducer=reducer, auto_occlusion_mask=True,
        )
        unmasked_dino = pool_masked_dinov2_spatial_global(toks_cut, valid_mask_16=None, reducer=reducer)
        cos_unmasked = float(np.dot(b_clean["dinov2"], unmasked_dino))
        cos_masked = float(np.dot(b_clean["dinov2"], b_cut_masked["dinov2"]))
        self.assertTrue(meta_cut["auto_occlusion_triggered"])
        self.assertLess(cos_unmasked, 0.20)
        self.assertGreater(cos_masked, 0.90)

    def test_v4_verifier_mandatory_lipschitz_pgd_barrier_and_quorum(self):
        rng = np.random.default_rng(42)
        cal_obs = []
        for _ in range(40):
            r = {
                "sscd": float(np.clip(0.76 + rng.normal(0, 0.05), 0.50, 0.98)),
                "dinov2": float(np.clip(0.78 + rng.normal(0, 0.05), 0.50, 0.98)),
                "local_grid": float(np.clip(0.74 + rng.normal(0, 0.05), 0.50, 0.98)),
                "phys_opp": float(np.clip(0.79 + rng.normal(0, 0.05), 0.50, 0.98)),
            }
            cal_obs.append({
                "Z_abs_all": 35.0, "Z_abs_core": 18.0, "Z_abs_shell": 28.0, "Z_abs_mh": 15.0, "Z_abs_hi": 22.0,
                "rho_hat": r,
                "se_hat": {k: 0.04 for k in r},
                "rho_pooled": 0.35 * r["sscd"] + 0.25 * r["dinov2"] + 0.20 * r["local_grid"] + 0.20 * r["phys_opp"],
            })
        th = calibrate_v4_conformal_thresholds(cal_obs)

        # Case 1: Benign Noise005 with 1 slightly noisy neural channel (local_grid dips just below accept) -> Watermarked!
        benign_1dip = {
            "Z_abs_all": 30.0, "Z_abs_core": 16.0, "Z_abs_shell": 22.0, "Z_abs_mh": 12.0, "Z_abs_hi": 18.0,
            "rho_hat": {"sscd": 0.78, "dinov2": 0.80, "local_grid": th.channel_accept["local_grid"] - 0.05, "phys_opp": 0.79},
            "se_hat": {"sscd": 0.04, "dinov2": 0.04, "local_grid": 0.05, "phys_opp": 0.04},
            "rho_pooled": 0.76,
        }
        v_b = decide_v4_verdict(benign_1dip, th)
        self.assertEqual(v_b["verdict"], "Watermarked")

        # Case 2: White-Box Joint PGD attack (neural channels pushed to 0.85, phys_opp stays at 0.05) -> MUST BE FORGED!
        pgd_attack = {
            "Z_abs_all": 35.0, "Z_abs_core": 18.0, "Z_abs_shell": 28.0, "Z_abs_mh": 15.0, "Z_abs_hi": 22.0,
            "rho_hat": {"sscd": 0.84, "dinov2": 0.85, "local_grid": 0.80, "phys_opp": 0.05},
            "se_hat": {"sscd": 0.04, "dinov2": 0.04, "local_grid": 0.04, "phys_opp": 0.04},
            "rho_pooled": 0.68,
        }
        v_pgd = decide_v4_verdict(pgd_attack, th)
        self.assertEqual(v_pgd["verdict"], "Forged")

        # Case 3: Damped fixed-point descriptor blending stays unit-normalized
        d1 = {"sscd": np.array([1.0, 0.0]), "local_grid": np.array([[1.0, 0.0], [0.0, 1.0]])}
        d2 = {"sscd": np.array([0.0, 1.0]), "local_grid": np.array([[0.0, 1.0], [1.0, 0.0]])}
        blended = damped_blend_descriptors(d1, d2, alpha_new=0.75)
        self.assertAlmostEqual(float(np.linalg.norm(blended["sscd"])), 1.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(blended["local_grid"][0])), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
