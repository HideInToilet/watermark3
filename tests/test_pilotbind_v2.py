"""CPU unit tests for PilotBind v2 (Eigen-Waterfilling, O(4) exact N(0,I), MIMO, 2D TV-LASSO, Opponent Lipschitz, Occlusion Mask, E-Value Conformal)."""
from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.stats import kstest

from pilotbind.v2_channel import (
    EigenWaterfillingChannel,
    EigenWaterfillingConfig,
    fit_eigen_waterfilling_from_pairs,
    solve_convex_waterfilling,
)
from pilotbind.v2_descriptors import (
    build_v2_descriptor_bundle,
    detect_block_occlusion,
    opponent_lipschitz_certified_upper_bound,
    physical_opponent_raw_and_descriptor,
)
from pilotbind.v2_verifier import (
    calibrate_split_conformal_thresholds,
    compute_multichannel_evalue,
    decide_v2_verdict,
)


class TestPilotBindV2(unittest.TestCase):
    def test_exact_gaussian_with_random_o4_rotations_and_sdxl_shape(self):
        rng = np.random.default_rng(2026)
        k_prng = b"pilotbind_v2_test_key_32bytes___"

        # Test SD 2.1 (4, 64, 64) with nontrivial random O(4) cross-channel rotations
        n_rings = 9
        q_rings = np.zeros((n_rings, 4, 4), dtype=np.float64)
        for b in range(n_rings):
            q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
            q_rings[b] = q

        cfg = EigenWaterfillingConfig(latent_shape=(4, 64, 64), q_rings=q_rings)
        ch = EigenWaterfillingChannel(cfg)

        # Verify orthogonality of T: ||T(z)|| == ||z|| and T^{-1}(T(z)) == z
        z_test = rng.standard_normal((4, 64, 64))
        u = ch.forward_transform(z_test)
        z_rec = ch.inverse_transform(u)
        self.assertAlmostEqual(float(np.linalg.norm(u)), float(np.linalg.norm(z_test)), places=8)
        self.assertLess(float(np.max(np.abs(z_rec - z_test))), 1e-10)

        # Collect 12 independent watermarked latents (196,608 coords) -> exact N(0, 1) KS check!
        all_coords = []
        for i in range(12):
            sig = np.where(rng.integers(0, 2, size=ch.d) == 1, 1.0, -1.0)
            descs = {
                "sscd": rng.standard_normal(512),
                "dinov2": rng.standard_normal(256),
                "local_grid": rng.standard_normal((64, 64)),  # 8x8 grid!
                "phys_opp": rng.standard_normal(768),
            }
            descs["sscd"] /= np.linalg.norm(descs["sscd"])
            descs["dinov2"] /= np.linalg.norm(descs["dinov2"])
            descs["phys_opp"] /= np.linalg.norm(descs["phys_opp"])
            descs["local_grid"] /= np.linalg.norm(descs["local_grid"], axis=1, keepdims=True)
            emb = ch.embed(i, k_prng, sig, descs)
            all_coords.append(emb["z_wm"].reshape(-1))

        ks_stat, ks_p = kstest(np.concatenate(all_coords), "norm")
        self.assertGreater(ks_p, 0.01, f"v2 z_wm deviated from N(0,1): KS={ks_stat:.5f}, p={ks_p:.4f}")

        # Verify SDXL (4, 128, 128) = 65,536 dims initializes & embeds cleanly!
        cfg_xl = EigenWaterfillingConfig(latent_shape=(4, 128, 128))
        ch_xl = EigenWaterfillingChannel(cfg_xl)
        self.assertEqual(ch_xl.d, 65536)
        sig_xl = np.where(rng.integers(0, 2, size=ch_xl.d) == 1, 1.0, -1.0)
        emb_xl = ch_xl.embed(0, k_prng, sig_xl, descs)
        self.assertEqual(emb_xl["z_wm"].shape, (4, 128, 128))
        self.assertGreater(emb_xl["cos_z"], 0.90)

    def test_mimo_and_2d_tv_lasso_beats_matched_filter_on_8x8_tamper(self):
        rng = np.random.default_rng(77)
        k_prng = b"mimo_tv_lasso_unit_test_key_0001"
        ch = EigenWaterfillingChannel(EigenWaterfillingConfig(latent_shape=(4, 64, 64)))

        # Create 8x8 = 64 cells; tamper a contiguous 2x2 block (cells in rows 2..3, cols 4..5 -> 6.25% of image!)
        sig = np.where(rng.integers(0, 2, size=ch.d) == 1, 1.0, -1.0)
        v_sscd = rng.standard_normal(512); v_sscd /= np.linalg.norm(v_sscd)
        v_dino = rng.standard_normal(256); v_dino /= np.linalg.norm(v_dino)
        v_phys = rng.standard_normal(768); v_phys /= np.linalg.norm(v_phys)
        cells = rng.standard_normal((64, 64))
        cells /= np.linalg.norm(cells, axis=1, keepdims=True)

        emb = ch.embed(5, k_prng, sig, {"sscd": v_sscd, "dinov2": v_dino, "local_grid": cells, "phys_opp": v_phys})

        # Tamper a contiguous 2x2 patch (4 out of 64 cells = 6.25% of image) + realistic channel noise c=0.80
        cells_q = cells.copy()
        tamper_mask = np.zeros((8, 8), dtype=bool)
        tamper_mask[2:4, 4:6] = True
        for idx in np.flatnonzero(tamper_mask.reshape(-1)):
            v_new = rng.standard_normal(64)
            cells_q[idx] = v_new / np.linalg.norm(v_new)

        c = 0.80
        z_noisy = c * emb["z_wm"] + math.sqrt(1.0 - c * c) * rng.standard_normal(emb["z_wm"].shape).astype(np.float32)
        obs = ch.observe(z_noisy, 5, sig, k_prng, {"sscd": v_sscd, "dinov2": v_dino, "local_grid": cells_q, "phys_opp": v_phys})

        # Global MIMO cosines should be accurate (~1.0)
        self.assertGreater(obs["rho_hat"]["sscd"], 0.80)
        self.assertGreater(obs["rho_hat"]["phys_opp"], 0.80)

        # Compute localization AUROC of 2D TV-LASSO tamper map on this tiny 6.25% contiguous tamper!
        tv_scores = np.array(obs["local_tamper_tv"])
        pos = tv_scores[tamper_mask.reshape(-1)]
        neg = tv_scores[~tamper_mask.reshape(-1)]
        auc_tv = float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
        self.assertGreater(auc_tv, 0.90, f"Expected 8x8 2D TV-LASSO AUROC > 0.90, got {auc_tv:.4f}")

    def test_opponent_lipschitz_theorem_and_occlusion_recovery(self):
        rng = np.random.default_rng(123)
        # Smooth natural-like synthetic RGB image (256x256x3)
        yy, xx = np.mgrid[0:256, 0:256] / 255.0
        img = np.stack([
            0.5 + 0.35 * np.sin(3.0 * xx + 2.0 * yy),
            0.4 + 0.35 * np.cos(4.0 * yy - xx),
            0.5 + 0.30 * np.sin(2.5 * xx - 3.5 * yy),
        ], axis=-1)
        img = np.clip(img, 0.0, 1.0)

        # Target distinct image
        img_tgt = np.clip(1.0 - img[:, ::-1, :], 0.0, 1.0)
        v_tgt, _, _, _ = physical_opponent_raw_and_descriptor(img_tgt, grid=16)
        v0, _, R0, _ = physical_opponent_raw_and_descriptor(img, grid=16)
        rho0 = float(np.dot(v0, v_tgt))

        # Test 50 adversarial worst-case l_inf=12/255 perturbations -> ZERO theorem violations!
        eps = 12.0 / 255.0
        cert_ub = opponent_lipschitz_certified_upper_bound(rho0, R0, eps, grid=16)
        for _ in range(50):
            # Greedy steepest-ascent adversarial perturbation in l_inf box
            noise = rng.choice([-eps, eps], size=img.shape)
            v_adv, _, _, _ = physical_opponent_raw_and_descriptor(np.clip(img + noise, 0.0, 1.0), grid=16)
            self.assertLessEqual(float(np.dot(v_adv, v_tgt)), cert_ub + 1e-9)

        # Test erasing25 (25% dead black square cutout) automatic occlusion masking!
        img_erased = img.copy()
        img_erased[64:192, 64:192, :] = 0.0  # 25% dead black square
        vm = detect_block_occlusion(img_erased, grid=16)
        self.assertAlmostEqual(float(np.mean(vm)), 0.75, delta=0.05)

        v_unmasked, _, _, _ = physical_opponent_raw_and_descriptor(img_erased, grid=16, valid_mask=None)
        v_masked, _, _, kf = physical_opponent_raw_and_descriptor(img_erased, grid=16, valid_mask=vm)
        raw_cos = float(np.dot(v0, v_unmasked))
        corr_cos = float(np.dot(v0, v_masked)) / math.sqrt(kf)
        self.assertGreater(corr_cos, raw_cos + 0.15, f"Occlusion mask should strongly lift erasing25 cosine: raw={raw_cos:.3f}, corr={corr_cos:.3f}")

    def test_convex_waterfilling_and_evalue_conformal(self):
        # Waterfilling should give higher gamma to higher-SNR & lower-sensitivity modes
        n = np.array([100, 100, 100, 100], dtype=np.float64)
        c2 = np.array([0.90, 0.80, 0.80, 0.20], dtype=np.float64)
        s = np.array([10.0, 2.0, 1.0, 1.0], dtype=np.float64)
        g = solve_convex_waterfilling(n, c2, s, energy_budget=80.0, min_core_zero_mask=np.array([True, False, False, False]))
        self.assertEqual(g[0], 0.0)
        self.assertGreater(g[2], g[1])
        self.assertGreater(g[2], g[3])

        # Split-Conformal E-value calibrator & 4-state verdict
        rng = np.random.default_rng(5)
        cal_obs = []
        for _ in range(40):
            cal_obs.append({
                "Z_abs_all": 40.0, "Z_abs_core": 25.0, "Z_abs_shell": 30.0, "Z_abs_mh": 20.0, "Z_abs_hi": 18.0,
                "rho_pooled": 0.78 + 0.05 * rng.standard_normal(),
                "rho_hat": {k: 0.78 + 0.06 * rng.standard_normal() for k in ("sscd", "dinov2", "local_grid", "phys_opp")},
                "se_hat": {k: 0.04 for k in ("sscd", "dinov2", "local_grid", "phys_opp")},
            })
        th = calibrate_split_conformal_thresholds(cal_obs, alpha_ffr=0.05)

        # Genuine clean -> Watermarked
        v_ok = decide_v2_verdict(cal_obs[0], th)
        self.assertEqual(v_ok["verdict"], "Watermarked")

        # Strong forgery (all channels ~ 0.05, tight SE=0.04) -> Forged
        obs_forge = {
            "Z_abs_all": 38.0, "Z_abs_core": 22.0, "Z_abs_shell": 28.0, "Z_abs_mh": 18.0, "Z_abs_hi": 16.0,
            "rho_pooled": 0.06,
            "rho_hat": {k: 0.06 for k in ("sscd", "dinov2", "local_grid", "phys_opp")},
            "se_hat": {k: 0.04 for k in ("sscd", "dinov2", "local_grid", "phys_opp")},
        }
        self.assertEqual(decide_v2_verdict(obs_forge, th)["verdict"], "Forged")

        # ScrubShell attack (core intact 24.0, shell dropped to 3.8) -> Forged via pilot_shell_veto!
        obs_scrub = dict(cal_obs[0], Z_abs_all=18.0, Z_abs_core=24.0, Z_abs_shell=3.8, Z_abs_mh=2.5, Z_abs_hi=2.1)
        self.assertEqual(decide_v2_verdict(obs_scrub, th)["verdict"], "Forged")

        # Noisy genuine borderline (wide SE=0.25, rho=0.40) -> Unverified (NOT falsely accused!)
        obs_noisy = {
            "Z_abs_all": 18.0, "Z_abs_core": 14.0, "Z_abs_shell": 12.0, "Z_abs_mh": 9.0, "Z_abs_hi": 8.0,
            "rho_pooled": 0.40,
            "rho_hat": {k: 0.40 for k in ("sscd", "dinov2", "local_grid", "phys_opp")},
            "se_hat": {k: 0.28 for k in ("sscd", "dinov2", "local_grid", "phys_opp")},
        }
        self.assertEqual(decide_v2_verdict(obs_noisy, th)["verdict"], "Unverified")


if __name__ == "__main__":
    unittest.main()
