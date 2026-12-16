"""Comprehensive CPU unit tests for PilotBind mathematical guarantees and verifier logic."""
from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.stats import kstest

from pilotbind.carrier import dct_to_latent, latent_to_dct
from pilotbind.channel import (
    DEFAULT_SPECTRAL_BANDS,
    PilotBindChannel,
    PilotBindConfig,
    gauss_to_halfnorm,
    keyed_pilot_gaussian,
)
from pilotbind.descriptors import (
    lipschitz_certified_upper_bound,
    physical_lf_raw_and_descriptor,
    pool_dinov2_patches_to_grid,
    unit_normalize,
)
from pilotbind.verifier import PilotBindThresholds, decide_pilotbind_verdict


class TestPilotBindMath(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261215)
        self.k_prng = b"K" * 32
        self.ch = PilotBindChannel(PilotBindConfig())

    def _random_descriptors(self, seed: int):
        r = np.random.default_rng(seed)
        img = r.uniform(0.0, 1.0, size=(512, 512, 3))
        cells = np.stack([unit_normalize(r.standard_normal(128)) for _ in range(16)], axis=0)
        return {
            "sscd": unit_normalize(r.standard_normal(512)),
            "dinov2": unit_normalize(r.standard_normal(256)),
            "local_grid": cells,
            "phys_lf": physical_lf_raw_and_descriptor(img)[0],
        }

    def test_exact_gaussian_distribution_preservation(self):
        """Theorem 1: Released latent z_wm is exact N(0, I_d) with zero fallback."""
        samples = []
        for idx in range(25):
            sig = self.rng.choice([-1.0, 1.0], size=16384)
            desc = self._random_descriptors(1000 + idx)
            out = self.ch.embed(idx, self.k_prng, sig, desc)
            self.assertFalse(out["fallback"])
            self.assertGreater(out["cos_z"], 0.93)
            self.assertGreater(out["cos_low_r24"], 0.98)
            samples.append(out["z_wm"].ravel().astype(np.float64))
        pooled = np.concatenate(samples)
        # KS test against standard N(0, 1) across 409,600 coordinates
        stat, pval = kstest(pooled, "norm")
        self.assertLess(abs(float(np.mean(pooled))), 0.01)
        self.assertLess(abs(float(np.std(pooled)) - 1.0), 0.01)
        self.assertGreater(pval, 0.01, f"KS test failed: stat={stat}, p={pval}")

    def test_bussgang_unbiased_recovery_and_wiener_blur_adaptation(self):
        """Theorem 2: Band-wise Wiener Bussgang estimator recovers exact continuous cosines, even when Band 3 is wiped."""
        sig = self.rng.choice([-1.0, 1.0], size=16384)
        desc = self._random_descriptors(77)
        emb = self.ch.embed(7, self.k_prng, sig, desc)
        w_wm = latent_to_dct(emb["z_wm"])

        # Build correlated query descriptors with known ground-truth cosines
        true_rhos = {"sscd": 0.80, "dinov2": 0.90, "local_grid": 0.75, "phys_lf": 0.95}
        q_desc = {}
        for name, rho in true_rhos.items():
            v = desc[name]
            if v.ndim == 2:
                rows = []
                for c in range(v.shape[0]):
                    orth = self.rng.standard_normal(v.shape[1])
                    orth -= np.dot(orth, v[c]) * v[c]
                    orth = unit_normalize(orth)
                    rows.append(rho * v[c] + math.sqrt(1.0 - rho * rho) * orth)
                q_desc[name] = np.stack(rows, axis=0)
            else:
                orth = self.rng.standard_normal(v.shape[0])
                orth -= np.dot(orth, v) * v
                orth = unit_normalize(orth)
                q_desc[name] = rho * v + math.sqrt(1.0 - rho * rho) * orth

        # Case A: Clean inversion (c = 0.85)
        w_clean = 0.85 * w_wm + math.sqrt(1.0 - 0.85 ** 2) * self.rng.standard_normal(16384)
        obs_clean = self.ch.observe(dct_to_latent(w_clean), 7, sig, self.k_prng, q_desc)
        for name, rho in true_rhos.items():
            self.assertAlmostEqual(obs_clean["rho_hat"][name], rho, delta=0.10, msg=f"Clean bias on {name}")

        # Case B: Severe low-pass blur wiping out Band 3 (r >= 40 -> pure noise!), preserving Bands 0-2
        w_blur = w_wm.copy()
        r = self.ch.radii
        w_blur[r < 24.0] = 0.80 * w_wm[r < 24.0] + 0.60 * self.rng.standard_normal(int(np.sum(r < 24.0)))
        w_blur[(r >= 24.0) & (r < 40.0)] = 0.55 * w_wm[(r >= 24.0) & (r < 40.0)] + math.sqrt(1.0 - 0.55 ** 2) * self.rng.standard_normal(int(np.sum((r >= 24.0) & (r < 40.0))))
        w_blur[r >= 40.0] = self.rng.standard_normal(int(np.sum(r >= 40.0)))
        obs_blur = self.ch.observe(dct_to_latent(w_blur), 7, sig, self.k_prng, q_desc)
        # Band 3 automatically dropped out, yet pooled & individual cosines remain strongly recovered!
        self.assertGreater(obs_blur["rho_pooled"], 0.65)
        self.assertGreater(obs_blur["rho_hat"]["sscd"], 0.55)
        self.assertGreater(obs_blur["rho_hat"]["phys_lf"], 0.65)

    def test_local_4x4_tamper_localization(self):
        """Channel 2 recovers exact 4x4 spatial tamper heatmap blind without a database."""
        sig = self.rng.choice([-1.0, 1.0], size=16384)
        desc = self._random_descriptors(99)
        emb = self.ch.embed(11, self.k_prng, sig, desc)
        w_wm = latent_to_dct(emb["z_wm"])
        w_clean = 0.90 * w_wm + math.sqrt(1.0 - 0.90 ** 2) * self.rng.standard_normal(16384)

        # Tamper cells 5 and 6 (2 of 16 cells = 12.5% area!) with orthogonal features
        q_desc = {k: v.copy() for k, v in desc.items()}
        for bad_cell in (5, 6):
            q_desc["local_grid"][bad_cell] = unit_normalize(self.rng.standard_normal(128))
        obs = self.ch.observe(dct_to_latent(w_clean), 11, sig, self.k_prng, q_desc)
        hmap = obs["local_heatmap"]
        self.assertIsNotNone(hmap)
        self.assertEqual(len(hmap), 16)
        tampered_vals = [hmap[5], hmap[6]]
        intact_vals = [hmap[i] for i in range(16) if i not in (5, 6)]
        self.assertLess(max(tampered_vals), 0.35)
        self.assertGreater(min(intact_vals), 0.65)

    def test_four_state_verdicts_and_scrub_reflect_vetoes(self):
        """Verifies Watermarked, Forged (mismatch + ScrubMag + Shell-Scrub + Reflect05), and Unverified (wide CI)."""
        sig = self.rng.choice([-1.0, 1.0], size=16384)
        desc = self._random_descriptors(123)
        emb = self.ch.embed(15, self.k_prng, sig, desc)
        w_wm = latent_to_dct(emb["z_wm"])

        th = PilotBindThresholds(
            pooled_accept=0.45,
            pooled_forge=0.45,
            channel_accept={"sscd": 0.40, "phys_lf": 0.40},
            channel_forge={"sscd": 0.40, "phys_lf": 0.40},
        )

        # 1. Clean genuine -> Watermarked
        obs_ok = self.ch.observe(emb["z_wm"], 15, sig, self.k_prng, desc)
        self.assertEqual(decide_pilotbind_verdict(obs_ok, th)["verdict"], "Watermarked")

        # 2. Cross-image forgery -> Forged
        other = self._random_descriptors(999)
        obs_fg = self.ch.observe(emb["z_wm"], 15, sig, self.k_prng, other)
        self.assertEqual(decide_pilotbind_verdict(obs_fg, th)["verdict"], "Forged")

        # 3. Full ScrubMag (keep signs, resample all magnitudes) -> Forged via pilot_all_veto
        w_scrub = sig * np.abs(self.rng.standard_normal(16384))
        obs_sc = self.ch.observe(dct_to_latent(w_scrub), 15, sig, self.k_prng, desc)
        d_sc = decide_pilotbind_verdict(obs_sc, th)
        self.assertEqual(d_sc["verdict"], "Forged")
        self.assertEqual(d_sc["reason"], "pilot_all_veto")

        # 4. Shell-Scrub (keep signs & r<24 intact, resample r>=24) -> Forged via pilot_shell_veto
        w_sh = w_wm.copy()
        sh_m = self.ch.radii >= 24.0
        w_sh[sh_m] = sig[sh_m] * np.abs(self.rng.standard_normal(int(np.sum(sh_m))))
        obs_sh = self.ch.observe(dct_to_latent(w_sh), 15, sig, self.k_prng, desc)
        d_sh = decide_pilotbind_verdict(obs_sh, th)
        self.assertEqual(d_sh["verdict"], "Forged")
        self.assertEqual(d_sh["reason"], "pilot_shell_veto")

        # 5. Reflect-0.5 (flip g -> -g on 50% coords) -> Forged via pilot_all_veto AND Z2_abs_all >> 0
        g_wm = emb["g_wm"].copy()
        flip_m = self.rng.random(16384) < 0.5
        g_wm[flip_m] *= -1.0
        w_ref05 = sig * gauss_to_halfnorm(g_wm)
        obs_r05 = self.ch.observe(dct_to_latent(w_ref05), 15, sig, self.k_prng, desc)
        self.assertEqual(decide_pilotbind_verdict(obs_r05, th)["verdict"], "Forged")
        self.assertGreater(obs_r05["Z2_abs_all"], 20.0)

        # 6. Ambiguous high-noise genuine sample -> Unverified (NOT false Forged!)
        obs_amb = dict(obs_ok)
        obs_amb["rho_pooled"] = 0.38
        obs_amb["se_pooled"] = 0.12  # 0.38 + 1.96*0.12 = 0.615 >= 0.45 -> ambiguous!
        obs_amb["rho_hat"] = {k: 0.38 for k in obs_ok["rho_hat"]}
        obs_amb["se_hat"] = {k: 0.15 for k in obs_ok["se_hat"]}
        self.assertEqual(decide_pilotbind_verdict(obs_amb, th)["verdict"], "Unverified")

    def test_lipschitz_certified_bound_theorem(self):
        """Theorem 3: Exact closed-form geometric upper bound holds strictly against worst-case l_inf attacks."""
        img_src = self.rng.uniform(0.1, 0.9, size=(512, 512, 3))
        img_tgt = self.rng.uniform(0.1, 0.9, size=(512, 512, 3))
        # Give target a strong low-freq gradient so it differs cleanly from src
        yy, xx = np.mgrid[0:512, 0:512] / 512.0
        img_src[:, :, :] = np.clip(0.3 + 0.5 * xx[:, :, None] + 0.1 * self.rng.standard_normal((512, 512, 3)), 0.0, 1.0)
        img_tgt[:, :, :] = np.clip(0.3 + 0.5 * yy[:, :, None] + 0.1 * self.rng.standard_normal((512, 512, 3)), 0.0, 1.0)

        v_src, _, r_src = physical_lf_raw_and_descriptor(img_src, grid=16)
        v_tgt, _, _ = physical_lf_raw_and_descriptor(img_tgt, grid=16)
        rho0 = float(np.dot(v_src, v_tgt))

        for eps_255 in (4, 8, 12, 16):
            eps = eps_255 / 255.0
            bound = lipschitz_certified_upper_bound(rho0, r_src, eps, grid=16)
            # Construct worst-case l_inf perturbation aligned with v_tgt in each 32x32 block!
            tgt_grid = v_tgt.reshape(16, 16)
            delta = np.repeat(np.repeat(np.sign(tgt_grid), 32, axis=0), 32, axis=1)[:, :, None] * eps
            img_adv = np.clip(img_src + delta, 0.0, 1.0)
            v_adv, _, _ = physical_lf_raw_and_descriptor(img_adv, grid=16)
            realized = float(np.dot(v_adv, v_tgt))
            self.assertLessEqual(realized, bound + 1e-6, f"Bound violated at eps={eps_255}/255: {realized} > {bound}")

    def test_dinov2_patch_grid_pooling(self):
        toks = self.rng.standard_normal((256, 1536))
        grid = pool_dinov2_patches_to_grid(toks, grid=4)
        self.assertEqual(grid.shape, (16, 1536))
        norms = np.linalg.norm(grid, axis=1)
        np.testing.assert_allclose(norms, np.ones(16), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
