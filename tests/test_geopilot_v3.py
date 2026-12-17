"""CPU unit tests for GeoPilotBind (PilotBind v3): exact N(0,I), H-PRC noisy+erasure BP decode, Mask-Aware MIMO + 8x8 TV-LASSO."""
from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.stats import kstest

from pilotbind.v3_geopilot import (
    GeoPilotBindChannel,
    GeoPilotConfig,
    HierarchicalWaveletPRC,
    haar2d_fwd_np,
    haar2d_inv_np,
    spatial_mask_to_haar_mask,
)


class TestGeoPilotV3(unittest.TestCase):
    def test_haar2d_exact_orthonormality(self):
        rng = np.random.default_rng(1)
        z = rng.standard_normal((4, 64, 64))
        u = haar2d_fwd_np(z)
        z2 = haar2d_inv_np(u)
        self.assertAlmostEqual(float(np.linalg.norm(u)), float(np.linalg.norm(z)), places=10)
        self.assertLess(float(np.max(np.abs(z2 - z))), 1e-11)

    def test_hprc_exact_gaussian_and_erasure_decode(self):
        hprc = HierarchicalWaveletPRC(b"geopilot_unit_test_secret_key_32")
        ch = GeoPilotBindChannel(GeoPilotConfig())
        rng = np.random.default_rng(2026)

        all_coords = []
        for i in range(12):
            sig, _, _ = hprc.encode_signs(100 + i, rng)
            descs = {
                "sscd": rng.standard_normal(512),
                "dinov2": rng.standard_normal(256),
                "local_grid": rng.standard_normal((64, 64)),
                "phys_opp": rng.standard_normal(768),
            }
            for k in ("sscd", "dinov2", "phys_opp"):
                descs[k] /= np.linalg.norm(descs[k])
            descs["local_grid"] /= np.linalg.norm(descs["local_grid"], axis=1, keepdims=True)
            emb = ch.embed(100 + i, hprc.k_prng, sig, descs)
            all_coords.append(emb["z_wm"].reshape(-1))
            self.assertAlmostEqual(emb["cos_low_ll2"], 1.0, places=6)

            # Simulate Crop80 erasure (outer 6 latent pixels zeroed = 34% erased!) + noise c=0.72!
            vm64 = np.zeros((64, 64), dtype=bool)
            vm64[6:58, 6:58] = True
            c = 0.72
            z_noisy = c * emb["z_wm"] + math.sqrt(1.0 - c * c) * rng.standard_normal((4, 64, 64)).astype(np.float32)
            z_noisy[:, ~vm64] = 0.0
            u_hat = haar2d_fwd_np(z_noisy)
            vm_haar = spatial_mask_to_haar_mask(vm64)

            dec = hprc.decode_blind_aligned(u_hat, vmask_16384=vm_haar)
            self.assertTrue(dec["detected"], f"H-PRC failed erasure+noise decode on sample {i}")
            self.assertEqual(dec["index_hat"], 100 + i)

            # Verify Mask-Aware MIMO readout recovers accurate cosines even with 34% border erased!
            obs = ch.observe(z_noisy, dec["index_hat"], dec["sigma_hat"], hprc.k_prng, descs, valid_mask_64x64=vm64)
            self.assertGreater(obs["rho_pooled"], 0.85)
            self.assertLess(obs["se_pooled"], 0.05)

        ks_stat, ks_p = kstest(np.concatenate(all_coords), "norm")
        self.assertGreater(ks_p, 0.01, f"GeoPilot z_wm deviated from N(0,1): KS={ks_stat:.5f}, p={ks_p:.4f}")

        # 50 random Gaussians -> 0 false accepts!
        fp = sum(1 for _ in range(50) if hprc.decode_blind_aligned(rng.standard_normal(16384))["detected"])
        self.assertEqual(fp, 0)

    def test_hprc_full_gf2_rank_under_arbitrary_crops(self):
        """Regression test: balanced-degree spatially-permuted LL2 must have FULL GF(2) rank 84/84 under ANY crop!"""
        hprc = HierarchicalWaveletPRC(b"GeoPilotBind_v3_MasterSecret_2026")
        crop_masks = []
        for s0, s1, c0, c1 in [(4, 60, 4, 60), (8, 56, 8, 56), (0, 48, 0, 48), (16, 64, 16, 64), (12, 60, 4, 52)]:
            m = np.zeros((64, 64), dtype=bool)
            m[s0:s1, c0:c1] = True
            crop_masks.append(m)
        for idx_m, m in enumerate(crop_masks):
            vl = np.flatnonzero(spatial_mask_to_haar_mask(m)[:1024])
            M = hprc.G_u8[vl].copy()
            rk = 0
            for col in range(hprc.K):
                nz = np.flatnonzero(M[rk:, col])
                if nz.size == 0:
                    continue
                piv = rk + int(nz[0])
                M[[rk, piv]] = M[[piv, rk]]
                el = np.flatnonzero(M[:, col])
                el = el[el != rk]
                M[el] ^= M[rk]
                rk += 1
            self.assertEqual(rk, hprc.K, f"Crop mask {idx_m} lost GF(2) rank: {rk}/{hprc.K}")


if __name__ == "__main__":
    unittest.main()
