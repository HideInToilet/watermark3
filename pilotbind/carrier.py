"""
Standalone Blind GS++ Sign Layer (PRC 32-bit unique index + 256-bit stream-encrypted owner ID)
with bit-exact fast uint64 GF(2) solver and orthonormal 2D-DCT utilities.
"""
from __future__ import annotations

import hashlib
import math
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.fft import dctn, idctn
from scipy.sparse import csr_matrix
from scipy.special import binom, erf

try:
    import galois
    from ldpc import bp_decoder

    HAS_PRC_DEPS = True
    GF = galois.GF(2)
except Exception:
    HAS_PRC_DEPS = False
    GF = None


# ---------------------------------------------------------------------------
# Orthonormal 2D-DCT, Radial Grid & Haar-LL Geometry Utilities
# ---------------------------------------------------------------------------
def latent_to_dct(z_4x64x64: np.ndarray) -> np.ndarray:
    arr = np.asarray(z_4x64x64, dtype=np.float64).reshape(4, 64, 64)
    out = np.empty_like(arr)
    for c in range(4):
        out[c] = dctn(arr[c], type=2, norm="ortho")
    return out.reshape(-1)


def dct_to_latent(w_1d: np.ndarray) -> np.ndarray:
    arr = np.asarray(w_1d, dtype=np.float64).reshape(4, 64, 64)
    out = np.empty_like(arr)
    for c in range(4):
        out[c] = idctn(arr[c], type=2, norm="ortho")
    return out.reshape(4, 64, 64)


def dct_radial_grid(channels: int = 4, height: int = 64, width: int = 64) -> np.ndarray:
    u = np.arange(height, dtype=np.float64)[:, None]
    v = np.arange(width, dtype=np.float64)[None, :]
    r = np.sqrt(u * u + v * v)
    return np.broadcast_to(r[None, :, :], (channels, height, width)).reshape(-1).copy()


def haar_ll_2x2(z_4x64x64: np.ndarray) -> np.ndarray:
    z = np.asarray(z_4x64x64, dtype=np.float64).reshape(4, 32, 2, 32, 2)
    return 0.5 * z.sum(axis=(2, 4))


# ---------------------------------------------------------------------------
# Bit-Exact Fast uint64 GF(2) Row-Reduction + Linear Solve (1 <= k <= 127)
# ---------------------------------------------------------------------------
def _pack_gf2_matrix(G_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n, k = G_u8.shape
    assert 1 <= k <= 127, f"Supports 1 <= k <= 127, got {k}"
    k_lo = min(k, 64)
    w_lo = np.uint64(1) << np.arange(k_lo, dtype=np.uint64)
    lo = (G_u8[:, :k_lo].astype(np.uint64) * w_lo).sum(axis=1, dtype=np.uint64)
    if k > 64:
        k_hi = k - 64
        w_hi = np.uint64(1) << np.arange(k_hi, dtype=np.uint64)
        hi = (G_u8[:, 64:].astype(np.uint64) * w_hi).sum(axis=1, dtype=np.uint64)
    else:
        hi = np.zeros(n, dtype=np.uint64)
    return lo, hi


def gf2_row_reduce_and_solve_packed(
    lo_ord: np.ndarray,
    hi_ord: np.ndarray,
    x_u8_ord: np.ndarray,
    k: int,
) -> Optional[np.ndarray]:
    assert 1 <= k <= 127, f"Supports 1 <= k <= 127, got {k}"
    lo_work = lo_ord.copy()
    hi_work = hi_ord.copy()
    if k < 64:
        rhs_in_hi = False
        rhs_bit = np.uint64(1) << np.uint64(k)
        lo_work |= x_u8_ord.astype(np.uint64) * rhs_bit
    else:
        rhs_in_hi = True
        rhs_bit = np.uint64(1) << np.uint64(k - 64)
        hi_work |= x_u8_ord.astype(np.uint64) * rhs_bit

    for j in range(k):
        if j < 64:
            bit = np.uint64(1) << np.uint64(j)
            nz = np.flatnonzero(lo_work[j:] & bit)
        else:
            bit = np.uint64(1) << np.uint64(j - 64)
            nz = np.flatnonzero(hi_work[j:] & bit)
        if nz.size == 0:
            return None
        piv = j + int(nz[0])
        if piv != j:
            lo_work[j], lo_work[piv] = lo_work[piv], lo_work[j]
            hi_work[j], hi_work[piv] = hi_work[piv], hi_work[j]
        pj_lo = lo_work[j]
        pj_hi = hi_work[j]
        mask = ((lo_work & bit) != 0) if j < 64 else ((hi_work & bit) != 0)
        mask[j] = False
        lo_work[mask] ^= pj_lo
        hi_work[mask] ^= pj_hi

    if rhs_in_hi:
        return ((hi_work[:k] & rhs_bit) != 0).astype(np.uint8)
    return ((lo_work[:k] & rhs_bit) != 0).astype(np.uint8)


class BlindGSPP:
    """
    Zero-oracle blind GS++ sign layer on d = 16,384 (2 x 8,192):
      - First half [0:8192]     : PRC (n=8192, msg=32-bit index i, t=3, num_test_bits=0)
      - Second half [8192:16384]: 256-bit owner watermark replicated 32x, XORed with
                                  SHAKE-256("gs++|stream|" || i || sk_c), threshold >= 4312/8192.
    """

    HALF = 8192
    INDEX_BITS = 32
    OWNER_BITS = 256
    GS_REPS = 32
    GS_RAW_THRESH = 4312  # P(Bin(8192, 0.5) >= 4312) = 9.54e-7 < 1e-6
    GS_MAJ_THRESH = 167

    def __init__(self, key_dict: Dict[str, Any]):
        assert HAS_PRC_DEPS, "BlindGSPP requires ldpc and galois"
        self.G_u8 = np.ascontiguousarray(key_dict["G_u8"], dtype=np.uint8)
        self.G_lo, self.G_hi = _pack_gf2_matrix(self.G_u8)
        self.H = csr_matrix(
            (key_dict["H_data"], key_dict["H_indices"], key_dict["H_indptr"]),
            shape=tuple(key_dict["H_shape"]),
        )
        self.otp_u8 = np.ascontiguousarray(key_dict["otp_u8"], dtype=np.uint8)
        self.g = int(key_dict["g"])
        self.t = int(key_dict["t"])
        self.k = int(self.G_u8.shape[1])
        self.noise_rate = float(key_dict["noise_rate"])
        self.max_bp_iter = int(key_dict["max_bp_iter"])
        self.sk_c = bytes(key_dict["sk_c"])
        self.owner_s = np.asarray(key_dict["owner_s"], dtype=np.uint8)
        self.owner_rep = np.tile(self.owner_s, self.GS_REPS)
        self.k_prng = bytes(key_dict["k_prng"])
        self._otp_sign = 1.0 - 2.0 * self.otp_u8.astype(np.float64)
        self._key_dict = key_dict

    @classmethod
    def keygen(cls, key_id: str = "pilot_key_0", secret_entropy: Optional[bytes] = None, t: int = 3) -> "BlindGSPP":
        assert HAS_PRC_DEPS, "BlindGSPP.keygen requires ldpc and galois"
        entropy = secret_entropy if secret_entropy is not None else os.urandom(32)
        master_bytes = hashlib.sha256(entropy + b"|pilotbind-gspp|" + key_id.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(master_bytes[:16], "big"))

        n = cls.HALF
        secpar = int(np.log2(binom(n, t)))  # 36
        g = secpar
        noise_rate = float(1.0 - 2.0 ** (-secpar / (g ** 2)))
        k = cls.INDEX_BITS + g  # 68
        r = n - k - secpar  # 8088

        G_mat = GF(rng.integers(0, 2, size=(n, k), dtype=np.uint8))
        row_indices, col_indices, data = [], [], []
        for row in range(r):
            chosen = rng.choice(n - r + row, t - 1, replace=False)
            chosen = np.append(chosen, n - r + row)
            row_indices.extend([row] * t)
            col_indices.extend(chosen.tolist())
            data.extend([1] * t)
            G_mat[n - r + row] = G_mat[chosen[:-1]].sum(axis=0)
        H_mat = csr_matrix((np.array(data, dtype=np.uint8), (row_indices, col_indices)), shape=(r, n))

        otp = GF(rng.integers(0, 2, size=n, dtype=np.uint8))
        perm = rng.permutation(n)
        G_mat = G_mat[perm]
        otp = otp[perm]
        H_mat = H_mat[:, perm].tocsr()
        max_bp_iter = int(np.log(n) / np.log(t))

        sk_c = hashlib.sha256(master_bytes + b"|sk_c").digest()
        k_prng = hashlib.sha256(master_bytes + b"|k_prng").digest()
        owner_s = np.frombuffer(hashlib.shake_256(master_bytes + b"|owner_s").digest(cls.OWNER_BITS), dtype=np.uint8) & 1

        key_dict = {
            "key_id": key_id,
            "G_u8": np.array(G_mat, dtype=np.uint8),
            "H_data": H_mat.data,
            "H_indices": H_mat.indices,
            "H_indptr": H_mat.indptr,
            "H_shape": H_mat.shape,
            "otp_u8": np.array(otp, dtype=np.uint8),
            "g": g,
            "t": t,
            "noise_rate": noise_rate,
            "max_bp_iter": max_bp_iter,
            "sk_c": sk_c,
            "owner_s": owner_s,
            "k_prng": k_prng,
        }
        return cls(key_dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self._key_dict, f)

    @classmethod
    def load(cls, path: Path) -> "BlindGSPP":
        with path.open("rb") as f:
            return cls(pickle.load(f))

    @staticmethod
    def _index_to_bits(index_i: int) -> np.ndarray:
        return np.array([(index_i >> (31 - b)) & 1 for b in range(32)], dtype=np.uint8)

    @staticmethod
    def _bits_to_index(bits: np.ndarray) -> int:
        val = 0
        for b in bits[:32]:
            val = (val << 1) | int(b)
        return int(val)

    def _gs_stream_bits(self, index_i: int) -> np.ndarray:
        raw = hashlib.shake_256(b"gs++|stream|" + int(index_i).to_bytes(4, "big") + self.sk_c).digest(self.HALF)
        return (np.frombuffer(raw, dtype=np.uint8) & 1).astype(np.uint8)

    def encode_signs(self, index_i: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx_bits = self._index_to_bits(index_i)
        r_bits = rng.integers(0, 2, size=self.g, dtype=np.uint8)
        payload = np.concatenate([r_bits, idx_bits])
        c_clean = ((self.G_u8 @ payload) & 1 ^ self.otp_u8).astype(np.uint8)
        e_noise = (rng.random(self.HALF) < self.noise_rate).astype(np.uint8)
        c_noisy = c_clean ^ e_noise

        stream = self._gs_stream_bits(index_i)
        bits_2 = self.owner_rep ^ stream
        sigma_written = np.concatenate([1.0 - 2.0 * c_noisy, 1.0 - 2.0 * bits_2]).astype(np.float64)
        sigma_noiseless = np.concatenate([1.0 - 2.0 * c_clean, 1.0 - 2.0 * bits_2]).astype(np.float64)
        return sigma_written, sigma_noiseless, payload

    def decode_blind(self, z_hat_1d: np.ndarray, default_var: float = 1.5) -> Dict[str, Any]:
        z = np.asarray(z_hat_1d, dtype=np.float64).reshape(-1)
        if z.size != 2 * self.HALF or not np.all(np.isfinite(z)):
            return {
                "detected": False,
                "index_hat": None,
                "sigma_hat": None,
                "prc_payload_hat": None,
                "gs_raw_match": 0,
                "gs_maj_match": 0,
            }
        z1 = z[: self.HALF]
        z2 = z[self.HALF :]

        denom = math.sqrt(2.0 * default_var * (1.0 + default_var))
        post = erf(z1 / denom)
        post = (1.0 - 2.0 * self.noise_rate) * self._otp_sign * post
        ch_probs = np.clip((1.0 - np.abs(post)) / 2.0, 1e-6, 1.0 - 1e-6)
        x_rec = ((1.0 - np.sign(post)) // 2).astype(np.uint8)
        x_rec[post == 0] = 0

        bpd = bp_decoder(
            self.H,
            channel_probs=ch_probs,
            max_iter=self.max_bp_iter,
            bp_method="product_sum",
        )
        x_dec = bpd.decode(x_rec).astype(np.uint8)
        lpr = np.clip(bpd.log_prob_ratios, -40.0, 40.0)
        bpd_probs = 1.0 / (1.0 + np.exp(lpr))
        conf = 2.0 * np.abs(0.5 - bpd_probs)
        order = np.argsort(-conf, kind="mergesort")

        rec_u8 = gf2_row_reduce_and_solve_packed(self.G_lo[order], self.G_hi[order], x_dec[order], self.k)
        if rec_u8 is None:
            return {
                "detected": False,
                "index_hat": None,
                "sigma_hat": None,
                "prc_payload_hat": None,
                "gs_raw_match": 0,
                "gs_maj_match": 0,
            }

        idx_hat = self._bits_to_index(rec_u8[self.g : self.g + self.INDEX_BITS])
        stream_hat = self._gs_stream_bits(idx_hat)
        obs_bits_2 = (z2 < 0.0).astype(np.uint8)
        dec_bits_2 = obs_bits_2 ^ stream_hat
        raw_match = int(np.sum(dec_bits_2 == self.owner_rep))
        maj_bits = (dec_bits_2.reshape(self.GS_REPS, self.OWNER_BITS).sum(axis=0) > (self.GS_REPS // 2)).astype(np.uint8)
        maj_match = int(np.sum(maj_bits == self.owner_s))

        if raw_match < self.GS_RAW_THRESH:
            return {
                "detected": False,
                "index_hat": None,
                "sigma_hat": None,
                "prc_payload_hat": None,
                "gs_raw_match": raw_match,
                "gs_maj_match": maj_match,
            }

        c_prc_hat = ((self.G_u8 @ rec_u8) & 1 ^ self.otp_u8).astype(np.uint8)
        bits_2_hat = self.owner_rep ^ stream_hat
        sigma_hat = np.concatenate([1.0 - 2.0 * c_prc_hat, 1.0 - 2.0 * bits_2_hat]).astype(np.float64)
        return {
            "detected": True,
            "index_hat": idx_hat,
            "sigma_hat": sigma_hat,
            "prc_payload_hat": rec_u8.copy(),
            "gs_raw_match": raw_match,
            "gs_maj_match": maj_match,
        }
