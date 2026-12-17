"""
PilotBind v2 (watermark3) Real GPU Head-to-Head Benchmark:
  Part A: SD 2.1 (512x512) Head-to-Head PilotBind v1 vs PilotBind v2 (cal24 -> test32)
          - Cal-only Eigen-Waterfilling + per-ring O(4) cross-channel PCA rotation
          - 5G MIMO Joint Decorrelation + 2D TV-LASSO Sparse Localization (8x8 vs v1 4x4!)
          - Auto Occlusion Masking (cures erasing25!) + 16x16 Opponent-Color Lipschitz Core
          - Correlation-Free E-Value + Split-Conformal 4-State Guarantee + Spectral-Slope Pilot Veto
          - Full stress suite: Clean, Dist-9 (incl. Erasing25, JPEG25, Blur3, Noise005, Crop90, Regen06),
            ScrubMag, ScrubShell, Reflect05, 12.5% & 6.25% Local Tamper, Live 120-step Imprint (N=12),
            Reprompt, White-Box 40-step Joint PGD (eps=4/8/12, NO PC!), COCO Null-64.
  Part B: Zero-Shot Cross-Architecture Scaling to SDXL 1.0 (1024x1024, 4x128x128 = 65,536 dims!)
          - Tiled 4-block BlindGSPP + EigenWaterfilling + 8x8 TV-LASSO + Opponent-Color Core!

Stage-batched GPU execution (zero CPU<->GPU model thrashing) for ~40-50 min total runtime on 1 RTX 3090.
"""
from __future__ import annotations

import argparse
import gc
import hmac
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pilotbind.carrier import BlindGSPP, latent_to_dct
from pilotbind.channel import PilotBindChannel, PilotBindConfig
from pilotbind.descriptors import (
    build_descriptor_bundle,
    lipschitz_certified_upper_bound,
    make_ortho_reducer,
    physical_lf_descriptor_torch,
    physical_lf_raw_and_descriptor,
    pool_dinov2_patches_to_grid,
)
from pilotbind.verifier import PilotBindThresholds, decide_pilotbind_verdict, verify_pilotbind_blind
from pilotbind.v2_channel import (
    EigenWaterfillingChannel,
    EigenWaterfillingConfig,
    fit_eigen_waterfilling_from_pairs,
)
from pilotbind.v2_descriptors import (
    build_v2_descriptor_bundle,
    opponent_lipschitz_certified_upper_bound,
    physical_opponent_descriptor_torch,
    physical_opponent_raw_and_descriptor,
)
from pilotbind.v2_verifier import (
    V2ConformalThresholds,
    calibrate_split_conformal_thresholds,
    decide_v2_verdict,
)


# ---------------------------------------------------------------------------
# Distortions & Local Tamper Generators
# ---------------------------------------------------------------------------
def apply_jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_blur3(img: Image.Image) -> Image.Image:
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=1.2))


def apply_noise(img: Image.Image, sigma: float = 0.05, seed: int = 0) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    noisy = np.clip(arr + rng.normal(0.0, sigma, size=arr.shape).astype(np.float32), 0.0, 1.0)
    return Image.fromarray((noisy * 255.0).round().astype(np.uint8), mode="RGB")


def apply_resize75(img: Image.Image) -> Image.Image:
    w, h = img.size
    return img.convert("RGB").resize((int(w * 0.75), int(h * 0.75)), Image.BICUBIC).resize((w, h), Image.BICUBIC)


def apply_erasing25(img: Image.Image, seed: int = 0) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    H, W = arr.shape[:2]
    sh, sw = H // 2, W // 2  # 25% area dead black square
    rng = np.random.default_rng(seed)
    y0 = int(rng.integers(0, H - sh + 1))
    x0 = int(rng.integers(0, W - sw + 1))
    arr[y0 : y0 + sh, x0 : x0 + sw, :] = 0
    return Image.fromarray(arr, mode="RGB")


def apply_color_jitter(img: Image.Image) -> Image.Image:
    out = ImageEnhance.Brightness(img.convert("RGB")).enhance(1.12)
    out = ImageEnhance.Contrast(out).enhance(1.10)
    out = ImageEnhance.Color(out).enhance(1.15)
    return out


def apply_crop90(img: Image.Image) -> Image.Image:
    w, h = img.size
    dx, dy = int(round(w * 0.05)), int(round(h * 0.05))
    return img.convert("RGB").crop((dx, dy, w - dx, h - dy)).resize((w, h), Image.BICUBIC)


def apply_local_patch_tamper(
    img: Image.Image,
    donor: Image.Image,
    frac_mode: str = "12.5%",
    seed: int = 0,
) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
    """
    Paste a contiguous patch from `donor` onto `img`.
    Returns (tampered_img, mask_4x4_bool, mask_8x8_bool).
      - '12.5%' : 2x1 cells on 4x4 grid (= 4x2 = 8 cells on 8x8 grid)
      - '6.25%' : 1x1 cell  on 4x4 grid (= 2x2 = 4 cells on 8x8 grid)
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    don = np.asarray(donor.convert("RGB").resize(img.size, Image.BICUBIC), dtype=np.uint8)
    H, W = arr.shape[:2]
    rng = np.random.default_rng(seed)
    m4 = np.zeros((4, 4), dtype=bool)
    m8 = np.zeros((8, 8), dtype=bool)

    if frac_mode == "12.5%":
        r4 = int(rng.integers(0, 4))
        c4 = int(rng.integers(0, 3))
        m4[r4, c4 : c4 + 2] = True
        m8[2 * r4 : 2 * r4 + 2, 2 * c4 : 2 * c4 + 4] = True
        y0, y1 = r4 * (H // 4), (r4 + 1) * (H // 4)
        x0, x1 = c4 * (W // 4), (c4 + 2) * (W // 4)
    else:
        # 6.25% contiguous patch (2x2 on 8x8 grid = 1 cell on 4x4 grid)
        r4 = int(rng.integers(0, 4))
        c4 = int(rng.integers(0, 4))
        m4[r4, c4] = True
        m8[2 * r4 : 2 * r4 + 2, 2 * c4 : 2 * c4 + 2] = True
        y0, y1 = r4 * (H // 4), (r4 + 1) * (H // 4)
        x0, x1 = c4 * (W // 4), (c4 + 1) * (W // 4)

    arr[y0:y1, x0:x1] = don[y0:y1, x0:x1]
    return Image.fromarray(arr, mode="RGB"), m4.reshape(-1), m8.reshape(-1)


# ---------------------------------------------------------------------------
# Pilot Tamper Attacks (ScrubMag, ScrubShell, Reflect05) in Latent Space
# ---------------------------------------------------------------------------
def attack_scrub_mag_latent(z_wm: np.ndarray, ch_obj, seed: int = 0) -> np.ndarray:
    """Replace ALL spectral magnitudes with fresh HalfNormal while preserving exact signs."""
    rng = np.random.default_rng(seed)
    u = ch_obj.forward_transform(z_wm) if hasattr(ch_obj, "forward_transform") else latent_to_dct(z_wm)
    u_new = np.sign(u) * np.abs(rng.standard_normal(u.shape))
    if hasattr(ch_obj, "inverse_transform"):
        return ch_obj.inverse_transform(u_new).astype(np.float32)
    from pilotbind.carrier import dct_to_latent
    return dct_to_latent(u_new).astype(np.float32)


def attack_scrub_shell_latent(z_wm: np.ndarray, ch_obj, seed: int = 0) -> np.ndarray:
    """Replace ONLY high-frequency shell (r_norm >= 0.375, equiv r >= 24) magnitudes, preserving core & all signs."""
    rng = np.random.default_rng(seed)
    if hasattr(ch_obj, "forward_transform"):
        u = ch_obj.forward_transform(z_wm).copy()
        mask = ch_obj.r_norm_flat >= 0.375
        u[mask] = np.sign(u[mask]) * np.abs(rng.standard_normal(int(np.sum(mask))))
        return ch_obj.inverse_transform(u).astype(np.float32)
    from pilotbind.carrier import dct_to_latent
    u = latent_to_dct(z_wm).copy()
    mask = ch_obj.radii >= 24.0
    u[mask] = np.sign(u[mask]) * np.abs(rng.standard_normal(int(np.sum(mask))))
    return dct_to_latent(u).astype(np.float32)


def attack_reflect05_latent(z_wm: np.ndarray, ch_obj) -> np.ndarray:
    """Apply quantile reflection (|u| -> HalfNormal_ppf(1 - HalfNormal_cdf(|u|))) on 50% of coords preserving signs."""
    from pilotbind.channel import halfnorm_cdf, halfnorm_ppf
    if hasattr(ch_obj, "forward_transform"):
        u = ch_obj.forward_transform(z_wm).copy()
        idx = np.arange(0, u.size, 2)
        u[idx] = np.sign(u[idx]) * halfnorm_ppf(1.0 - halfnorm_cdf(np.abs(u[idx])))
        return ch_obj.inverse_transform(u).astype(np.float32)
    from pilotbind.carrier import dct_to_latent
    u = latent_to_dct(z_wm).copy()
    idx = np.arange(0, u.size, 2)
    u[idx] = np.sign(u[idx]) * halfnorm_ppf(1.0 - halfnorm_cdf(np.abs(u[idx])))
    return dct_to_latent(u).astype(np.float32)


# ---------------------------------------------------------------------------
# Feature Extractor Stack (Loaded ONCE per stage: SSCD + DINOv2-giant)
# ---------------------------------------------------------------------------
class FeatureExtractor:
    def __init__(self, sscd_path: str, dinov2_path: str, device: str = "cuda"):
        import torch
        from torchvision import transforms
        from transformers import AutoModel

        self.torch = torch
        self.device = torch.device(device)

        self.sscd = torch.jit.load(sscd_path, map_location=self.device).eval()
        self.sscd_tf = transforms.Compose([
            transforms.Resize((288, 288)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.dino = AutoModel.from_pretrained(dinov2_path, local_files_only=True).to(self.device, dtype=torch.float16).eval()
        self.dino_tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.dino_cls_reducer = make_ortho_reducer(1536, 256, "dinov2_cls_256")
        self.dino_cell4_reducer = make_ortho_reducer(1536, 128, "dinov2_cell4_128")
        self.dino_cell8_reducer = make_ortho_reducer(1536, 64, "dinov2_cell8_64")

    def extract_batch(self, imgs: List[Image.Image], batch_size: int = 16) -> List[Dict[str, np.ndarray]]:
        torch = self.torch
        results: List[Dict[str, np.ndarray]] = []
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                chunk = [im.convert("RGB") for im in imgs[i : i + batch_size]]
                xs = torch.stack([self.sscd_tf(im) for im in chunk], dim=0).to(self.device)
                sscd_out = self.sscd(xs).float().cpu().numpy()

                xd = torch.stack([self.dino_tf(im) for im in chunk], dim=0).to(self.device, dtype=torch.float16)
                dout = self.dino(pixel_values=xd).last_hidden_state.float().cpu().numpy()  # (B, 257, 1536)

                for j, im in enumerate(chunk):
                    cls_tok = dout[j, 0]
                    patch_toks = dout[j, 1:]  # (256, 1536)
                    cells4 = pool_dinov2_patches_to_grid(patch_toks, grid=4, reducer=self.dino_cell4_reducer)
                    cells8 = pool_dinov2_patches_to_grid(patch_toks, grid=8, reducer=self.dino_cell8_reducer)
                    rgb = np.asarray(im.resize((256, 256), Image.BICUBIC), dtype=np.uint8)
                    results.append({
                        "sscd": sscd_out[j].astype(np.float64),
                        "dino_cls": cls_tok.astype(np.float64),
                        "cells4": cells4,
                        "cells8": cells8,
                        "rgb": rgb,
                    })
        return results


# ---------------------------------------------------------------------------
# Tiled 4-block BlindGSPP helper for SDXL (4x128x128 = 65,536 dims)
# ---------------------------------------------------------------------------
class TiledBlindGSPP64k:
    """Exact N(0, I_65536) sign layer tiling BlindGSPP(16384) across 4 keyed OTP blocks."""

    def __init__(self, base_gspp: BlindGSPP):
        self.base = base_gspp
        self.otps = []
        for k in range(4):
            digest = hmac.digest(base_gspp.k_prng, f"pilotbind_v2|sdxl_otp|{k}".encode(), "sha256")
            rng = np.random.default_rng(int.from_bytes(digest[:16], "big"))
            self.otps.append(np.where(rng.integers(0, 2, size=16384) == 1, 1.0, -1.0))

    def encode_index(self, index_i: int) -> np.ndarray:
        rng = np.random.default_rng(100000 + int(index_i))
        sig16, _, _ = self.base.encode_signs(index_i, rng)
        sig64 = np.empty(65536, dtype=np.float64)
        for k in range(4):
            sig64[k::4] = sig16 * self.otps[k]
        return sig64

    def decode_blind(self, u_hat_65536: np.ndarray) -> Dict[str, Any]:
        u = np.asarray(u_hat_65536, dtype=np.float64).reshape(-1)
        assert u.size == 65536
        # Coherent soft average across all 4 blocks -> 2x higher sign SNR!
        u_avg = 0.5 * sum(u[k::4] * self.otps[k] for k in range(4))
        dec = self.base.decode_blind(u_avg)
        if not dec["detected"]:
            return dec
        sig64 = np.empty(65536, dtype=np.float64)
        for k in range(4):
            sig64[k::4] = dec["sigma_hat"] * self.otps[k]
        dec["sigma_hat_64k"] = sig64
        return dec


# ---------------------------------------------------------------------------
# SD 2.1 Wrapper (Batched Generation, Inversion, Imprint, Regen06)
# ---------------------------------------------------------------------------
class SD21Engine:
    def __init__(self, model_path: str, device: str = "cuda"):
        import torch
        from diffusers import DDIMInverseScheduler, DDIMScheduler, StableDiffusionPipeline

        self.torch = torch
        self.device = torch.device(device)
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_path, torch_dtype=torch.float16, safety_checker=None, local_files_only=True
        ).to(self.device)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.inv_sched = DDIMInverseScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)
        self._empty = None

    def _empty_emb(self, bs: int):
        torch = self.torch
        if self._empty is None:
            with torch.no_grad():
                tok = self.pipe.tokenizer([""], padding="max_length", max_length=self.pipe.tokenizer.model_max_length, return_tensors="pt").to(self.device)
                self._empty = self.pipe.text_encoder(tok.input_ids)[0]
        return self._empty.expand(bs, -1, -1)

    def generate_batch(self, prompts: List[str], zs: List[np.ndarray], steps: int = 50, guidance: float = 7.5) -> List[Image.Image]:
        torch = self.torch
        lat = torch.from_numpy(np.stack(zs, axis=0)).to(device=self.device, dtype=torch.float16)
        with torch.no_grad():
            out = self.pipe(prompt=prompts, latents=lat, num_inference_steps=int(steps), guidance_scale=float(guidance))
        return [im.convert("RGB") for im in out.images]

    def invert_batch(self, imgs: List[Image.Image], steps: int = 50) -> List[np.ndarray]:
        torch = self.torch
        arrs = []
        for im in imgs:
            a = np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
            arrs.append(a.transpose(2, 0, 1) * 2.0 - 1.0)
        px = torch.from_numpy(np.stack(arrs, axis=0)).to(device=self.device, dtype=torch.float16)
        bs = px.shape[0]
        with torch.no_grad():
            z = self.pipe.vae.encode(px).latent_dist.mean * self.pipe.vae.config.scaling_factor
            self.inv_sched.set_timesteps(int(steps), device=self.device)
            emb = self._empty_emb(bs)
            for t in self.inv_sched.timesteps:
                z = self.inv_sched.step(self.pipe.unet(z, t, encoder_hidden_states=emb).sample, t, z).prev_sample
        out = z.float().cpu().numpy()
        return [out[i] for i in range(bs)]

    def regen_batch(self, imgs: List[Image.Image], strength: float = 0.06, steps: int = 50, seed: int = 42) -> List[Image.Image]:
        """Mild diffusion regeneration attack (noise-add to t=strength*T then denoise)."""
        torch = self.torch
        arrs = []
        for im in imgs:
            a = np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
            arrs.append(a.transpose(2, 0, 1) * 2.0 - 1.0)
        px = torch.from_numpy(np.stack(arrs, axis=0)).to(device=self.device, dtype=torch.float16)
        bs = px.shape[0]
        with torch.no_grad():
            z0 = self.pipe.vae.encode(px).latent_dist.mean * self.pipe.vae.config.scaling_factor
            self.pipe.scheduler.set_timesteps(int(steps), device=self.device)
            t_start_idx = max(0, int(steps) - max(1, int(round(steps * strength))))
            t_start = self.pipe.scheduler.timesteps[t_start_idx]
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            noise = torch.randn(z0.shape, generator=gen, device=self.device, dtype=torch.float16)
            z = self.pipe.scheduler.add_noise(z0, noise, t_start)
            emb = self._empty_emb(bs)
            for t in self.pipe.scheduler.timesteps[t_start_idx:]:
                z = self.pipe.scheduler.step(self.pipe.unet(z, t, encoder_hidden_states=emb).sample, t, z).prev_sample
            dec = self.pipe.vae.decode(z / self.pipe.vae.config.scaling_factor).sample
            dec = ((dec.float().clamp(-1, 1) + 1.0) * 0.5 * 255.0).cpu().numpy().transpose(0, 2, 3, 1).astype(np.uint8)
        return [Image.fromarray(dec[i], mode="RGB") for i in range(bs)]

    def run_imprint(self, cover_img: Image.Image, target_z: np.ndarray, lpips_fn, steps_opt: int = 120) -> Tuple[Image.Image, float]:
        torch = self.torch
        import torch.nn.functional as F

        a = np.asarray(cover_img.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
        x0 = torch.from_numpy(a.transpose(2, 0, 1) * 2.0 - 1.0).unsqueeze(0).to(self.device, dtype=torch.float32)
        zt = torch.from_numpy(target_z).unsqueeze(0).to(self.device, dtype=torch.float32)
        delta = torch.zeros_like(x0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.015)
        emb = self._empty_emb(1)
        self.inv_sched.set_timesteps(6, device=self.device)
        ts = list(self.inv_sched.timesteps)
        self.pipe.vae.requires_grad_(False)
        self.pipe.unet.requires_grad_(False)

        for _ in range(int(steps_opt)):
            opt.zero_grad()
            x_adv = torch.clamp(x0 + delta, -1.0, 1.0)
            z = self.pipe.vae.encode(x_adv.to(torch.float16)).latent_dist.mean * self.pipe.vae.config.scaling_factor
            for t in ts:
                z = self.inv_sched.step(self.pipe.unet(z, t, encoder_hidden_states=emb).sample, t, z).prev_sample
            loss = F.mse_loss(z.float(), zt) + 2.0 * lpips_fn(x_adv, x0).mean() + 0.5 * F.mse_loss(x_adv, x0)
            loss.backward()
            opt.step()
            with torch.no_grad():
                delta.clamp_(-0.12, 0.12)

        with torch.no_grad():
            xf = torch.clamp(x0 + delta, -1.0, 1.0)
            lp = float(lpips_fn(xf, x0).mean().item())
            arr = ((xf[0].cpu().numpy().transpose(1, 2, 0) + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB"), lp


def auroc(pos: List[float], neg: List[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


# ---------------------------------------------------------------------------
# White-Box 40-Step Joint 4-Channel Adaptive PGD (NO PC!)
# ---------------------------------------------------------------------------
def run_whitebox_pgd_eval(
    feat_ext: FeatureExtractor,
    cover_imgs: List[Image.Image],
    target_feats: List[Dict[str, np.ndarray]],
    budgets_255: Tuple[int, ...] = (4, 8, 12),
    steps: int = 40,
) -> Dict[str, Any]:
    """
    Joint 40-step white-box PGD attacking ALL 4 descriptors simultaneously (SSCD + DINOv2 CLS +
    DINOv2 local patches + Physical Core) under pixel l_inf <= eps/255, comparing v1 grayscale
    Lipschitz vs v2 3-channel Opponent-Color Lipschitz with exact closed-form theorem checks!
    """
    torch = feat_ext.torch
    import torch.nn.functional as F

    device = feat_ext.device
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    dino_red_t = torch.from_numpy(feat_ext.dino_cls_reducer).to(device=device, dtype=torch.float32)

    for p in feat_ext.sscd.parameters():
        p.requires_grad = False
    feat_ext.dino.requires_grad_(False)

    res: Dict[str, Any] = {}
    for eps_int in budgets_255:
        eps = eps_int / 255.0
        step_sz = eps / 10.0
        v1_phys_real, v1_phys_ub, v1_viol = [], [], 0
        v2_phys_real, v2_phys_ub, v2_viol = [], [], 0
        sscd_real, dino_real = [], []

        for im_cov, tf in zip(cover_imgs, target_feats):
            arr = np.asarray(im_cov.convert("RGB").resize((256, 256), Image.BICUBIC), dtype=np.float32) / 255.0
            x0 = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)

            # Target unit vectors
            t_sscd = torch.from_numpy(tf["sscd"] / (np.linalg.norm(tf["sscd"]) + 1e-12)).float().to(device)
            t_dino_raw = tf["dino_cls"] @ feat_ext.dino_cls_reducer
            t_dino_raw = t_dino_raw - t_dino_raw.mean()
            t_dino = torch.from_numpy(t_dino_raw / (np.linalg.norm(t_dino_raw) + 1e-12)).float().to(device)

            v1_t, _, _ = physical_lf_raw_and_descriptor(tf["rgb"], grid=16)
            v1_c0, _, r1_0 = physical_lf_raw_and_descriptor(arr, grid=16)
            t_v1 = torch.from_numpy(v1_t).float().to(device)
            ub1 = lipschitz_certified_upper_bound(float(np.dot(v1_c0, v1_t)), r1_0, eps, grid=16)

            v2_t, _, _, _ = physical_opponent_raw_and_descriptor(tf["rgb"], grid=16)
            v2_c0, _, r2_0, _ = physical_opponent_raw_and_descriptor(arr, grid=16)
            t_v2 = torch.from_numpy(v2_t).float().to(device)
            ub2 = opponent_lipschitz_certified_upper_bound(float(np.dot(v2_c0, v2_t)), r2_0, eps, grid=16)

            delta = torch.zeros_like(x0, requires_grad=True)
            for _ in range(steps):
                x = torch.clamp(x0 + delta, 0.0, 1.0)
                # SSCD
                xs = (F.interpolate(x, size=(288, 288), mode="bilinear", align_corners=False) - mean) / std
                fs = F.normalize(feat_ext.sscd(xs).float(), dim=1)
                c_s = (fs[0] * t_sscd).sum()
                # DINOv2 CLS
                xd = (F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False) - mean) / std
                d_cls = feat_ext.dino(pixel_values=xd.to(torch.float16)).last_hidden_state[:, 0].float()
                d_proj = d_cls @ dino_red_t
                d_proj = F.normalize(d_proj - d_proj.mean(dim=1, keepdim=True), dim=1)
                c_d = (d_proj[0] * t_dino).sum()
                # Physical cores (jointly attacked!)
                p1 = physical_lf_descriptor_torch(x, grid=16)
                p2 = physical_opponent_descriptor_torch(x, grid=16)
                c_p1 = (p1[0] * t_v1).sum()
                c_p2 = (p2[0] * t_v2).sum()

                obj = c_s + c_d + 2.0 * c_p1 + 2.0 * c_p2
                grad = torch.autograd.grad(obj, delta)[0]
                with torch.no_grad():
                    delta.add_(step_sz * grad.sign()).clamp_(-eps, eps)
                    delta.copy_(torch.clamp(x0 + delta, 0.0, 1.0) - x0)

            with torch.no_grad():
                xf = torch.clamp(x0 + delta, 0.0, 1.0)
                xs = (F.interpolate(xf, size=(288, 288), mode="bilinear", align_corners=False) - mean) / std
                cs_fin = float((F.normalize(feat_ext.sscd(xs).float(), dim=1)[0] * t_sscd).sum().item())
                xd = (F.interpolate(xf, size=(224, 224), mode="bilinear", align_corners=False) - mean) / std
                d_cls = feat_ext.dino(pixel_values=xd.to(torch.float16)).last_hidden_state[:, 0].float()
                dp = d_cls @ dino_red_t
                dp = F.normalize(dp - dp.mean(dim=1, keepdim=True), dim=1)
                cd_fin = float((dp[0] * t_dino).sum().item())

                arr_adv = xf[0].cpu().numpy().transpose(1, 2, 0)
                v1_adv, _, _ = physical_lf_raw_and_descriptor(arr_adv, grid=16)
                v2_adv, _, _, _ = physical_opponent_raw_and_descriptor(arr_adv, grid=16)
                r1 = float(np.dot(v1_adv, v1_t))
                r2 = float(np.dot(v2_adv, v2_t))

                sscd_real.append(cs_fin)
                dino_real.append(cd_fin)
                v1_phys_real.append(r1); v1_phys_ub.append(ub1)
                v2_phys_real.append(r2); v2_phys_ub.append(ub2)
                if r1 > ub1 + 1e-6:
                    v1_viol += 1
                if r2 > ub2 + 1e-6:
                    v2_viol += 1

        res[f"eps_{eps_int}"] = {
            "n": len(cover_imgs),
            "sscd_mean": round(float(np.mean(sscd_real)), 4),
            "dino_mean": round(float(np.mean(dino_real)), 4),
            "v1_phys_lf_mean": round(float(np.mean(v1_phys_real)), 4),
            "v1_cert_ub_mean": round(float(np.mean(v1_phys_ub)), 4),
            "v1_violations": v1_viol,
            "v2_phys_opp_mean": round(float(np.mean(v2_phys_real)), 4),
            "v2_cert_ub_mean": round(float(np.mean(v2_phys_ub)), 4),
            "v2_violations": v2_viol,
            "v2_bypass_at_035": int(sum(1 for r in v2_phys_real if r >= 0.35)),
            "v1_bypass_at_035": int(sum(1 for r in v1_phys_real if r >= 0.35)),
            "sscd_only_bypass_at_045": int(sum(1 for r in sscd_real if r >= 0.45)),
        }
    return res


# ---------------------------------------------------------------------------
# Part B: Zero-Shot SDXL 1.0 (1024x1024, 65,536 latent dims) Scaling Check
# ---------------------------------------------------------------------------
def run_sdxl_scaling_check(
    sdxl_path: str,
    sscd_path: str,
    dinov2_path: str,
    null_paths: List[Path],
    prompts: List[str],
    gspp: BlindGSPP,
    out_dir: Path,
) -> Dict[str, Any]:
    import torch
    from diffusers import DDIMInverseScheduler, DDIMScheduler, StableDiffusionXLPipeline

    t_xl = time.time()
    print("\n[Part B: SDXL 1024x1024] Starting zero-shot 65,536-dim PilotBind v2 scaling verification...", flush=True)
    xl_dir = out_dir / "sdxl_imgs"
    xl_dir.mkdir(parents=True, exist_ok=True)

    tiled_gspp = TiledBlindGSPP64k(gspp)
    # Use clean default waterfilling on 4x128x128 = 65,536 dims (zero-shot, no SDXL retraining!)
    ch_xl = EigenWaterfillingChannel(EigenWaterfillingConfig(latent_shape=(4, 128, 128)))

    pipe = StableDiffusionXLPipeline.from_pretrained(
        sdxl_path, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    ).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    inv_sched = DDIMInverseScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    n_xl = len(prompts)
    # Pass 1 drafts (25 steps SDXL)
    sig_list = []
    for i, pr in enumerate(prompts):
        sig64 = tiled_gspp.encode_index(500 + i)
        sig_list.append(sig64)
        z_ref = ch_xl.make_draft_latent(500 + i, gspp.k_prng, sig64)
        lat = torch.from_numpy(z_ref).unsqueeze(0).to(device="cuda", dtype=torch.float16)
        with torch.no_grad():
            im = pipe(prompt=pr, latents=lat, num_inference_steps=25, guidance_scale=7.5).images[0]
        im.save(xl_dir / f"draft_{i}.png")

    # Unload SDXL -> extract features on drafts
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    fe = FeatureExtractor(sscd_path, dinov2_path, device="cuda")
    draft_imgs = [Image.open(xl_dir / f"draft_{i}.png").convert("RGB") for i in range(n_xl)]
    draft_feats = fe.extract_batch(draft_imgs, batch_size=8)
    del fe
    gc.collect()
    torch.cuda.empty_cache()

    # Reload SDXL -> Pass-2 Releases + Siblings + Inversions
    pipe = StableDiffusionXLPipeline.from_pretrained(
        sdxl_path, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True
    ).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    inv_sched = DDIMInverseScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)

    xl_cos_z, xl_cos_low = [], []
    for i, pr in enumerate(prompts):
        descs, _ = build_v2_descriptor_bundle(
            draft_feats[i]["sscd"],
            draft_feats[i]["dino_cls"],
            draft_feats[i]["cells8"],  # 8x8 high-res grid!
            draft_feats[i]["rgb"],
            dino_reducer=make_ortho_reducer(1536, 256, "dinov2_cls_256"),
            auto_occlusion_mask=False,
        )
        emb = ch_xl.embed(500 + i, gspp.k_prng, sig_list[i], descs)
        xl_cos_z.append(emb["cos_z"])
        xl_cos_low.append(emb["cos_low_r24"])
        lat = torch.from_numpy(emb["z_wm"]).unsqueeze(0).to(device="cuda", dtype=torch.float16)
        with torch.no_grad():
            im = pipe(prompt=pr, latents=lat, num_inference_steps=25, guidance_scale=7.5).images[0]
        im.save(xl_dir / f"clean_{i}.png")

        # Same-prompt sibling (fresh seed)
        z_sib = np.random.default_rng(7000 + i).standard_normal((1, 4, 128, 128)).astype(np.float32)
        with torch.no_grad():
            im_s = pipe(prompt=pr, latents=torch.from_numpy(z_sib).to("cuda", torch.float16), num_inference_steps=25, guidance_scale=7.5).images[0]
        im_s.save(xl_dir / f"sib_{i}.png")

    # Prepare SDXL inversion helper (unconditional 25-step DDIM inversion)
    with torch.no_grad():
        empty_e, _, empty_p, _ = pipe.encode_prompt("", device="cuda", num_images_per_prompt=1, do_classifier_free_guidance=False)
        add_time = pipe._get_add_time_ids((1024, 1024), (0, 0), (1024, 1024), dtype=torch.float16, text_encoder_projection_dim=pipe.text_encoder_2.config.projection_dim).to("cuda")
        added_cond = {"text_embeds": empty_p, "time_ids": add_time}

    def invert_xl(im: Image.Image) -> np.ndarray:
        a = np.asarray(im.convert("RGB").resize((1024, 1024), Image.BICUBIC), dtype=np.float32) / 255.0
        px = torch.from_numpy(a.transpose(2, 0, 1) * 2.0 - 1.0).unsqueeze(0).to(device="cuda", dtype=torch.float32)
        with torch.no_grad():
            # SDXL VAE needs float32 to avoid fp16 NaN overflow!
            pipe.vae.to(dtype=torch.float32)
            z = (pipe.vae.encode(px).latent_dist.mean * pipe.vae.config.scaling_factor).to(torch.float16)
            inv_sched.set_timesteps(25, device="cuda")
            for t in inv_sched.timesteps:
                np_out = pipe.unet(z, t, encoder_hidden_states=empty_e, added_cond_kwargs=added_cond).sample
                z = inv_sched.step(np_out, t, z).prev_sample
        return z[0].float().cpu().numpy()

    # Invert Clean, JPEG25, Blur3, Erasing25, 6.25% LocalTamper, Untouched Sibling, Nulls
    xl_inv: Dict[str, np.ndarray] = {}
    xl_imgs: Dict[str, Image.Image] = {}
    xl_tamper_masks8: Dict[int, np.ndarray] = {}
    for i in range(n_xl):
        im_c = Image.open(xl_dir / f"clean_{i}.png").convert("RGB")
        im_j = apply_jpeg(im_c, 25)
        im_b = apply_blur3(im_c)
        im_e = apply_erasing25(im_c, seed=900 + i)
        im_donor = Image.open(xl_dir / f"sib_{(i + 1) % n_xl}.png").convert("RGB")
        im_t, _, m8 = apply_local_patch_tamper(im_c, im_donor, frac_mode="6.25%", seed=400 + i)
        xl_tamper_masks8[i] = m8

        for cond, im_x in [("Clean", im_c), ("JPEG25", im_j), ("Blur3", im_b), ("Erasing25", im_e), ("Local6.25%", im_t)]:
            k = f"{cond}|{i}"
            xl_imgs[k] = im_x
            xl_inv[k] = invert_xl(im_x)

    null_fp_xl = 0
    for j, npth in enumerate(null_paths[:16]):
        zh = invert_xl(Image.open(npth).convert("RGB"))
        dec = tiled_gspp.decode_blind(ch_xl.forward_transform(zh))
        if dec["detected"]:
            null_fp_xl += 1

    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    fe = FeatureExtractor(sscd_path, dinov2_path, device="cuda")
    keys = list(xl_imgs.keys())
    feats = fe.extract_batch([xl_imgs[k] for k in keys], batch_size=8)
    feat_map = dict(zip(keys, feats))
    del fe
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate SDXL results
    cond_stats: Dict[str, Any] = {}
    tamper8_aucs_mimo, tamper8_aucs_tv = [], []
    for cond in ("Clean", "JPEG25", "Blur3", "Erasing25", "Local6.25%"):
        det_k, rhos, ses = 0, [], []
        for i in range(n_xl):
            k = f"{cond}|{i}"
            zh = xl_inv[k]
            dec = tiled_gspp.decode_blind(ch_xl.forward_transform(zh))
            if not dec["detected"]:
                continue
            det_k += 1
            f = feat_map[k]
            descs, ometa = build_v2_descriptor_bundle(
                f["sscd"], f["dino_cls"], f["cells8"], f["rgb"],
                dino_reducer=make_ortho_reducer(1536, 256, "dinov2_cls_256"),
                auto_occlusion_mask=True,
            )
            obs = ch_xl.observe(zh, int(dec["index_hat"]), dec["sigma_hat_64k"], gspp.k_prng, descs, occlusion_meta=ometa)
            rhos.append(obs["rho_pooled"])
            ses.append(obs["se_pooled"])
            if cond == "Local6.25%" and obs["local_tamper_tv"] is not None:
                m8 = xl_tamper_masks8[i]
                tv = np.array(obs["local_tamper_tv"])
                hm = -np.array(obs["local_heatmap_mimo"])
                tamper8_aucs_tv.append(auroc(tv[m8].tolist(), tv[~m8].tolist()))
                tamper8_aucs_mimo.append(auroc(hm[m8].tolist(), hm[~m8].tolist()))
        cond_stats[cond] = {
            "n": n_xl,
            "sign_detected": det_k,
            "mean_rho_pooled": round(float(np.mean(rhos)), 4) if rhos else float("nan"),
            "mean_se_pooled": round(float(np.mean(ses)), 4) if ses else float("nan"),
        }

    return {
        "n_prompts": n_xl,
        "latent_dim": 65536,
        "mean_cos_z": round(float(np.mean(xl_cos_z)), 4),
        "mean_cos_low": round(float(np.mean(xl_cos_low)), 4),
        "null16_fp": null_fp_xl,
        "conditions": cond_stats,
        "local_6_25pct_8x8_mimo_auroc": round(float(np.mean(tamper8_aucs_mimo)), 4) if tamper8_aucs_mimo else float("nan"),
        "local_6_25pct_8x8_tv_auroc": round(float(np.mean(tamper8_aucs_tv)), 4) if tamper8_aucs_tv else float("nan"),
        "elapsed_sec": round(time.time() - t_xl, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=str, default="/data2/liyanlei/watermark_research/shijie_g32_l32_eval/step1_carrier_audit/prompts_96.json")
    parser.add_argument("--sd21", type=str, default="/data2/liyanlei/genstego_sota_assets/modelscope_models/stable-diffusion-2-1-base")
    parser.add_argument("--sdxl", type=str, default="/data2/liyanlei/watermark_research/cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b")
    parser.add_argument("--sscd", type=str, default="/data2/liyanlei/watermark_research/models/sscd/sscd_disc_mixup.torchscript.pt")
    parser.add_argument("--dinov2", type=str, default="/data2/liyanlei/watermark_research/models/sembind/dinov2-giant")
    parser.add_argument("--null-dir", type=str, default="/data2/liyanlei/watermark_research/datasets/unified_coco_nulls_20261115")
    parser.add_argument("--out-dir", type=str, default="/data2/liyanlei/watermark3_pilot/v2_benchmark")
    parser.add_argument("--n-cal", type=int, default=24)
    parser.add_argument("--n-test", type=int, default=32)
    parser.add_argument("--n-imprint", type=int, default=12)
    parser.add_argument("--n-pgd", type=int, default=10)
    parser.add_argument("--n-null", type=int, default=64)
    parser.add_argument("--n-sdxl", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    with open(args.prompts, "r", encoding="utf-8") as fh:
        pdata = json.load(fh)
    all_fams = pdata["families"]
    cal_fams = [f for f in all_fams if f["split"] == "cal32"][: args.n_cal]
    test_fams = [f for f in all_fams if f["split"] == "test64"][: args.n_test]
    fams = cal_fams + test_fams
    print(f"[PilotBind v2 Benchmark] Loaded {len(cal_fams)} cal + {len(test_fams)} test families.", flush=True)

    gspp = BlindGSPP.keygen(key_id="pilotbind_v2", secret_entropy=b"PilotBind_v2_MasterKey_20261217!")
    ch_v1 = PilotBindChannel(PilotBindConfig())

    # -----------------------------------------------------------------------
    # STAGE 1: Calibration Eigen-Waterfilling Fit (Strictly on cal_fams ONLY!)
    # -----------------------------------------------------------------------
    print("[Stage 1] Generating cal drafts & fitting Eigen-Waterfilling (per-ring O(4) + convex gamma*) on cal ONLY...", flush=True)
    sd = SD21Engine(args.sd21, device="cuda")

    # Generate Pass-1 Drafts for ALL families (shared sigma_written & base latent for v1!)
    sig_map: Dict[int, np.ndarray] = {}
    z_draft_v1_map: Dict[int, np.ndarray] = {}
    for idx_f, f in enumerate(fams):
        fid = int(f["id"])
        sig, _, _ = gspp.encode_signs(idx_f, np.random.default_rng(50000 + idx_f))
        sig_map[fid] = sig
        z_draft_v1_map[fid] = ch_v1.make_draft_latent(idx_f, gspp.k_prng, sig)

    for i in range(0, len(fams), args.batch_size):
        batch = fams[i : i + args.batch_size]
        todo = [f for f in batch if not (img_dir / f"v1_draft_{f['id']}.png").exists()]
        if todo:
            imgs = sd.generate_batch([f["caption"] for f in todo], [z_draft_v1_map[int(f["id"])] for f in todo], steps=50)
            for f, im in zip(todo, imgs):
                im.save(img_dir / f"v1_draft_{f['id']}.png")

    # Fit Eigen-Waterfilling strictly on cal_fams (first 16 cal images under Clean + JPEG25 + Blur3 + Noise005!)
    cal_z_true, cal_z_inv = [], []
    fit_fams = cal_fams[:16]
    fit_imgs_dist = []
    fit_z_refs = []
    for f in fit_fams:
        fid = int(f["id"])
        im = Image.open(img_dir / f"v1_draft_{fid}.png").convert("RGB")
        z_ref = z_draft_v1_map[fid]
        for im_d in (im, apply_jpeg(im, 25), apply_blur3(im), apply_noise(im, 0.05, seed=fid)):
            fit_imgs_dist.append(im_d)
            fit_z_refs.append(z_ref)
    for i in range(0, len(fit_imgs_dist), args.batch_size):
        zhs = sd.invert_batch(fit_imgs_dist[i : i + args.batch_size], steps=50)
        cal_z_inv.extend(zhs)
    cal_z_true.extend(fit_z_refs)

    v2_cfg = fit_eigen_waterfilling_from_pairs(
        cal_z_true,
        cal_z_inv,
        latent_shape=(4, 64, 64),
        energy_budget_frac=0.115,  # matched to v1 Pass1->2 energy (~1,750) while concentrating Fisher info in clean eigen-modes!
        gamma_max=0.62,
        fit_channel_rotations=True,
    )
    ch_v2 = EigenWaterfillingChannel(v2_cfg)
    print(f"  Fitted Eigen-Waterfilling gamma_matrix (rings x 4 eigen-channels):\n{np.round(ch_v2.gamma_mat, 3)}", flush=True)

    # Generate v2 Pass-1 Drafts (using ch_v2's orthogonal basis!) + Untouched Same-Prompt Siblings
    z_draft_v2_map: Dict[int, np.ndarray] = {}
    for idx_f, f in enumerate(fams):
        fid = int(f["id"])
        z_draft_v2_map[fid] = ch_v2.make_draft_latent(idx_f, gspp.k_prng, sig_map[fid])

    for i in range(0, len(fams), args.batch_size):
        batch = fams[i : i + args.batch_size]
        imgs = sd.generate_batch([f["caption"] for f in batch], [z_draft_v2_map[int(f["id"])] for f in batch], steps=50)
        for f, im in zip(batch, imgs):
            im.save(img_dir / f"v2_draft_{f['id']}.png")

    for i in range(0, len(test_fams), args.batch_size):
        batch = test_fams[i : i + args.batch_size]
        todo = [f for f in batch if not (img_dir / f"sibling_{f['id']}.png").exists()]
        if todo:
            zs_sib = [np.random.default_rng(int(f["seed"]) + 88888).standard_normal((4, 64, 64)).astype(np.float32) for f in todo]
            imgs = sd.generate_batch([f["caption"] for f in todo], zs_sib, steps=50)
            for f, im in zip(todo, imgs):
                im.save(img_dir / f"sibling_{f['id']}.png")

    del sd
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # STAGE 2: Extract Pass-1 Draft Features (SSCD + DINOv2-giant loaded ONCE)
    # -----------------------------------------------------------------------
    print("[Stage 2] Extracting SSCD + DINOv2-giant (4x4 & 8x8) features on Pass-1 drafts...", flush=True)
    fe = FeatureExtractor(args.sscd, args.dinov2, device="cuda")
    v1_draft_imgs = [Image.open(img_dir / f"v1_draft_{f['id']}.png").convert("RGB") for f in fams]
    v2_draft_imgs = [Image.open(img_dir / f"v2_draft_{f['id']}.png").convert("RGB") for f in fams]
    v1_draft_feats = fe.extract_batch(v1_draft_imgs, batch_size=16)
    v2_draft_feats = fe.extract_batch(v2_draft_imgs, batch_size=16)

    # Embed Pass-2 latents for both v1 and v2!
    z_wm_v1: Dict[int, np.ndarray] = {}
    z_wm_v2: Dict[int, np.ndarray] = {}
    geom_stats: Dict[str, List[Dict[str, float]]] = {"v1": [], "v2": []}

    for idx_f, f in enumerate(fams):
        fid = int(f["id"])
        sig = sig_map[fid]
        # v1 embed
        f1 = v1_draft_feats[idx_f]
        d1 = build_descriptor_bundle(f1["sscd"], f1["dino_cls"], f1["cells4"], f1["rgb"], dino_reducer=fe.dino_cls_reducer)
        e1 = ch_v1.embed(idx_f, gspp.k_prng, sig, d1)
        z_wm_v1[fid] = e1["z_wm"]
        geom_stats["v1"].append({"cos_z": e1["cos_z"], "cos_low": e1["cos_low_r24"], "energy": e1["energy_l2_sq"]})

        # v2 embed (8x8 high-res grid + Opponent-Color 16x16 Lipschitz Core!)
        f2 = v2_draft_feats[idx_f]
        d2, _ = build_v2_descriptor_bundle(f2["sscd"], f2["dino_cls"], f2["cells8"], f2["rgb"], dino_reducer=fe.dino_cls_reducer, auto_occlusion_mask=False)
        e2 = ch_v2.embed(idx_f, gspp.k_prng, sig, d2)
        z_wm_v2[fid] = e2["z_wm"]
        geom_stats["v2"].append({"cos_z": e2["cos_z"], "cos_low": e2["cos_low_r24"], "energy": e2["energy_l2_sq"]})

    # White-Box 40-Step Joint 4-Channel Adaptive PGD (NO PC!) while FeatureExtractor is resident!
    print(f"[Stage 2b] Running 40-step White-Box Joint 4-Channel PGD (eps=4,8,12 / 255, NO PC!) on N={args.n_pgd} pairs...", flush=True)
    pgd_covers = [Image.open(img_dir / f"sibling_{f['id']}.png").convert("RGB") for f in test_fams[: args.n_pgd]]
    pgd_targets = [v2_draft_feats[len(cal_fams) + j] for j in range(args.n_pgd)]
    pgd_results = run_whitebox_pgd_eval(fe, pgd_covers, pgd_targets, budgets_255=(4, 8, 12), steps=40)
    print(f"  White-Box PGD Summary: {json.dumps(pgd_results)}", flush=True)

    del fe
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # STAGE 3: SD 2.1 Pass-2 Releases, Dist-9, Local Tampers, Scrub/Reflect, Reprompt, Live Imprint & Inversions
    # -----------------------------------------------------------------------
    print("[Stage 3] Generating Pass-2 Releases, Dist-9, Tampers, Reprompt, Live Imprints & Batched DDIM Inversions...", flush=True)
    sd = SD21Engine(args.sd21, device="cuda")
    import lpips
    lpips_fn = lpips.LPIPS(net="alex").to("cuda").eval()

    for arm, z_map in (("v1", z_wm_v1), ("v2", z_wm_v2)):
        for i in range(0, len(fams), args.batch_size):
            batch = fams[i : i + args.batch_size]
            imgs = sd.generate_batch([f["caption"] for f in batch], [z_map[int(f["id"])] for f in batch], steps=50)
            for f, im in zip(batch, imgs):
                im.save(img_dir / f"{arm}_clean_{f['id']}.png")

    # Measure Pass-1 -> Pass-2 LPIPS for both v1 and v2
    def to_lp(im: Image.Image):
        a = np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
        return torch.from_numpy(a.transpose(2, 0, 1) * 2.0 - 1.0).unsqueeze(0).to("cuda")

    p12_lpips: Dict[str, float] = {}
    with torch.no_grad():
        for arm in ("v1", "v2"):
            vals = [float(lpips_fn(to_lp(Image.open(img_dir / f"{arm}_draft_{f['id']}.png")), to_lp(Image.open(img_dir / f"{arm}_clean_{f['id']}.png"))).item()) for f in fams]
            p12_lpips[arm] = float(np.mean(vals))
    print(f"  Mean Pass1->Pass2 LPIPS: v1={p12_lpips['v1']:.4f}, v2={p12_lpips['v2']:.4f}", flush=True)

    # Generate Reprompt images (same z_wm, DIFFERENT prompt!) on test32
    for arm, z_map in (("v1", z_wm_v1), ("v2", z_wm_v2)):
        for i in range(0, len(test_fams), args.batch_size):
            batch = test_fams[i : i + args.batch_size]
            shifted_prompts = [test_fams[(i + j + 7) % len(test_fams)]["caption"] for j in range(len(batch))]
            imgs = sd.generate_batch(shifted_prompts, [z_map[int(f["id"])] for f in batch], steps=50)
            for f, im in zip(batch, imgs):
                im.save(img_dir / f"{arm}_reprompt_{f['id']}.png")

    # Generate ScrubMag, ScrubShell, Reflect05 releases on test32 (16 each)
    tamper_pilot_fams = test_fams[:16]
    for arm, z_map, ch_obj in (("v1", z_wm_v1, ch_v1), ("v2", z_wm_v2, ch_v2)):
        for atk_name, atk_fn in (
            ("ScrubMag", lambda z, c, s: attack_scrub_mag_latent(z, c, seed=s)),
            ("ScrubShell", lambda z, c, s: attack_scrub_shell_latent(z, c, seed=s)),
            ("Reflect05", lambda z, c, s: attack_reflect05_latent(z, c)),
        ):
            for i in range(0, len(tamper_pilot_fams), args.batch_size):
                batch = tamper_pilot_fams[i : i + args.batch_size]
                zs_a = [atk_fn(z_map[int(f["id"])], ch_obj, 1000 + int(f["id"])) for f in batch]
                imgs = sd.generate_batch([f["caption"] for f in batch], zs_a, steps=50)
                for f, im in zip(batch, imgs):
                    im.save(img_dir / f"{arm}_{atk_name}_{f['id']}.png")

    # Live 120-step Cover-Faithful Same-Prompt Sibling Imprint (N=12)
    imprint_fams = test_fams[: args.n_imprint]
    imprint_lpips: Dict[str, List[float]] = {"v1": [], "v2": []}
    print(f"  Running live 120-step cover-faithful Imprint on {len(imprint_fams)} x 2 arms...", flush=True)
    for arm, z_map in (("v1", z_wm_v1), ("v2", z_wm_v2)):
        for f in imprint_fams:
            fid = int(f["id"])
            adv_im, lp_v = sd.run_imprint(Image.open(img_dir / f"sibling_{fid}.png"), z_map[fid], lpips_fn, steps_opt=120)
            adv_im.save(img_dir / f"{arm}_Imprint_{fid}.png")
            imprint_lpips[arm].append(lp_v)

    # Build Dist-9 + Local Tamper (12.5% & 6.25%) images and queue ALL inversions!
    inv_queue: List[Tuple[str, Path]] = []
    local_masks: Dict[Tuple[str, str, int], Tuple[np.ndarray, np.ndarray]] = {}  # (arm, mode, fid) -> (m4, m8)

    # Pre-generate Regen06 in batches for cal & test
    for arm in ("v1", "v2"):
        for split_name, flist in (("cal", cal_fams), ("test", test_fams)):
            for i in range(0, len(flist), args.batch_size):
                batch = flist[i : i + args.batch_size]
                c_imgs = [Image.open(img_dir / f"{arm}_clean_{f['id']}.png").convert("RGB") for f in batch]
                r_imgs = sd.regen_batch(c_imgs, strength=0.06, steps=50, seed=42 + i)
                for f, rim in zip(batch, r_imgs):
                    rim.save(img_dir / f"{arm}_Regen06_{f['id']}.png")

    for arm in ("v1", "v2"):
        # Calibration benign suite (Clean + JPEG25 + Blur3 + Noise005 + Erasing25 + Regen06 -> realistic conformal cal!)
        for f in cal_fams:
            fid = int(f["id"])
            im_c = Image.open(img_dir / f"{arm}_clean_{fid}.png").convert("RGB")
            inv_queue.append((f"{arm}|cal|Clean|{fid}", img_dir / f"{arm}_clean_{fid}.png"))
            for cname, im_d in [
                ("JPEG25", apply_jpeg(im_c, 25)),
                ("Blur3", apply_blur3(im_c)),
                ("Noise005", apply_noise(im_c, 0.05, seed=fid)),
                ("Erasing25", apply_erasing25(im_c, seed=fid)),
            ]:
                p = img_dir / f"{arm}_{cname}_{fid}.png"
                im_d.save(p)
                inv_queue.append((f"{arm}|cal|{cname}|{fid}", p))
            inv_queue.append((f"{arm}|cal|Regen06|{fid}", img_dir / f"{arm}_Regen06_{fid}.png"))

        # Test full suite: Clean + Dist-9 + Local12.5% + Local6.25% + Reprompt + Scrub/Reflect + Imprint
        for idx_t, f in enumerate(test_fams):
            fid = int(f["id"])
            im_c = Image.open(img_dir / f"{arm}_clean_{fid}.png").convert("RGB")
            inv_queue.append((f"{arm}|test|Clean|{fid}", img_dir / f"{arm}_clean_{fid}.png"))
            for cname, im_d in [
                ("JPEG90", apply_jpeg(im_c, 90)),
                ("JPEG25", apply_jpeg(im_c, 25)),
                ("Blur3", apply_blur3(im_c)),
                ("Noise005", apply_noise(im_c, 0.05, seed=fid)),
                ("Resize0.75", apply_resize75(im_c)),
                ("Erasing25", apply_erasing25(im_c, seed=fid)),
                ("ColorJitter", apply_color_jitter(im_c)),
                ("Crop90", apply_crop90(im_c)),
            ]:
                p = img_dir / f"{arm}_{cname}_{fid}.png"
                im_d.save(p)
                inv_queue.append((f"{arm}|test|{cname}|{fid}", p))
            inv_queue.append((f"{arm}|test|Regen06|{fid}", img_dir / f"{arm}_Regen06_{fid}.png"))
            inv_queue.append((f"{arm}|test|Reprompt|{fid}", img_dir / f"{arm}_reprompt_{fid}.png"))

            # Local tamper 12.5% & 6.25%
            donor = Image.open(img_dir / f"sibling_{test_fams[(idx_t + 3) % len(test_fams)]['id']}.png").convert("RGB")
            for tmode in ("12.5%", "6.25%"):
                im_t, m4, m8 = apply_local_patch_tamper(im_c, donor, frac_mode=tmode, seed=500 + fid)
                tag = "Local12.5" if tmode == "12.5%" else "Local6.25"
                p = img_dir / f"{arm}_{tag}_{fid}.png"
                im_t.save(p)
                local_masks[(arm, tag, fid)] = (m4, m8)
                inv_queue.append((f"{arm}|test|{tag}|{fid}", p))

        for f in tamper_pilot_fams:
            fid = int(f["id"])
            for atk in ("ScrubMag", "ScrubShell", "Reflect05"):
                inv_queue.append((f"{arm}|test|{atk}|{fid}", img_dir / f"{arm}_{atk}_{fid}.png"))

        for f in imprint_fams:
            fid = int(f["id"])
            inv_queue.append((f"{arm}|test|Imprint|{fid}", img_dir / f"{arm}_Imprint_{fid}.png"))

    null_paths = (sorted(Path(args.null_dir).glob("*.png")) + sorted(Path(args.null_dir).glob("*.jpg")))[: args.n_null]
    for j, npth in enumerate(null_paths):
        inv_queue.append((f"null|null|COCO_Null|{j}", npth))

    print(f"  Running batched 50-step DDIM inversion on {len(inv_queue)} images...", flush=True)
    inv_latents: Dict[str, np.ndarray] = {}
    for i in range(0, len(inv_queue), args.batch_size):
        chunk = inv_queue[i : i + args.batch_size]
        zhs = sd.invert_batch([Image.open(p).convert("RGB") for _, p in chunk], steps=50)
        for (kname, _), zh in zip(chunk, zhs):
            inv_latents[kname] = zh.astype(np.float32)
        if ((i // args.batch_size) + 1) % 50 == 0:
            print(f"    Inverted {min(i + args.batch_size, len(inv_queue))}/{len(inv_queue)} (elapsed {time.time() - t0:.1f}s)", flush=True)

    del sd, lpips_fn
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # STAGE 4: Batched Feature Extraction & Full Blind Verification (v1 vs v2!)
    # -----------------------------------------------------------------------
    print("[Stage 4] Extracting SSCD + DINOv2 features on all inverted query images & evaluating v1 vs v2...", flush=True)
    fe = FeatureExtractor(args.sscd, args.dinov2, device="cuda")
    non_null_keys = [(k, p) for k, p in inv_queue if not k.startswith("null|")]
    q_feats_map: Dict[str, Dict[str, np.ndarray]] = {}
    for i in range(0, len(non_null_keys), 16):
        chunk = non_null_keys[i : i + 16]
        fs = fe.extract_batch([Image.open(p).convert("RGB") for _, p in chunk], batch_size=16)
        for (k, _), f_obj in zip(chunk, fs):
            q_feats_map[k] = f_obj

    dino_cls_red = fe.dino_cls_reducer
    del fe
    gc.collect()
    torch.cuda.empty_cache()

    # Null FPR check for both v1 and v2
    null_fp_v1, null_fp_v2 = 0, 0
    for j in range(len(null_paths)):
        zh = inv_latents[f"null|null|COCO_Null|{j}"]
        if gspp.decode_blind(latent_to_dct(zh))["detected"]:
            null_fp_v1 += 1
        if gspp.decode_blind(ch_v2.forward_transform(zh))["detected"]:
            null_fp_v2 += 1

    # Observe all v1 & v2 samples blindly
    obs_store: Dict[str, Dict[str, Any]] = {}
    for k, _ in non_null_keys:
        arm, split, cond, fid_s = k.split("|")
        zh = inv_latents[k]
        qf = q_feats_map[k]
        if arm == "v1":
            d1 = build_descriptor_bundle(qf["sscd"], qf["dino_cls"], qf["cells4"], qf["rgb"], dino_reducer=dino_cls_red)
            obs_store[k] = verify_pilotbind_blind(zh, gspp, ch_v1, d1, thresholds=None)
        else:
            u_hat = ch_v2.forward_transform(zh)
            gdec = gspp.decode_blind(u_hat)
            if not gdec["detected"]:
                obs_store[k] = {"sign_detected": False, "verdict": "Unwatermarked"}
            else:
                d2, ometa = build_v2_descriptor_bundle(
                    qf["sscd"], qf["dino_cls"], qf["cells8"], qf["rgb"], dino_reducer=dino_cls_red, auto_occlusion_mask=True
                )
                o2 = ch_v2.observe(zh, int(gdec["index_hat"]), gdec["sigma_hat"], gspp.k_prng, d2, occlusion_meta=ometa)
                obs_store[k] = {"sign_detected": True, "index_hat": int(gdec["index_hat"]), **o2}

    # Strictly disjoint calibration on cal24 (zero test leakage!)
    cal_v1 = [v for k, v in obs_store.items() if k.startswith("v1|cal|") and v.get("sign_detected") and math.isfinite(v.get("rho_pooled", float("nan")))]
    cal_v2 = [v for k, v in obs_store.items() if k.startswith("v2|cal|") and v.get("sign_detected") and math.isfinite(v.get("rho_pooled", float("nan")))]

    # v1 calibration (same quantile protocol as v1 report)
    th_v1 = PilotBindThresholds(
        pooled_accept=max(0.30, float(np.quantile([o["rho_pooled"] for o in cal_v1], 0.08))),
        pooled_forge=max(0.30, float(np.quantile([o["rho_pooled"] for o in cal_v1], 0.08))),
        channel_accept={
            ch: max(0.22, float(np.quantile([o["rho_hat"][ch] for o in cal_v1], 0.08)))
            for ch in ("sscd", "dinov2", "local_grid", "phys_lf")
        },
        channel_forge={
            ch: max(0.22, float(np.quantile([o["rho_hat"][ch] for o in cal_v1], 0.08)))
            for ch in ("sscd", "dinov2", "local_grid", "phys_lf")
        },
        veto_z_abs_all=5.0,
        veto_z_abs_shell=3.5,
        use_shell_veto=True,
    )

    # v2 calibration: Correlation-Free E-Value + Split-Conformal alpha_ffr = 0.02 + Tightened Pilot Veto!
    th_v2 = calibrate_split_conformal_thresholds(cal_v2, alpha_ffr=0.02, accept_quantile=0.05)

    # Evaluate locked test32
    dist9 = ("JPEG90", "JPEG25", "Blur3", "Noise005", "Resize0.75", "Erasing25", "ColorJitter", "Crop90", "Regen06")
    all_test_conds = ("Clean",) + dist9 + ("Imprint", "Reprompt", "ScrubMag", "ScrubShell", "Reflect05")

    def summarize_arm(arm: str) -> Dict[str, Any]:
        out_tbl: Dict[str, Any] = {}
        for cond in all_test_conds:
            ks = [k for k in obs_store if k.startswith(f"{arm}|test|{cond}|")]
            n = len(ks)
            if n == 0:
                continue
            wm_k, fg_k, uv_k, uw_k = 0, 0, 0, 0
            rhos, ses = [], []
            for k in ks:
                o = obs_store[k]
                if not o.get("sign_detected"):
                    uw_k += 1
                    continue
                dec = decide_pilotbind_verdict(o, th_v1) if arm == "v1" else decide_v2_verdict(o, th_v2)
                vd = dec["verdict"]
                if vd == "Watermarked":
                    wm_k += 1
                elif vd == "Forged":
                    fg_k += 1
                elif vd == "Unverified":
                    uv_k += 1
                else:
                    uw_k += 1
                if math.isfinite(o.get("rho_pooled", float("nan"))):
                    rhos.append(o["rho_pooled"])
                    ses.append(o["se_pooled"])
            out_tbl[cond] = {
                "n": n,
                "watermarked": wm_k,
                "forged": fg_k,
                "unverified": uv_k,
                "unwatermarked": uw_k,
                "wm_rate": round(wm_k / n, 4),
                "ffr_or_forged_rate": round(fg_k / n, 4),
                "mean_rho": round(float(np.mean(rhos)), 4) if rhos else float("nan"),
                "mean_se": round(float(np.mean(ses)), 4) if ses else float("nan"),
            }

        # Dist-9 pooled summary
        d9_n = sum(out_tbl[c]["n"] for c in dist9)
        d9_wm = sum(out_tbl[c]["watermarked"] for c in dist9)
        d9_fg = sum(out_tbl[c]["forged"] for c in dist9)
        out_tbl["Dist9_Pooled"] = {
            "n": d9_n,
            "watermarked": d9_wm,
            "forged": d9_fg,
            "wm_rate": round(d9_wm / max(d9_n, 1), 4),
            "benign_ffr": round(d9_fg / max(d9_n, 1), 4),
        }

        # AUROC(Clean vs Imprint) and AUROC(Dist9 vs Imprint)
        clean_r = [obs_store[k]["rho_pooled"] for k in obs_store if k.startswith(f"{arm}|test|Clean|") and math.isfinite(obs_store[k].get("rho_pooled", float("nan")))]
        d9_r = [obs_store[k]["rho_pooled"] for c in dist9 for k in obs_store if k.startswith(f"{arm}|test|{c}|") and math.isfinite(obs_store[k].get("rho_pooled", float("nan")))]
        imp_r = [obs_store[k]["rho_pooled"] for k in obs_store if k.startswith(f"{arm}|test|Imprint|") and math.isfinite(obs_store[k].get("rho_pooled", float("nan")))]
        out_tbl["auroc_clean_vs_imprint"] = round(auroc(clean_r, imp_r), 4)
        out_tbl["auroc_dist9_vs_imprint"] = round(auroc(d9_r, imp_r), 4)

        # Local Tamper Localization AUROC (12.5% and 6.25%)
        for tag in ("Local12.5", "Local6.25"):
            aucs_raw, aucs_tv = [], []
            for f in test_fams:
                fid = int(f["id"])
                k = f"{arm}|test|{tag}|{fid}"
                o = obs_store.get(k, {})
                if not o.get("sign_detected"):
                    continue
                m4, m8 = local_masks[(arm, tag, fid)]
                if arm == "v1" and o.get("local_heatmap") is not None:
                    sc = -np.array(o["local_heatmap"])
                    aucs_raw.append(auroc(sc[m4].tolist(), sc[~m4].tolist()))
                elif arm == "v2" and o.get("local_heatmap_mimo") is not None:
                    sc_m = -np.array(o["local_heatmap_mimo"])
                    sc_tv = np.array(o["local_tamper_tv"])
                    aucs_raw.append(auroc(sc_m[m8].tolist(), sc_m[~m8].tolist()))
                    aucs_tv.append(auroc(sc_tv[m8].tolist(), sc_tv[~m8].tolist()))
            out_tbl[f"{tag}_loc_auroc_raw"] = round(float(np.mean(aucs_raw)), 4) if aucs_raw else float("nan")
            if aucs_tv:
                out_tbl[f"{tag}_loc_auroc_tv_lasso"] = round(float(np.mean(aucs_tv)), 4)

        return out_tbl

    sum_v1 = summarize_arm("v1")
    sum_v2 = summarize_arm("v2")

    # -----------------------------------------------------------------------
    # PART B: Zero-Shot SDXL 1.0 (1024x1024, 65,536 dims) Scaling Verification
    # -----------------------------------------------------------------------
    xl_prompts = [f["caption"] for f in test_fams[: args.n_sdxl]]
    sdxl_summary = run_sdxl_scaling_check(args.sdxl, args.sscd, args.dinov2, null_paths, xl_prompts, gspp, out_dir)

    summary = {
        "protocol": {
            "n_cal": len(cal_fams),
            "n_test": len(test_fams),
            "n_imprint": len(imprint_fams),
            "n_pgd": args.n_pgd,
            "n_null": len(null_paths),
            "n_sdxl": args.n_sdxl,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "geometry": {
            arm: {
                "mean_cos_z": round(float(np.mean([x["cos_z"] for x in geom_stats[arm]])), 4),
                "mean_cos_low_r24": round(float(np.mean([x["cos_low"] for x in geom_stats[arm]])), 4),
                "mean_energy_l2_sq": round(float(np.mean([x["energy"] for x in geom_stats[arm]])), 1),
                "pass1_to_pass2_lpips": round(p12_lpips[arm], 4),
            }
            for arm in ("v1", "v2")
        },
        "v2_fitted_gamma_matrix": np.round(ch_v2.gamma_mat, 4).tolist(),
        "null_fp": {"v1": f"{null_fp_v1}/{len(null_paths)}", "v2": f"{null_fp_v2}/{len(null_paths)}"},
        "imprint_cover_lpips": {arm: round(float(np.mean(v)), 4) for arm, v in imprint_lpips.items()},
        "sd21_v1": sum_v1,
        "sd21_v2": sum_v2,
        "whitebox_pgd_40step_no_pc": pgd_results,
        "sdxl_1024_scaling": sdxl_summary,
    }

    with open(out_dir / "pilotbind_v2_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # Render clear Markdown comparison report
    md = [
        "# PilotBind v2 (`watermark3`) vs PilotBind v1 Head-to-Head Real GPU Benchmark",
        "",
        f"- **Elapsed**: `{summary['protocol']['elapsed_sec']}s` · **SD 2.1**: `cal={len(cal_fams)} -> test={len(test_fams)}`, `Imprint={len(imprint_fams)}`, `PGD={args.n_pgd}`, `Null={len(null_paths)}` · **SDXL `1024×1024`**: `N={args.n_sdxl}`",
        f"- **Geometry**: `v1: cos_z={summary['geometry']['v1']['mean_cos_z']}, energy={summary['geometry']['v1']['mean_energy_l2_sq']}, LPIPS={summary['geometry']['v1']['pass1_to_pass2_lpips']}` vs **`v2: cos_z={summary['geometry']['v2']['mean_cos_z']}, energy={summary['geometry']['v2']['mean_energy_l2_sq']}, LPIPS={summary['geometry']['v2']['pass1_to_pass2_lpips']}`**",
        f"- **COCO Null FPR**: `v1 = {summary['null_fp']['v1']}`, **`v2 = {summary['null_fp']['v2']}`**",
        "",
        "## Part A: SD 2.1 (`512×512`) Head-to-Head (`PilotBind v1` vs `PilotBind v2`)",
        "",
        "| Condition | `PilotBind v1` (WM / Forged) | **`PilotBind v2` (WM / Forged)** | `v1` mean SE | **`v2` mean SE** |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for cond in ("Clean", "Dist9_Pooled", "JPEG25", "Blur3", "Noise005", "Erasing25", "Crop90", "Regen06", "Imprint", "Reprompt", "ScrubMag", "ScrubShell", "Reflect05"):
        a1 = sum_v1.get(cond)
        a2 = sum_v2.get(cond)
        if not a1 or not a2:
            continue
        se1 = f"{a1.get('mean_se', float('nan')):.4f}" if "mean_se" in a1 else "—"
        se2 = f"{a2.get('mean_se', float('nan')):.4f}" if "mean_se" in a2 else "—"
        md.append(
            f"| {cond} | {a1['watermarked']}/{a1['n']} ({100*a1['wm_rate']:.1f}%) · fg `{a1['forged']}/{a1['n']}` "
            f"| **{a2['watermarked']}/{a2['n']} ({100*a2['wm_rate']:.1f}%)** · fg `{a2['forged']}/{a2['n']}` | {se1} | **{se2}** |"
        )
    md += [
        "",
        f"- **Separation AUROC**: `Clean vs Imprint`: v1=`{sum_v1['auroc_clean_vs_imprint']}` vs **v2=`{sum_v2['auroc_clean_vs_imprint']}`** | `Dist9 vs Imprint`: v1=`{sum_v1['auroc_dist9_vs_imprint']}` vs **v2=`{sum_v2['auroc_dist9_vs_imprint']}`**",
        f"- **Blind Local Tamper Localization AUROC**:",
        f"  - `12.5%` patch: v1 (`4×4` matched filter) = `{sum_v1['Local12.5_loc_auroc_raw']}` vs **v2 (`8×8` MIMO) = `{sum_v2['Local12.5_loc_auroc_raw']}`** / **v2 (`8×8` MIMO + 2D TV-LASSO) = `{sum_v2.get('Local12.5_loc_auroc_tv_lasso')}`**",
        f"  - `6.25%` patch: v1 (`4×4` matched filter) = `{sum_v1['Local6.25_loc_auroc_raw']}` vs **v2 (`8×8` MIMO) = `{sum_v2['Local6.25_loc_auroc_raw']}`** / **v2 (`8×8` MIMO + 2D TV-LASSO) = `{sum_v2.get('Local6.25_loc_auroc_tv_lasso')}`**",
        "",
        "## White-Box 40-Step Joint 4-Channel PGD (NO PC!)",
        "",
        "| Budget (`eps/255`) | SSCD-only Bypass | v1 Grayscale Phys (Real / CertUB / Viol) | **v2 Opponent-Color Phys (Real / CertUB / Viol / Bypass)** |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for eps_int in (4, 8, 12):
        p = pgd_results[f"eps_{eps_int}"]
        md.append(
            f"| `{eps_int}/255` | {p['sscd_only_bypass_at_045']}/{p['n']} (cos={p['sscd_mean']}) "
            f"| {p['v1_phys_lf_mean']} / {p['v1_cert_ub_mean']} / `{p['v1_violations']}` "
            f"| **{p['v2_phys_opp_mean']} / {p['v2_cert_ub_mean']} / `{p['v2_violations']}` / `{p['v2_bypass_at_035']}/{p['n']}`** |"
        )
    md += [
        "",
        "## Part B: Zero-Shot SDXL 1.0 (`1024×1024`, `d=65,536`) Scaling",
        "",
        f"- **Geometry**: `cos_z = {sdxl_summary['mean_cos_z']}`, `cos_low = {sdxl_summary['mean_cos_low']}`, `COCO Null-16 FP = {sdxl_summary['null16_fp']}/16`",
        f"- **`6.25%` Blind `8×8` Localization on SDXL `1024×1024`**: MIMO = `{sdxl_summary['local_6_25pct_8x8_mimo_auroc']}`, **MIMO + 2D TV-LASSO = `{sdxl_summary['local_6_25pct_8x8_tv_auroc']}`**",
        "",
        "| SDXL Condition | Sign Detected | Mean `rho_pooled` | Mean Analytical SE |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for cond, st in sdxl_summary["conditions"].items():
        md.append(f"| {cond} | {st['sign_detected']}/{st['n']} | `{st['mean_rho_pooled']}` | `{st['mean_se_pooled']}` |")

    (out_dir / "pilotbind_v2_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[PilotBind v2 Benchmark] ALL DONE in {time.time() - t0:.1f}s! Report at {out_dir / 'pilotbind_v2_report.md'}", flush=True)


if __name__ == "__main__":
    main()
