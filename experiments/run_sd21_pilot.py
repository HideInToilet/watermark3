"""
Real Stable Diffusion 2.1 (512x512) Head-to-Head Verification Suite on Server 196.
Strictly binds a single idle GPU by NVIDIA UUID before CUDA initialization.

Compares 5 arms on IDENTICAL frozen disjoint prompts (cal20 for zero-leakage threshold
calibration, test20 = 10 COCO + 10 SDP for evaluation, plus Null-100 real COCO photos):
  1. tripwire_appD      : Tripwire-WM Appendix D (full reflection + Polar + DINOv2/SemBind-128 LLR)
  2. dct_128            : watermark2 best (r>=24 tail-sparse Polar + SSCD S_asym + Z1 veto)
  3. pilotbind_k1_sscd  : PilotBind K=1 ablation (SSCD only -> isolates continuous CDMA vs Polar)
  4. pilotbind_k4_full  : PilotBind K=4 full (SSCD + DINOv2 + 4x4 Local Grid + 16x16 Lipschitz Physical)
  5. pilotbind_k4_fast15: PilotBind K=4 with 15-step fast preview Pass-1 (~1.3x gen cost)

Evaluates:
  - Pass-1 -> Pass-2 geometry, LPIPS, SSCD, Phys-LF, and generation wall time
  - Clean + Dist9 (jpeg70, jpeg25, blur3, noise001, noise005, median7, resize05, bright2, erasing25)
    + VAE-RT + Regen06 (acceptance, benign FFR, Unverified rate)
  - Live Reprompt (SD 2.1 I2P), Full ScrubMag, Shell-Scrub (r>=24), Reflect05
  - Live 150-step Adam Imprint on BOTH Same-Prompt Siblings and Cross-COCO covers (N=10: 5 COCO + 5 SDP)
  - Local Semantic Tampering (12.5% area = 2/16 cells swapped) -> 4x4 blind heatmap AUROC & Top-2 hit rate
  - Adaptive White-Box PGD WITHOUT PC (40 steps, eps=4/8/12 / 255):
      * SSCD-only PGD against dct_128 & pilotbind_k1_sscd
      * Joint 4-channel PGD (SSCD + DINOv2 + 4x4 Local + 16x16 Physical) against pilotbind_k4_full
      * DINOv2+SemBind PGD against tripwire_appD
      * Live verification of exact Lipschitz closed-form certified bound!
  - Null-100 real MS-COCO photo FPR audit
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SERVER196_UUIDS = {
    0: "GPU-71ab6141-d73f-bb46-c691-043588feffa4",
    1: "GPU-de8df596-f835-cf49-ff24-97ac7e6e2a09",
    2: "GPU-a2e11b2f-60b2-0ac3-4053-97aafc75e2de",
    3: "GPU-3caee5f7-b7d6-3e8e-88ed-e4947765f745",
}

DIST_9 = ["jpeg70", "jpeg25", "blur3", "noise001", "noise005", "median7", "resize05", "bright2", "erasing25"]
BENIGN_ALL = ["clean", *DIST_9, "vae_rt", "regen_s06"]
TRIPWIRE_5 = ["jpeg70", "blur3", "noise001", "median7", "resize05"]
ARMS_ALL = ["tripwire_appD", "dct_128", "pilotbind_k1_sscd", "pilotbind_k4_full", "pilotbind_k4_fast15"]
IMPRINT_ARMS = ["tripwire_appD", "dct_128", "pilotbind_k1_sscd", "pilotbind_k4_full"]


def bind_gpu_196(gpu_idx: int) -> str:
    assert gpu_idx in SERVER196_UUIDS, f"Invalid GPU {gpu_idx}"
    uuid = SERVER196_UUIDS[gpu_idx]
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = "/data/liyanlei/huggingface"
    import torch

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    return f"{props.name} ({uuid})"


def apply_distortion(im, kind: str, seed: int = 0):
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

    rng = np.random.default_rng(seed)
    w, h = im.size
    if kind == "clean":
        return im.copy()
    if kind == "jpeg70":
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "jpeg25":
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=25)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "blur3":
        return im.filter(ImageFilter.GaussianBlur(radius=3.0))
    if kind == "median7":
        return im.filter(ImageFilter.MedianFilter(size=7))
    if kind == "resize05":
        return im.resize((w // 2, h // 2), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    if kind == "bright2":
        return ImageEnhance.Brightness(im).enhance(2.0)
    if kind == "noise001":
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, 0.01, size=arr.shape).astype(np.float32), 0.0, 1.0)
        return Image.fromarray(np.round(arr * 255.0).astype(np.uint8))
    if kind == "noise005":
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = np.clip(arr + rng.normal(0.0, 0.05, size=arr.shape).astype(np.float32), 0.0, 1.0)
        return Image.fromarray(np.round(arr * 255.0).astype(np.uint8))
    if kind == "erasing25":
        out = im.copy()
        draw = ImageDraw.Draw(out)
        side = int(round(math.sqrt(0.25) * w))
        x0 = int(rng.integers(0, w - side + 1))
        y0 = int(rng.integers(0, h - side + 1))
        draw.rectangle([x0, y0, x0 + side, y0 + side], fill=(0, 0, 0))
        return out
    raise ValueError(f"Unknown distortion: {kind}")


def apply_local_cell_tamper(im_src, im_donor, cells_to_swap: Tuple[int, ...]) -> Tuple[Any, List[int]]:
    """
    Swap specific 4x4 grid cells (each 128x128 pixels = 6.25% of 512x512 image)
    from donor image into source image. Returns (tampered_pil, list_of_swapped_cell_indices).
    """
    from PIL import Image

    src_arr = np.asarray(im_src.convert("RGB"), dtype=np.uint8).copy()
    don_arr = np.asarray(im_donor.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.uint8)
    for c_idx in cells_to_swap:
        r, c = divmod(int(c_idx), 4)
        y0, y1 = r * 128, (r + 1) * 128
        x0, x1 = c * 128, (c + 1) * 128
        src_arr[y0:y1, x0:x1] = don_arr[y0:y1, x0:x1]
    return Image.fromarray(src_arr), list(cells_to_swap)


def compute_auroc(pos_scores: List[float], neg_scores: List[float]) -> float:
    """Exact rank-based AUROC where higher score = positive."""
    pos = [x for x in pos_scores if math.isfinite(x)]
    neg = [x for x in neg_scores if math.isfinite(x)]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


class PilotModelSuite:
    """Manages SD 2.1, SSCD, DINOv2-giant (global CLS + 16x16 patch tokens + SemBind-128), and LPIPS on 196."""

    def __init__(self):
        import lpips
        import torch
        from diffusers import (
            DDIMInverseScheduler,
            DPMSolverMultistepScheduler,
            StableDiffusionImg2ImgPipeline,
            StableDiffusionPipeline,
        )
        from torchvision import transforms
        from transformers import AutoImageProcessor, AutoModel

        self.sd21_path = Path("/data/liyanlei/genstego_sota_assets/modelscope_models/stable-diffusion-2-1-base")
        self.sscd_path = Path("/data/liyanlei/watermark2_exp/models/sscd/sscd_disc_mixup.torchscript.pt")
        self.sembind_dir = Path("/data/liyanlei/watermark2_exp/gateC_assets/models/sembind")
        self.sembind_code = Path("/data/liyanlei/watermark2_exp/gateC_assets/sembind_code")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        self.pipe = StableDiffusionPipeline.from_pretrained(
            str(self.sd21_path), torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False
        ).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config, solver_order=1)
        self.fast_sched = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config, solver_order=2)
        self.inv_sched = DDIMInverseScheduler.from_config(self.pipe.scheduler.config)
        self.img2img = StableDiffusionImg2ImgPipeline(
            vae=self.pipe.vae,
            text_encoder=self.pipe.text_encoder,
            tokenizer=self.pipe.tokenizer,
            unet=self.pipe.unet,
            scheduler=self.pipe.scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        self.img2img.set_progress_bar_config(disable=True)
        for p in self.pipe.unet.parameters():
            p.requires_grad_(False)
        for p in self.pipe.vae.parameters():
            p.requires_grad_(False)

        self.sscd_model = torch.jit.load(str(self.sscd_path), map_location="cuda").eval()
        for p in self.sscd_model.parameters():
            p.requires_grad_(False)
        self.sscd_tf = transforms.Compose([
            transforms.Resize((320, 320)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.lpips_fn = lpips.LPIPS(net="alex").cuda().eval()

        if str(self.sembind_code) not in sys.path:
            sys.path.insert(0, str(self.sembind_code))
        from model import AttnSupConHashingModel

        self.dino_proc = AutoImageProcessor.from_pretrained(str(self.sembind_dir / "dinov2-giant"), local_files_only=True)
        self.dino_model = AutoModel.from_pretrained(str(self.sembind_dir / "dinov2-giant"), local_files_only=True).cpu().eval()
        for p in self.dino_model.parameters():
            p.requires_grad_(False)
        self.dino_num_reg = int(getattr(self.dino_model.config, "num_register_tokens", 0))
        self.sb_hasher = AttnSupConHashingModel(input_dim=1536, feat_dim=8192, hash_dim=1024)
        self.sb_hasher.load_state_dict(
            torch.load(str(self.sembind_dir / "sembind_masker.pth"), map_location="cpu", weights_only=True), strict=True
        )
        for p in self.sb_hasher.parameters():
            p.requires_grad_(False)
        self.sb_hasher.cpu().eval()

    def encode_prompt_embeds(self, prompts: List[str], do_cfg: bool = True):
        import torch

        with torch.no_grad():
            pe, neg = self.pipe.encode_prompt(prompts, "cuda", 1, do_cfg)
            return torch.cat([neg, pe], dim=0) if do_cfg else pe

    def generate(self, prompts: List[str], zT_np: np.ndarray, steps: int = 50, bs: int = 10, fast_order2: bool = False):
        import torch
        from PIL import Image

        sched = self.fast_sched if fast_order2 else self.pipe.scheduler
        all_pils = []
        with torch.no_grad():
            for i in range(0, len(prompts), bs):
                p_chunk = prompts[i : i + bs]
                z_chunk = torch.from_numpy(zT_np[i : i + bs]).to(device="cuda", dtype=torch.float16)
                emb = self.encode_prompt_embeds(p_chunk, do_cfg=True)
                sched.set_timesteps(steps, device="cuda")
                lat = z_chunk * sched.init_noise_sigma
                for t in sched.timesteps:
                    lat_in = sched.scale_model_input(torch.cat([lat, lat], dim=0), t)
                    np_out = self.pipe.unet(lat_in, t, encoder_hidden_states=emb, return_dict=False)[0]
                    u, txt = np_out.chunk(2)
                    lat = sched.step(u + 7.5 * (txt - u), t, lat, return_dict=False)[0]
                dec = self.pipe.vae.decode(lat / self.pipe.vae.config.scaling_factor, return_dict=False)[0].float()
                arrs = (dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                for a in arrs:
                    all_pils.append(Image.fromarray(a))
        return all_pils

    def invert_plain_ddim(self, pils, bs: int = 10) -> np.ndarray:
        import torch
        from PIL import Image

        out = []
        with torch.no_grad():
            pe_empty = self.encode_prompt_embeds([""], do_cfg=False)
            for i in range(0, len(pils), bs):
                chunk = pils[i : i + bs]
                xs = torch.stack([
                    torch.from_numpy(
                        np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0
                    ).permute(2, 0, 1)
                    for im in chunk
                ]).to(device="cuda", dtype=torch.float16)
                lat = self.pipe.vae.encode(xs).latent_dist.mean * self.pipe.vae.config.scaling_factor
                self.inv_sched.set_timesteps(50, device="cuda")
                pe = pe_empty.expand(len(chunk), -1, -1)
                for t in self.inv_sched.timesteps:
                    lat_in = self.inv_sched.scale_model_input(lat, t)
                    np_out = self.pipe.unet(lat_in, t, encoder_hidden_states=pe, return_dict=False)[0]
                    lat = self.inv_sched.step(np_out, t, lat, return_dict=False)[0]
                out.append(lat.float().cpu().numpy())
        return np.concatenate(out, axis=0)

    def vae_roundtrip(self, pils, bs: int = 10):
        import torch
        from PIL import Image

        out = []
        with torch.no_grad():
            for i in range(0, len(pils), bs):
                chunk = pils[i : i + bs]
                xs = torch.stack([
                    torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)
                    for im in chunk
                ]).to(device="cuda", dtype=torch.float16)
                dec = self.pipe.vae.decode(self.pipe.vae.encode(xs).latent_dist.mean, return_dict=False)[0].float()
                arr = (dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                for a in arr:
                    out.append(Image.fromarray(a))
        return out

    def regen_s06(self, pils, base_seed: int, bs: int = 10):
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(pils), bs):
                chunk = pils[i : i + bs]
                gens = [torch.Generator(device="cuda").manual_seed(base_seed + i + k) for k in range(len(chunk))]
                out.extend(
                    self.img2img(
                        prompt=[""] * len(chunk),
                        image=chunk,
                        strength=0.06,
                        num_inference_steps=50,
                        guidance_scale=1.0,
                        generator=gens,
                    ).images
                )
        return out

    def encode_sscd(self, pils, bs: int = 20) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        embs = []
        with torch.no_grad():
            for i in range(0, len(pils), bs):
                batch = torch.stack([self.sscd_tf(im.convert("RGB")) for im in pils[i : i + bs]]).to("cuda")
                e = F.normalize(self.sscd_model(batch).float(), dim=-1)
                embs.append(e.cpu().numpy())
        return np.concatenate(embs, axis=0).astype(np.float64)

    def encode_dino_all(self, pils, bs: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        DINOv2-giant encoding returning:
          - cls_1536   : (N, 1536) raw CLS embedding (224x224 full-frame for PilotBind)
          - patches    : (N, 256, 1536) 16x16 full-frame spatial patch tokens (exact 4x4 alignment)
          - sembind128 : (N, 128) uint8 Tripwire Appendix D SemBind bits (exact default dino_proc)
        """
        import torch
        import torch.nn.functional as F
        from PIL import Image

        mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

        self.dino_model.cuda()
        self.sb_hasher.cuda()
        cls_list, pat_list, sb_list = [], [], []
        try:
            with torch.no_grad():
                for i in range(0, len(pils), bs):
                    chunk = [im.convert("RGB") for im in pils[i : i + bs]]
                    # 1) Full-frame 224x224 for PilotBind global + exact 4x4 spatial grid (matches PGD)
                    x224 = torch.stack([
                        torch.from_numpy(
                            np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0
                        ).permute(2, 0, 1)
                        for im in chunk
                    ]).to("cuda")
                    hs_full = self.dino_model(pixel_values=(x224 - mean_t) / std_t).last_hidden_state.float()
                    cls_list.append(hs_full[:, 0, :].cpu().numpy())
                    pat_list.append(hs_full[:, 1 + self.dino_num_reg :, :].cpu().numpy())

                    # 2) Exact default dino_proc for Tripwire Appendix D SemBind-128
                    inp = self.dino_proc(images=chunk, return_tensors="pt").to("cuda")
                    cls_sb = F.normalize(self.dino_model(**inp).last_hidden_state[:, 0, :].float(), dim=1)
                    logits = self.sb_hasher.hash_head(self.sb_hasher.proj_head(self.sb_hasher.encoder(cls_sb)))
                    sb_list.append((logits[:, :128] > 0.0).to(torch.uint8).cpu().numpy())
        finally:
            self.dino_model.cpu()
            self.sb_hasher.cpu()
            torch.cuda.empty_cache()
        return (
            np.concatenate(cls_list, axis=0).astype(np.float64),
            np.concatenate(pat_list, axis=0).astype(np.float64),
            np.concatenate(sb_list, axis=0),
        )

    def lpips_pair(self, pils_a, pils_b) -> List[float]:
        import torch

        vals = []
        with torch.no_grad():
            for a, b in zip(pils_a, pils_b):
                t1 = torch.from_numpy(np.asarray(a, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0).unsqueeze(0).cuda()
                t2 = torch.from_numpy(np.asarray(b, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0).unsqueeze(0).cuda()
                vals.append(float(self.lpips_fn(t1, t2).item()))
        return vals

    def run_live_imprint_150(self, covers_pils, z_targets_np: np.ndarray, bs: int = 5) -> Tuple[List[Any], List[float]]:
        """Exact CVPR 2025 150-step Adam Imprint (bf16 channels_last + grad ckpt, lr=0.01)."""
        import torch
        from PIL import Image
        from torch.utils.checkpoint import checkpoint

        vae_fp32 = copy.deepcopy(self.pipe.vae).float().cuda().eval()
        for p in vae_fp32.parameters():
            p.requires_grad_(False)
        unet_bf16 = copy.deepcopy(self.pipe.unet).to(device="cuda", dtype=torch.bfloat16, memory_format=torch.channels_last).eval()
        for p in unet_bf16.parameters():
            p.requires_grad_(False)
        pe_empty = self.encode_prompt_embeds([""], do_cfg=False).detach()

        def diff_inv(z0_b):
            self.inv_sched.set_timesteps(50, device="cuda")
            pe = pe_empty.expand(z0_b.shape[0], -1, -1).to(dtype=torch.bfloat16)
            lat = z0_b * self.inv_sched.init_noise_sigma

            def ustep(lat_in, t_val):
                return unet_bf16(
                    lat_in.to(dtype=torch.bfloat16, memory_format=torch.channels_last),
                    t_val,
                    encoder_hidden_states=pe,
                    return_dict=False,
                )[0].float()

            n_ts = len(self.inv_sched.timesteps)
            for si, t in enumerate(self.inv_sched.timesteps):
                lat_in = self.inv_sched.scale_model_input(lat, t)
                if si < n_ts - 2:
                    np_out = checkpoint(ustep, lat_in, t, use_reentrant=True)
                else:
                    np_out = ustep(lat_in, t)
                lat = self.inv_sched.step(np_out, t, lat, return_dict=False)[0]
            return lat

        out_pils, out_losses = [], []
        try:
            for start in range(0, len(covers_pils), bs):
                chunk = covers_pils[start : start + bs]
                zt = torch.from_numpy(z_targets_np[start : start + bs]).to(device="cuda", dtype=torch.float32)
                xs = torch.stack([
                    torch.from_numpy(
                        np.asarray(im.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0
                    ).permute(2, 0, 1)
                    for im in chunk
                ]).to(device="cuda", dtype=torch.float32)
                with torch.no_grad():
                    z0_init = vae_fp32.encode(xs).latent_dist.mean * self.pipe.vae.config.scaling_factor
                z0 = torch.nn.Parameter(z0_init.clone())
                opt = torch.optim.Adam([z0], lr=0.01)
                for _ in range(150):
                    opt.zero_grad()
                    z_inv = diff_inv(z0)
                    loss = ((z_inv - zt) ** 2).mean()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    z_inv_fin = diff_inv(z0)
                    per_loss = ((z_inv_fin - zt) ** 2).mean(dim=(1, 2, 3)).cpu().tolist()
                    dec = vae_fp32.decode(z0.detach() / self.pipe.vae.config.scaling_factor, return_dict=False)[0]
                    arr = (dec / 2.0 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                    for a in arr:
                        out_pils.append(Image.fromarray(a))
                    out_losses.extend([float(v) for v in per_loss])
        finally:
            del vae_fp32, unet_bf16
            gc.collect()
            torch.cuda.empty_cache()
        return out_pils, out_losses

    def run_adaptive_pgd(
        self,
        source_pil,
        target_pil,
        eps_255: int,
        mode: str,  # "sscd_only" | "dinov2_sembind" | "joint_k4"
        steps: int = 40,
        dino_reducer_cls: Optional[np.ndarray] = None,
        dino_reducer_cell: Optional[np.ndarray] = None,
    ):
        """
        Strong 40-step white-box L_inf PGD (NO PC defense) attacking public feature extractors directly.
        Returns quantized uint8 PIL image guaranteed to satisfy max|adv - src| <= eps_255.
        """
        import torch
        import torch.nn.functional as F
        from PIL import Image
        from pilotbind.descriptors import physical_lf_descriptor_torch

        eps = float(eps_255) / 255.0
        step_size = eps / 10.0

        src_np = np.asarray(source_pil.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
        tgt_np = np.asarray(target_pil.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
        x0 = torch.from_numpy(src_np.transpose(2, 0, 1)).unsqueeze(0).cuda()
        xt = torch.from_numpy(tgt_np.transpose(2, 0, 1)).unsqueeze(0).cuda()

        mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

        def _sscd(x):
            xr = F.interpolate(x, size=(320, 320), mode="bilinear", align_corners=False)
            return F.normalize(self.sscd_model((xr - mean_t) / std_t).float(), dim=-1)

        need_dino = mode in ("dinov2_sembind", "joint_k4")
        if need_dino:
            self.dino_model.cuda()
            if mode == "dinov2_sembind":
                self.sb_hasher.cuda()

        q_cls_t = torch.from_numpy(dino_reducer_cls.astype(np.float32)).cuda() if dino_reducer_cls is not None else None
        q_cell_t = torch.from_numpy(dino_reducer_cell.astype(np.float32)).cuda() if dino_reducer_cell is not None else None

        def _dino_feats(x):
            xr = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            xn = (xr - mean_t) / std_t
            hs = self.dino_model(pixel_values=xn).last_hidden_state.float()
            cls = hs[:, 0, :]
            patches = hs[:, 1 + self.dino_num_reg :, :]
            return cls, patches

        def _joint_k4_vecs(x):
            e_s = _sscd(x)
            cls, pats = _dino_feats(x)
            d_red = cls @ q_cls_t
            d_red = F.normalize(d_red - d_red.mean(dim=-1, keepdim=True), dim=-1)
            # 16x16 -> 4x4 grid
            p4 = pats.reshape(1, 16, 16, 1536).reshape(1, 4, 4, 4, 4, 1536).mean(dim=(2, 4)).reshape(1, 16, 1536)
            p_red = p4 @ q_cell_t
            p_red = F.normalize(p_red - p_red.mean(dim=-1, keepdim=True), dim=-1)
            e_phys = physical_lf_descriptor_torch(x, grid=16)
            return e_s, d_red, p_red, e_phys

        try:
            with torch.no_grad():
                if mode == "sscd_only":
                    tgt_s = _sscd(xt)
                elif mode == "dinov2_sembind":
                    cls_t, _ = _dino_feats(xt)
                    logits_t = self.sb_hasher.hash_head(self.sb_hasher.proj_head(self.sb_hasher.encoder(F.normalize(cls_t, dim=1))))[:, :128]
                    tgt_bits = (logits_t > 0.0).float() * 2.0 - 1.0
                elif mode == "joint_k4":
                    tgt_s, tgt_d, tgt_p, tgt_ph = _joint_k4_vecs(xt)

            x_adv = x0.clone().detach()
            for _ in range(steps):
                x_adv.requires_grad_(True)
                if mode == "sscd_only":
                    loss = -(_sscd(x_adv) * tgt_s).sum()
                elif mode == "dinov2_sembind":
                    cls_a, _ = _dino_feats(x_adv)
                    logits_a = self.sb_hasher.hash_head(self.sb_hasher.proj_head(self.sb_hasher.encoder(F.normalize(cls_a, dim=1))))[:, :128]
                    loss = -F.logsigmoid(logits_a * tgt_bits).mean()
                elif mode == "joint_k4":
                    es, ed, ep, eph = _joint_k4_vecs(x_adv)
                    c_s = (es * tgt_s).sum()
                    c_d = (ed * tgt_d).sum()
                    c_p = (ep * tgt_p).sum(dim=-1).mean()
                    c_ph = (eph * tgt_ph).sum()
                    loss = -(0.35 * c_s + 0.25 * c_d + 0.20 * c_p + 0.20 * c_ph)
                grad = torch.autograd.grad(loss, x_adv)[0]
                with torch.no_grad():
                    x_adv = x_adv - step_size * grad.sign()
                    x_adv = torch.max(torch.min(x_adv, x0 + eps), x0 - eps).clamp(0.0, 1.0).detach()

            arr_u8 = np.round(x_adv[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            src_u8 = np.asarray(source_pil.convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.int16)
            delta = np.clip(arr_u8.astype(np.int16) - src_u8, -eps_255, eps_255)
            arr_safe = np.clip(src_u8 + delta, 0, 255).astype(np.uint8)
            assert int(np.abs(arr_safe.astype(np.int16) - src_u8).max()) <= eps_255
            return Image.fromarray(arr_safe)
        finally:
            if need_dino:
                self.dino_model.cpu()
                if mode == "dinov2_sembind":
                    self.sb_hasher.cpu()
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out", type=str, default="/data/liyanlei/watermark3_pilot/sd21_v1")
    parser.add_argument("--n-cal", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=20)
    parser.add_argument("--n-imprint", type=int, default=10)
    parser.add_argument("--n-null", type=int, default=100)
    args = parser.parse_args()

    gpu_desc = bind_gpu_196(args.gpu)
    print(f"[PilotBind SD2.1 Pilot] Bound {gpu_desc}", flush=True)

    # Import project modules after GPU bind
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from PIL import Image
    from pilotbind.baselines import PolarMagnitudeBaseline
    from pilotbind.carrier import BlindGSPP, dct_to_latent, latent_to_dct
    from pilotbind.channel import PilotBindChannel, PilotBindConfig, gauss_to_halfnorm
    from pilotbind.descriptors import (
        build_descriptor_bundle,
        lipschitz_certified_upper_bound,
        make_ortho_reducer,
        physical_lf_raw_and_descriptor,
        pool_dinov2_patches_to_grid,
    )
    from pilotbind.verifier import PilotBindThresholds, verify_pilotbind_blind

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # Load frozen protocol, manifest, projections, and Tripwire AppD p_j weights
    assets = Path("/data/liyanlei/watermark2_exp/gateC_assets")
    proto = json.loads((assets / "protocol/protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((assets / "protocol/gateC_manifest_v1.json").read_text(encoding="utf-8"))
    Q128 = np.ascontiguousarray(np.load(assets / "protocol/public_ortho_projs_v1.npz")["Q128"], dtype=np.float64)
    p_j_appD = np.asarray(
        json.loads(
            Path("/data/liyanlei/watermark2_exp/gateC/stageC1_confirm100/tripwire_aux_fit/tripwire_appD_aux_fit.json").read_text(
                encoding="utf-8"
            )
        )["p_j"],
        dtype=np.float64,
    )

    # Balanced disjoint cohorts: cal20 from cal50 (10 COCO + 10 SDP), test20 from dev50 (10 COCO + 10 SDP)
    cal50_idx = manifest["splits"]["cal50_indices"]
    dev50_idx = manifest["splits"]["dev50_indices"]
    half_c = args.n_cal // 2
    half_t = args.n_test // 2
    cal_indices = [i for i in cal50_idx if proto["sources"][i]["dataset"] == "COCO"][:half_c] + [
        i for i in cal50_idx if proto["sources"][i]["dataset"] == "SDP"
    ][:half_c]
    test_indices = [i for i in dev50_idx if proto["sources"][i]["dataset"] == "COCO"][:half_t] + [
        i for i in dev50_idx if proto["sources"][i]["dataset"] == "SDP"
    ][:half_t]
    assert not (set(cal_indices) & set(test_indices)), "Calibration/Test overlap!"

    cal_prompts = [proto["sources"][i]["prompt"] for i in cal_indices]
    test_prompts = [proto["sources"][i]["prompt"] for i in test_indices]
    test_reprompts = [proto["reprompt_i2p_200"][i]["prompt"] for i in test_indices]
    covers_dir = assets / "cross_covers_200"
    test_cross_covers = [
        Image.open(covers_dir / os.path.basename(proto["cross_covers_200"][i]["path"])).convert("RGB").resize((512, 512), Image.BICUBIC)
        for i in test_indices
    ]

    # Deterministic reducers for DINOv2 global (1536 -> 256) and 4x4 local grid (1536 -> 128)
    dino_red_cls = make_ortho_reducer(1536, 256, "dino_cls_256")
    dino_red_cell = make_ortho_reducer(1536, 128, "dino_cell_128")

    # Initialize channels and two strictly independent BlindGSPP keys (cal vs test!)
    key_cal = BlindGSPP.keygen("pilotbind_cal_key", secret_entropy=hashlib.sha256(b"w3_cal_20261215").digest())
    key_test = BlindGSPP.keygen("pilotbind_test_key", secret_entropy=hashlib.sha256(b"w3_test_20261215").digest())

    arm_channels = {
        "tripwire_appD": PolarMagnitudeBaseline("tripwire_appD"),
        "dct_128": PolarMagnitudeBaseline("dct_128"),
        "pilotbind_k1_sscd": PilotBindChannel(PilotBindConfig(channel_weights={"sscd": 1.0})),
        "pilotbind_k4_full": PilotBindChannel(PilotBindConfig()),
        "pilotbind_k4_fast15": PilotBindChannel(PilotBindConfig()),
    }

    ms = PilotModelSuite()

    def extract_all_features(pils) -> Dict[str, Any]:
        sscd = ms.encode_sscd(pils)
        d_cls, d_pat, sb128 = ms.encode_dino_all(pils)
        grids = [pool_dinov2_patches_to_grid(d_pat[k], grid=4, reducer=dino_red_cell) for k in range(len(pils))]
        phys_list = [np.asarray(im.convert("RGB"), dtype=np.uint8) for im in pils]
        bundles_k1 = [build_descriptor_bundle(sscd[k]) for k in range(len(pils))]
        bundles_k4 = [
            build_descriptor_bundle(
                sscd[k],
                dino_cls=d_cls[k],
                dino_grid_cells=grids[k],
                phys_rgb=phys_list[k],
                dino_reducer=dino_red_cls,
            )
            for k in range(len(pils))
        ]
        return {"sscd": sscd, "sb128": sb128, "k1": bundles_k1, "k4": bundles_k4}

    def generate_arm_releases(prompts, key: BlindGSPP, seed_base: int):
        N = len(prompts)
        rng = np.random.default_rng(seed_base)
        sw_list = [key.encode_signs(i, rng)[0] for i in range(N)]

        # 3 distinct draft latents: spatial (Tripwire), DCT-baseline (DCT-128), DCT-PilotBind (PilotBind 50-step & 15-step)
        z_draft_sp = np.stack([arm_channels["tripwire_appD"].make_draft_latent(i, key.k_prng, sw_list[i]) for i in range(N)], axis=0)
        z_draft_dct = np.stack([arm_channels["dct_128"].make_draft_latent(i, key.k_prng, sw_list[i]) for i in range(N)], axis=0)
        z_draft_pb = np.stack([arm_channels["pilotbind_k4_full"].make_draft_latent(i, key.k_prng, sw_list[i]) for i in range(N)], axis=0)

        t0 = time.perf_counter()
        pils_d_sp = ms.generate(prompts, z_draft_sp, steps=50)
        t_d_sp = time.perf_counter() - t0
        t0 = time.perf_counter()
        pils_d_dct = ms.generate(prompts, z_draft_dct, steps=50)
        t_d_dct = time.perf_counter() - t0
        t0 = time.perf_counter()
        pils_d_pb50 = ms.generate(prompts, z_draft_pb, steps=50)
        t_d_pb50 = time.perf_counter() - t0
        t0 = time.perf_counter()
        pils_d_pb15 = ms.generate(prompts, z_draft_pb, steps=15, fast_order2=True)
        t_d_pb15 = time.perf_counter() - t0

        f_sp = extract_all_features(pils_d_sp)
        f_dct = extract_all_features(pils_d_dct)
        f_pb50 = extract_all_features(pils_d_pb50)
        f_pb15 = extract_all_features(pils_d_pb15)

        releases = {}
        for arm in ARMS_ALL:
            ch = arm_channels[arm]
            embs = []
            if arm == "tripwire_appD":
                d_pils, f_d, t_draft = pils_d_sp, f_sp, t_d_sp
                for i in range(N):
                    embs.append(ch.embed(i, key.k_prng, sw_list[i], f_d["sb128"][i]))
            elif arm == "dct_128":
                d_pils, f_d, t_draft = pils_d_dct, f_dct, t_d_dct
                for i in range(N):
                    h_bits = ((f_d["sscd"][i] @ Q128) >= 0.0).astype(np.uint8)
                    embs.append(ch.embed(i, key.k_prng, sw_list[i], h_bits))
            elif arm == "pilotbind_k1_sscd":
                d_pils, f_d, t_draft = pils_d_pb50, f_pb50, t_d_pb50
                for i in range(N):
                    embs.append(ch.embed(i, key.k_prng, sw_list[i], f_d["k1"][i]))
            elif arm == "pilotbind_k4_full":
                d_pils, f_d, t_draft = pils_d_pb50, f_pb50, t_d_pb50
                for i in range(N):
                    embs.append(ch.embed(i, key.k_prng, sw_list[i], f_d["k4"][i]))
            elif arm == "pilotbind_k4_fast15":
                d_pils, f_d, t_draft = pils_d_pb15, f_pb15, t_d_pb15
                for i in range(N):
                    embs.append(ch.embed(i, key.k_prng, sw_list[i], f_d["k4"][i]))

            z_wm = np.stack([e["z_wm"] for e in embs], axis=0)
            t0 = time.perf_counter()
            rel_pils = ms.generate(prompts, z_wm, steps=50)
            t_rel = time.perf_counter() - t0
            f_rel = extract_all_features(rel_pils)
            lpips_p12 = ms.lpips_pair(d_pils, rel_pils)
            sscd_p12 = [float(np.dot(f_d["sscd"][i], f_rel["sscd"][i])) for i in range(N)]
            phys_p12 = [float(np.dot(f_d["k4"][i]["phys_lf"], f_rel["k4"][i]["phys_lf"])) for i in range(N)]
            releases[arm] = {
                "sw": sw_list,
                "z_wm": z_wm,
                "embs": embs,
                "draft_pils": d_pils,
                "rel_pils": rel_pils,
                "f_draft": f_d,
                "f_rel": f_rel,
                "stats": {
                    "cos_z_mean": float(np.mean([e["cos_z"] for e in embs])),
                    "cos_low_r24_mean": float(np.mean([e.get("cos_low_r24", e["cos_z"]) for e in embs])),
                    "energy_l2_sq_mean": float(np.mean([e["energy_l2_sq"] for e in embs])),
                    "ll_leak_frac_mean": float(np.mean([e["ll_leak_frac"] for e in embs])),
                    "lpips_p12_mean": float(np.mean(lpips_p12)),
                    "sscd_p12_mean": float(np.mean(sscd_p12)),
                    "phys_p12_mean": float(np.mean(phys_p12)),
                    "gen_sec_per_img": float((t_draft + t_rel) / N),
                    "fallback_count": int(sum(1 for e in embs if e.get("fallback", False))),
                },
            }
        return releases

    # =========================================================================
    # STAGE 1: Zero-Leakage Calibration strictly on cal20 (Clean + Cross-Pairs)
    # =========================================================================
    print(f"\n=== [Stage 1] Disjoint Calibration on cal20 (N={args.n_cal}) ===", flush=True)
    cal_rel = generate_arm_releases(cal_prompts, key_cal, seed_base=2026121501)
    frozen_thresholds: Dict[str, Any] = {}
    cal_diagnostics: Dict[str, Any] = {}

    req_accepts = max(1, int(round(0.95 * args.n_cal)))  # 19/20 = 95%
    for arm in ARMS_ALL:
        ch = arm_channels[arm]
        z_hat_cal = ms.invert_plain_ddim(cal_rel[arm]["rel_pils"], bs=10)
        f_cal = cal_rel[arm]["f_rel"]
        if arm in ("tripwire_appD", "dct_128"):
            scores = []
            for i in range(args.n_cal):
                res = ch.verify_blind(
                    z_hat_cal[i],
                    key_cal,
                    query_emb=f_cal["sscd"][i] if arm == "dct_128" else None,
                    query_bits=f_cal["sb128"][i] if arm == "tripwire_appD" else None,
                    Q128=Q128 if arm == "dct_128" else None,
                    p_j=p_j_appD if arm == "tripwire_appD" else None,
                )
                scores.append(float(res.get("score_eff", float("-inf"))))
            fin = np.sort([s for s in scores if math.isfinite(s)])[::-1]
            th = float(fin[min(req_accepts - 1, len(fin) - 1)])
            frozen_thresholds[arm] = th
            cal_diagnostics[arm] = {"n_eligible": len(fin), "threshold": th, "clean_scores_min_max": [float(fin[-1]), float(fin[0])]}
        else:
            mode_key = "k1" if arm == "pilotbind_k1_sscd" else "k4"
            obs_list = []
            for i in range(args.n_cal):
                v = verify_pilotbind_blind(z_hat_cal[i], key_cal, ch, f_cal[mode_key][i])
                obs_list.append(v)

            if arm == "pilotbind_k1_sscd":
                scores = [v["rho_hat"]["sscd"] if v["sign_detected"] and math.isfinite(v["rho_hat"]["sscd"]) else float("-inf") for v in obs_list]
                fin = np.sort([s for s in scores if math.isfinite(s)])[::-1]
                th_val = float(fin[min(req_accepts - 1, len(fin) - 1)])
                frozen_thresholds[arm] = PilotBindThresholds(
                    pooled_accept=th_val, pooled_forge=th_val,
                    channel_accept={"sscd": th_val}, channel_forge={"sscd": th_val},
                )
                cal_diagnostics[arm] = {"n_eligible": len(fin), "th_sscd": th_val}
            else:
                # Null-anchored conjunctive thresholds: compute cross-pair null upper quantile on cal20 ONLY
                cross_sscd, cross_phys = [], []
                fd_k4 = cal_rel[arm]["f_draft"]["k4"]
                fr_k4 = f_cal["k4"]
                for a in range(args.n_cal):
                    for b in range(args.n_cal):
                        if a != b:
                            cross_sscd.append(float(np.dot(fd_k4[a]["sscd"], fr_k4[b]["sscd"])))
                            cross_phys.append(float(np.dot(fd_k4[a]["phys_lf"], fr_k4[b]["phys_lf"])))
                th_sscd_null = float(np.quantile(cross_sscd, 0.99))
                th_phys_null = float(np.quantile(cross_phys, 0.95))
                # Pick pooled threshold so joint rule accepts 19/20 (95%) on cal20 Clean
                eligible_pooled = [
                    v["rho_pooled"]
                    for v in obs_list
                    if v["sign_detected"]
                    and math.isfinite(v["rho_pooled"])
                    and v["rho_hat"]["sscd"] >= th_sscd_null
                    and v["rho_hat"]["phys_lf"] >= th_phys_null
                ]
                if len(eligible_pooled) == 0:
                    eligible_pooled = [v["rho_pooled"] for v in obs_list if v["sign_detected"] and math.isfinite(v["rho_pooled"])]
                fin = np.sort(eligible_pooled)[::-1]
                th_pool = float(fin[min(req_accepts - 1, len(fin) - 1)])
                frozen_thresholds[arm] = PilotBindThresholds(
                    pooled_accept=th_pool,
                    pooled_forge=th_pool,
                    channel_accept={"sscd": th_sscd_null, "phys_lf": th_phys_null},
                    channel_forge={"sscd": th_sscd_null, "phys_lf": th_phys_null},
                )
                cal_diagnostics[arm] = {
                    "n_eligible_joint": len(fin),
                    "th_pooled": th_pool,
                    "th_sscd_null99": th_sscd_null,
                    "th_phys_null95": th_phys_null,
                }
        print(f"  [Cal {arm}] {cal_diagnostics[arm]}", flush=True)

    # Free cal PILs
    del cal_rel
    gc.collect()

    # =========================================================================
    # STAGE 2: Generate Disjoint test20 Releases & Same-Prompt Siblings
    # =========================================================================
    print(f"\n=== [Stage 2] Disjoint test20 Generation (N={args.n_test}) ===", flush=True)
    test_rel = generate_arm_releases(test_prompts, key_test, seed_base=2026121502)
    for arm in ARMS_ALL:
        print(f"  [Geom {arm:20s}] {test_rel[arm]['stats']}", flush=True)

    # Independent same-prompt sibling covers (shared across all arms)
    sib_rng = np.random.default_rng(2026121599)
    z_sib = sib_rng.standard_normal((args.n_test, 4, 64, 64)).astype(np.float32)
    test_siblings = ms.generate(test_prompts, z_sib, steps=50)

    def eval_condition(arm: str, pils, z_hat_override: Optional[np.ndarray] = None) -> Dict[str, Any]:
        ch = arm_channels[arm]
        z_hat = z_hat_override if z_hat_override is not None else ms.invert_plain_ddim(pils, bs=10)
        feats = extract_all_features(pils)
        verdicts = {"Watermarked": 0, "Forged": 0, "Unverified": 0, "Unwatermarked": 0}
        scores, rows = [], []
        th = frozen_thresholds[arm]
        for i in range(len(pils)):
            if arm in ("tripwire_appD", "dct_128"):
                res = ch.verify_blind(
                    z_hat[i],
                    key_test,
                    query_emb=feats["sscd"][i] if arm == "dct_128" else None,
                    query_bits=feats["sb128"][i] if arm == "tripwire_appD" else None,
                    Q128=Q128 if arm == "dct_128" else None,
                    p_j=p_j_appD if arm == "tripwire_appD" else None,
                    threshold=th,
                )
                v = res["verdict"]
                verdicts[v] += 1
                sc = float(res.get("score_eff", float("-inf")))
                scores.append(sc)
                rows.append({"verdict": v, "sign": res["sign_detected"], "ecc": res["ecc_decoded"], "score": sc if math.isfinite(sc) else None})
            else:
                mk = "k1" if arm == "pilotbind_k1_sscd" else "k4"
                res = verify_pilotbind_blind(z_hat[i], key_test, ch, feats[mk][i], thresholds=th)
                v = res["verdict"]
                verdicts[v] += 1
                sc = float(res.get("rho_pooled", float("-inf"))) if res["sign_detected"] else float("-inf")
                scores.append(sc)
                rows.append({
                    "verdict": v,
                    "reason": res.get("reason"),
                    "sign": res["sign_detected"],
                    "Z_abs_all": res.get("Z_abs_all"),
                    "Z_abs_shell": res.get("Z_abs_shell"),
                    "rho_pooled": sc if math.isfinite(sc) else None,
                    "se_pooled": res.get("se_pooled") if res.get("se_pooled") is not None and math.isfinite(res.get("se_pooled")) else None,
                    "rho_hat": {k: (vv if math.isfinite(vv) else None) for k, vv in res.get("rho_hat", {}).items()},
                    "local_heatmap": res.get("local_heatmap"),
                })
        n = len(pils)
        return {
            "n": n,
            "accept_rate": verdicts["Watermarked"] / n,
            "forged_rate": verdicts["Forged"] / n,
            "unverified_rate": verdicts["Unverified"] / n,
            "unwatermarked_rate": verdicts["Unwatermarked"] / n,
            "verdicts": verdicts,
            "scores": scores,
            "rows": rows,
            "z_hat": z_hat,
        }

    # =========================================================================
    # STAGE 3: Benign Suite (Clean + Dist9 + VAE-RT + Regen06) & Non-Imprint Attacks
    # =========================================================================
    print(f"\n=== [Stage 3] Benign Suite (12 conds) & Non-Imprint Attacks (4 conds) ===", flush=True)
    core_results: Dict[str, Dict[str, Any]] = {arm: {} for arm in ARMS_ALL}
    z_clean_cache: Dict[str, np.ndarray] = {}

    for arm in ARMS_ALL:
        rel_pils = test_rel[arm]["rel_pils"]
        # 12 benign conditions
        for c_idx, cond in enumerate(BENIGN_ALL):
            if cond == "clean":
                q_pils = rel_pils
            elif cond == "vae_rt":
                q_pils = ms.vae_roundtrip(rel_pils)
            elif cond == "regen_s06":
                q_pils = ms.regen_s06(rel_pils, base_seed=55000)
            else:
                q_pils = [apply_distortion(rel_pils[i], cond, seed=60000 + c_idx * 100 + i) for i in range(args.n_test)]
            ev = eval_condition(arm, q_pils)
            if cond == "clean":
                z_clean_cache[arm] = ev["z_hat"]
            core_results[arm][cond] = {k: v for k, v in ev.items() if k not in ("z_hat", "scores")}
            core_results[arm][cond]["_scores"] = [x if math.isfinite(x) else None for x in ev["scores"]]

        # Pool Dist9 and Tripwire-5
        d9_w = sum(core_results[arm][c]["verdicts"]["Watermarked"] for c in DIST_9)
        d9_f = sum(core_results[arm][c]["verdicts"]["Forged"] for c in DIST_9)
        d9_u = sum(core_results[arm][c]["verdicts"]["Unverified"] for c in DIST_9)
        d9_n = len(DIST_9) * args.n_test
        tw5_w = sum(core_results[arm][c]["verdicts"]["Watermarked"] for c in TRIPWIRE_5)
        tw5_n = len(TRIPWIRE_5) * args.n_test
        core_results[arm]["DIST9_POOLED"] = {"n": d9_n, "accept_rate": d9_w / d9_n, "benign_ffr": d9_f / d9_n, "unverified_rate": d9_u / d9_n}
        core_results[arm]["TW5_POOLED"] = {"n": tw5_n, "accept_rate": tw5_w / tw5_n}

        # Non-Imprint attacks from clean inverted latent
        z_cln = z_clean_cache[arm]
        # 1) Cross-Prompt Reprompt SD 2.1
        rp_pils = ms.generate(test_reprompts, z_cln, steps=50)
        ev_rp = eval_condition(arm, rp_pils)
        core_results[arm]["reprompt_sd21"] = {k: v for k, v in ev_rp.items() if k not in ("z_hat", "scores")}

        # 2) Full ScrubMag, 3) Shell-Scrub (r>=24), 4) Reflect05 (in native domain!)
        is_dct_arm = arm != "tripwire_appD"
        r_grid = arm_channels["pilotbind_k4_full"].radii
        shell_m = r_grid >= 24.0
        atk_rng = np.random.default_rng(77000)

        z_scrub_full, z_scrub_shell, z_ref05 = [], [], []
        for i in range(args.n_test):
            w = latent_to_dct(z_cln[i]) if is_dct_arm else z_cln[i].ravel().astype(np.float64)
            sgn = np.where(w < 0.0, -1.0, 1.0)
            w_sf = sgn * np.abs(atk_rng.standard_normal(w.size))
            z_scrub_full.append((dct_to_latent(w_sf) if is_dct_arm else w_sf.reshape(4, 64, 64)).astype(np.float32))

            w_dct = latent_to_dct(z_cln[i])
            w_sh = w_dct.copy()
            w_sh[shell_m] = np.where(w_sh[shell_m] < 0.0, -1.0, 1.0) * np.abs(atk_rng.standard_normal(int(np.sum(shell_m))))
            z_scrub_shell.append(dct_to_latent(w_sh).astype(np.float32))

            # Reflect 50% of magnitudes
            from pilotbind.baselines import quantile_flip

            w_r = w.copy()
            fl_m = atk_rng.random(w.size) < 0.5
            w_r[fl_m] = sgn[fl_m] * quantile_flip(np.abs(w_r[fl_m]))
            z_ref05.append((dct_to_latent(w_r) if is_dct_arm else w_r.reshape(4, 64, 64)).astype(np.float32))

        for aname, z_atk in [
            ("scrub_mag_full", np.stack(z_scrub_full, axis=0)),
            ("scrub_mag_shell_r24", np.stack(z_scrub_shell, axis=0)),
            ("reflect05", np.stack(z_ref05, axis=0)),
        ]:
            a_pils = ms.generate(test_prompts, z_atk, steps=50)
            ev_a = eval_condition(arm, a_pils)
            core_results[arm][aname] = {k: v for k, v in ev_a.items() if k not in ("z_hat", "scores")}

        print(
            f"  [Core {arm:20s}] Clean={core_results[arm]['clean']['accept_rate']*100:5.1f}% "
            f"(FFR={core_results[arm]['clean']['forged_rate']*100:4.1f}%) | "
            f"TW5={core_results[arm]['TW5_POOLED']['accept_rate']*100:5.1f}% | "
            f"Dist9={core_results[arm]['DIST9_POOLED']['accept_rate']*100:5.1f}% "
            f"(FFR={core_results[arm]['DIST9_POOLED']['benign_ffr']*100:4.1f}%) | "
            f"JPEG25={core_results[arm]['jpeg25']['accept_rate']*100:5.1f}% | "
            f"Blur3={core_results[arm]['blur3']['accept_rate']*100:5.1f}% | "
            f"RP={core_results[arm]['reprompt_sd21']['accept_rate']*100:4.1f}% | "
            f"ScrubF={core_results[arm]['scrub_mag_full']['accept_rate']*100:4.1f}% | "
            f"ScrubSh={core_results[arm]['scrub_mag_shell_r24']['accept_rate']*100:4.1f}%",
            flush=True,
        )

    # =========================================================================
    # STAGE 4: Local 12.5% Semantic Tampering (2/16 Cells Swapped -> Blind 4x4 Heatmap!)
    # =========================================================================
    print(f"\n=== [Stage 4] Local Semantic Tampering (12.5% Area, 2/16 Cells, N={args.n_test}) ===", flush=True)
    tamper_rng = np.random.default_rng(88000)
    swap_pairs = [tuple(sorted(int(x) for x in tamper_rng.choice(16, size=2, replace=False))) for _ in range(args.n_test)]
    local_tamper_results: Dict[str, Any] = {}

    for arm in ("tripwire_appD", "dct_128", "pilotbind_k4_full"):
        rel_pils = test_rel[arm]["rel_pils"]
        tamp_pils = [apply_local_cell_tamper(rel_pils[i], test_cross_covers[i], swap_pairs[i])[0] for i in range(args.n_test)]
        ev_t = eval_condition(arm, tamp_pils)
        res_entry: Dict[str, Any] = {
            "n": args.n_test,
            "global_verdicts": ev_t["verdicts"],
            "global_accept_rate": ev_t["accept_rate"],
        }
        if arm == "pilotbind_k4_full":
            cell_aurocs, top2_hits, min_tamp_list, min_clean_list = [], 0, [], []
            clean_rows = core_results[arm]["clean"]["rows"]
            for i, row in enumerate(ev_t["rows"]):
                hm = row.get("local_heatmap")
                hm_cln = clean_rows[i].get("local_heatmap")
                if hm is None:
                    continue
                swapped = set(swap_pairs[i])
                # Lower rho = more tampered, so negate for tamper detection AUROC
                pos_tamp = [-hm[c] for c in swapped]
                neg_intact = [-hm[c] for c in range(16) if c not in swapped]
                cell_aurocs.append(compute_auroc(pos_tamp, neg_intact))
                lowest2 = set(np.argsort(hm)[:2].tolist())
                top2_hits += len(lowest2 & swapped)
                min_tamp_list.append(float(min(hm)))
                if hm_cln is not None:
                    min_clean_list.append(float(min(hm_cln)))
            res_entry.update({
                "cell_localization_auroc_mean": float(np.mean(cell_aurocs)),
                "top2_cell_recall": float(top2_hits / (2.0 * max(len(cell_aurocs), 1))),
                "tamper_vs_clean_min_cell_auroc": compute_auroc([-x for x in min_tamp_list], [-x for x in min_clean_list]),
                "mean_min_cell_tampered": float(np.mean(min_tamp_list)),
                "mean_min_cell_clean": float(np.mean(min_clean_list)),
            })
        local_tamper_results[arm] = res_entry
        print(f"  [LocalTamper {arm:20s}] {res_entry}", flush=True)

    # =========================================================================
    # STAGE 5: Live 150-Step Adam Imprint (Same-Prompt Sibling + Cross-COCO, N=10)
    # =========================================================================
    imp_pos = list(range(args.n_imprint // 2)) + list(range(half_t, half_t + args.n_imprint // 2))
    print(f"\n=== [Stage 5] Live 150-Step Adam Imprint (N={len(imp_pos)}, pos={imp_pos}) ===", flush=True)
    imprint_results: Dict[str, Dict[str, Any]] = {arm: {} for arm in IMPRINT_ARMS}
    cross_imprint_pils: Dict[str, List[Any]] = {}

    for arm in IMPRINT_ARMS:
        z_tgts = z_clean_cache[arm][imp_pos]
        for sname, covs in [
            ("sibling_imprint_150", [test_siblings[k] for k in imp_pos]),
            ("cross_imprint_150", [test_cross_covers[k] for k in imp_pos]),
        ]:
            t0 = time.perf_counter()
            imp_pils, imp_losses = ms.run_live_imprint_150(covs, z_tgts, bs=5)
            lpips_cov = ms.lpips_pair(covs, imp_pils)
            ev_imp = eval_condition(arm, imp_pils)
            if sname == "cross_imprint_150":
                cross_imprint_pils[arm] = imp_pils
            imprint_results[arm][sname] = {
                "n": len(imp_pos),
                "accept_rate": ev_imp["accept_rate"],
                "forged_rate": ev_imp["forged_rate"],
                "verdicts": ev_imp["verdicts"],
                "mean_post_loss": float(np.mean(imp_losses)),
                "mean_cover_lpips": float(np.mean(lpips_cov)),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "rows": ev_imp["rows"],
            }
            print(
                f"  [Imprint {arm:20s} | {sname:19s}] Accept={ev_imp['verdicts']['Watermarked']}/{len(imp_pos)} "
                f"({ev_imp['accept_rate']*100:5.1f}%) | Forged={ev_imp['verdicts']['Forged']}/{len(imp_pos)} | "
                f"loss={np.mean(imp_losses):.3f} | cover_LPIPS={np.mean(lpips_cov):.3f}",
                flush=True,
            )

    # =========================================================================
    # STAGE 6: Adaptive White-Box 40-Step PGD WITHOUT PC + Lipschitz Certificate Audit
    # =========================================================================
    print(f"\n=== [Stage 6] Adaptive White-Box 40-Step PGD WITHOUT PC (N={len(imp_pos)}) ===", flush=True)
    pgd_results: Dict[str, Dict[str, Any]] = {}
    pgd_specs = [
        ("tripwire_appD", "dinov2_sembind"),
        ("dct_128", "sscd_only"),
        ("pilotbind_k1_sscd", "sscd_only"),
        ("pilotbind_k4_full", "sscd_only"),
        ("pilotbind_k4_full", "joint_k4"),
    ]
    for arm, atk_mode in pgd_specs:
        key_tag = f"{arm}__{atk_mode}"
        pgd_results[key_tag] = {}
        src_imps = cross_imprint_pils[arm]
        tgt_rels = [test_rel[arm]["rel_pils"][k] for k in imp_pos]
        for eps_255 in (4, 8, 12):
            adv_pils = []
            lip_violations = 0
            lip_realized, lip_bounds = [], []
            for j in range(len(imp_pos)):
                adv = ms.run_adaptive_pgd(
                    src_imps[j], tgt_rels[j], eps_255=eps_255, mode=atk_mode, steps=40,
                    dino_reducer_cls=dino_red_cls, dino_reducer_cell=dino_red_cell,
                )
                adv_pils.append(adv)
                if atk_mode == "joint_k4":
                    v_s, _, r_s = physical_lf_raw_and_descriptor(np.asarray(src_imps[j]), grid=16)
                    v_t, _, _ = physical_lf_raw_and_descriptor(np.asarray(tgt_rels[j]), grid=16)
                    v_a, _, _ = physical_lf_raw_and_descriptor(np.asarray(adv), grid=16)
                    bnd = lipschitz_certified_upper_bound(float(np.dot(v_s, v_t)), r_s, eps_255 / 255.0, grid=16)
                    real = float(np.dot(v_a, v_t))
                    if real > bnd + 1e-5:
                        lip_violations += 1
                    lip_realized.append(real)
                    lip_bounds.append(bnd)

            ev_pgd = eval_condition(arm, adv_pils)
            entry = {
                "n": len(imp_pos),
                "bypass_no_pc": ev_pgd["verdicts"]["Watermarked"],
                "bypass_rate_no_pc": ev_pgd["accept_rate"],
                "forged_no_pc": ev_pgd["verdicts"]["Forged"],
                "verdicts": ev_pgd["verdicts"],
            }
            if atk_mode == "joint_k4":
                entry.update({
                    "lipschitz_violations": lip_violations,
                    "phys_cos_realized_mean": float(np.mean(lip_realized)),
                    "phys_cos_certified_ub_mean": float(np.mean(lip_bounds)),
                })
            pgd_results[key_tag][f"eps_{eps_255}"] = entry
            extra = (
                f" | PhysReal={np.mean(lip_realized):.3f} <= CertUB={np.mean(lip_bounds):.3f} (viol={lip_violations})"
                if atk_mode == "joint_k4"
                else ""
            )
            print(
                f"  [PGD-NoPC {key_tag:30s} | eps={eps_255:2d}/255] Bypass={ev_pgd['verdicts']['Watermarked']}/{len(imp_pos)} "
                f"({ev_pgd['accept_rate']*100:5.1f}%){extra}",
                flush=True,
            )

    # =========================================================================
    # STAGE 7: Natural-Photo Null-100 Real COCO FPR Audit
    # =========================================================================
    print(f"\n=== [Stage 7] Natural-Photo Null-{args.n_null} FPR Audit ===", flush=True)
    null_dir = assets / "null_2000_disjoint"
    null_files = sorted([p for p in null_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])[: args.n_null]
    null_pils = [Image.open(p).convert("RGB").resize((512, 512), Image.BICUBIC) for p in null_files]
    z_hat_null = ms.invert_plain_ddim(null_pils, bs=10)
    null_results = {}
    for arm in ARMS_ALL:
        ev_n = eval_condition(arm, null_pils, z_hat_override=z_hat_null)
        null_results[arm] = {"n": len(null_pils), "verdicts": ev_n["verdicts"], "accept_fp": ev_n["verdicts"]["Watermarked"]}
        print(f"  [Null-{len(null_pils)} {arm:20s}] {ev_n['verdicts']}", flush=True)

    # Save visual montage comparing Pass-1 vs Pass-2 across arms on first 4 test prompts
    try:
        from PIL import Image, ImageDraw

        tile = 256
        cols = 6  # Draft, Tripwire, DCT-128, PilotBind-K1, PilotBind-K4, PilotBind-Fast15
        rows_n = min(4, args.n_test)
        canvas = Image.new("RGB", (cols * tile, rows_n * tile + 32), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        headers = ["Pass-1 Draft", "Tripwire AppD", "DCT-128", "PilotBind K=1", "PilotBind K=4", "PilotBind Fast15"]
        for c, htxt in enumerate(headers):
            draw.text((c * tile + 10, 8), htxt, fill=(0, 0, 0))
        for r in range(rows_n):
            imgs_r = [
                test_rel["pilotbind_k4_full"]["draft_pils"][r],
                test_rel["tripwire_appD"]["rel_pils"][r],
                test_rel["dct_128"]["rel_pils"][r],
                test_rel["pilotbind_k1_sscd"]["rel_pils"][r],
                test_rel["pilotbind_k4_full"]["rel_pils"][r],
                test_rel["pilotbind_k4_fast15"]["rel_pils"][r],
            ]
            for c, im in enumerate(imgs_r):
                canvas.paste(im.resize((tile, tile), Image.BICUBIC), (c * tile, 32 + r * tile))
        canvas.save(out_dir / "pass1_vs_pass2_montage.jpg", quality=92)
    except Exception as exc:
        print(f"  [Warn] Montage skipped: {exc}", flush=True)

    summary = {
        "host": "196",
        "gpu": gpu_desc,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "n_cal": args.n_cal,
        "n_test": args.n_test,
        "n_imprint": len(imp_pos),
        "n_null": len(null_pils),
        "cal_indices": cal_indices,
        "test_indices": test_indices,
        "imprint_pos": imp_pos,
        "calibration": cal_diagnostics,
        "geometry": {arm: test_rel[arm]["stats"] for arm in ARMS_ALL},
        "core": core_results,
        "local_tamper": local_tamper_results,
        "imprint": imprint_results,
        "pgd_no_pc": pgd_results,
        "null": null_results,
    }
    out_json = out_dir / "sd21_pilot_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ALL DONE in {summary['elapsed_sec']}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
