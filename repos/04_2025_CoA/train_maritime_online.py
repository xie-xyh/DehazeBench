#!/usr/bin/env python3
"""CoA (CVPR 2025) MaritimeHazeV2 end-to-end training script.

Does NOT modify any upstream CoA files (`Teacher.py`, `KD.py`, `EMA.py`, `model/*`, `loss/*`, `CLIP/*`).

Implements the faithful 3-stage Compression-and-Adaptation pipeline on MaritimeHazeV2
(`synthetic/train`: 4,635 clear + DAv2-Large depth with online `M6_maritime_wide_online` physics haze;
 `real_hazy/train`: 356 unpaired real maritime hazy images), with upstream bug fixes:
  - Avoids importing `CLIP/clip_score_.py` directly (which eagerly loads unused `RN101` at import time
    and runs a slow Python loop over batch items); implements vectorized batched CLIP ViT-B/32 loss
    with exact `similarity = (100 * norm(E_img) @ norm(E_txt).T).softmax(-1); loss = similarity[:, 0].mean()`.
  - Passes unnormalized `[0, 1]` hazy images (instead of CLIP-normalized inputs) into VGG19 ContrastLoss,
    plus `denom_floor=0.05, max_layer_ratio=4.0` (matching BasicSR 020a) to prevent spikes on identity pairs.
  - Device-agnostic exact DEConv reparameterization (`Student` -> `Student_x`, 1.69M), fixing upstream
    `torch.cuda.FloatTensor` hardcoding and dict-order assumptions, with numerical equivalence check.
  - OpenCV `fork()` deadlock guard (`cv2.setNumThreads(0)` + `cv2.ocl.setUseOpenCL(False)`).
  - Runs `Student` in FP32 (upstream `Conv2d_cd/hd/vd` allocate `torch.cuda.FloatTensor` inside `get_weight()`);
    supports `bf16` AMP for the 52.83M `Teacher` backbone (losses always computed in FP32).
  - Zero-leakage Stage-3 CLIP-LIT prompt learning (`haze_prompt.pth`) on `real_hazy/train` vs
    `synthetic/train/gt` when official `haze_prompt.pth` is not provided (exact `[2, 77, 512]` format).

Stages (`--stage all|teacher|kd|prompt|ema|reparam|eval`):
  1. `teacher`: Res2Net-101 `Teacher` (52.83M, ImageNet init), official `100k` steps @ `bs=24, crop=256`,
     `0.8*L1 + 0.2*(1 - SSIM) + 0.05*VGG19_Contrast`, `Adam(1e-4 -> 1e-6, cosine)`.
  2. `kd`: Multi-branch DEConv `Student` distilled from frozen `Teacher`, official `100k` steps @ `bs=24, crop=256`,
     `1.0*FA + 0.8*L1 + 0.2*(1 - SSIM) + 0.05*VGG19_Contrast`, `Adam(1e-4 -> 1e-6, cosine)`.
  3. `prompt`: CLIP-LIT 16-token maritime prompt pair (`[hazy, clear]`) on frozen ViT-B/32 (~30s).
  4. `ema`: Mean-Teacher EMA real-domain adaptation on `real_hazy/train` (356 imgs cycled for exact
     step alignment), official `20k` steps @ `bs=24, crop=256`, `Adam(1e-7 -> 1e-8, cosine)`,
     `1.0*L1(student, ema_teacher) + 0.5*L_clip(student, text_features)`, updating EMA teacher every
     `1,000` steps with `alpha=0.95`.
  5. `reparam`: Convert `Student`, `EMA` (best PSNR), `EMA_best_clip`, and `EMA_final` -> `Student_x` (1.69M).
  6. `eval`: Strict FP32 full-res evaluation (`pad_mult=16`, feathered overlap tiling matching
     `zeroshot_eval/common.py`) on frozen `syn_val (584)`, `syn_test (583)`, `real_val (47)`, `real_test (47)`.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import datetime
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as TT
from einops.layers.torch import Rearrange
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import VGG19_Weights

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from loss.Feature_alignment import FA
from loss.SSIM import SSIM as OfficialSSIM
from model.Student import Student
from model.Student_x import Student_x
from model.Teacher import Teacher
from swanlab_schema import (
    PRIMARY_ARM_PRIORITY,
    UNIFIED_LOG_FREQ,
    UNIFIED_VAL_FREQ,
    VIS_VAL_REAL,
    VIS_VAL_SYN,
    format_final_eval,
    format_train_log,
    format_val_log,
)
from maritime_synth import (
    CLIP_MEAN,
    CLIP_STD,
    DEFAULT_020A_PRIORS_JSON,
    DEFAULT_020A_SYNTH_KWARGS,
    get_synth_preset,
    resolve_real_data_root,
    OnlineMaritimeHazePairDataset,
    PairedMaritimeEvalDataset,
    UnpairedRealHazyDataset,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_SSIM_WIN_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


# ---------------------------------------------------------------------------
# Utilities (logging, seeding, fork safety, CSV, atomic save, EMA, LR)
# ---------------------------------------------------------------------------

def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("coa_mhv2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def make_worker_init_fn(base_seed: int):
    def _init_fn(worker_id: int) -> None:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
        w_seed = (base_seed + worker_id * 10007 + int.from_bytes(os.urandom(4), "little")) % (2**32)
        random.seed(w_seed)
        np.random.seed(w_seed)
        torch.manual_seed(w_seed)

    return _init_fn


def amp_autocast(enabled: bool, dtype: torch.dtype):
    if not enabled:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True, dtype=dtype)
    return torch.cuda.amp.autocast(enabled=True, dtype=dtype)


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def get_git_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def clean_state_dict(sd: Dict[str, torch.Tensor]) -> OrderedDict:
    return OrderedDict((k.replace("module.", ""), v.detach().cpu().clone()) for k, v in sd.items())


def append_csv(path: Path, row: Dict[str, object], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        if write_header:
            w.writeheader()
        w.writerow(row)


def trim_csv_after_step(path: Path, step_col: str, max_step: int, logger: logging.Logger) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames or step_col not in fieldnames:
            return
        rows = list(reader)
    kept, dropped = [], 0
    for r in rows:
        try:
            sv = int(float(r[step_col]))
        except (TypeError, ValueError):
            kept.append(r)
            continue
        if sv <= max_step:
            kept.append(r)
        else:
            dropped += 1
    if dropped > 0:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(kept)
        os.replace(tmp, path)
        logger.info(f"[CSV] Trimmed {dropped} row(s) with {step_col}>{max_step} from {path.name}")


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema_model.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(src.to(v.dtype), alpha=1.0 - decay)
            else:
                v.copy_(src)


def get_warmup_cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, end_lr: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * float(step) / float(max(1, warmup_steps))
    denom = max(1, total_steps - max(0, warmup_steps))
    prog = min(max(float(step - max(0, warmup_steps)) / float(denom), 0.0), 1.0)
    return end_lr + 0.5 * (base_lr - end_lr) * (1.0 + math.cos(math.pi * prog))


def unnorm_clip(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CLIP_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    if x.ndim == 3:
        mean = mean.squeeze(0)
        std = std.squeeze(0)
    return (x * std + mean).clamp(0.0, 1.0)


def build_teacher(device: torch.device, logger: logging.Logger) -> Teacher:
    """Instantiate upstream `Teacher()` with cwd pinned to `THIS_DIR` so relative Res2Net101 load works."""
    res2_path = THIS_DIR / "model" / "imagenet_model" / "res2net101_v1b_26w_4s-0812c246.pth"
    if not res2_path.is_file():
        raise FileNotFoundError(
            f"Missing ImageNet Res2Net101 backbone expected by upstream Teacher.py: {res2_path}"
        )
    prev_cwd = os.getcwd()
    try:
        os.chdir(str(THIS_DIR))
        net = Teacher()
    finally:
        os.chdir(prev_cwd)
    logger.info(f"[Model] Loaded Teacher (Res2Net-101 ImageNet init from {res2_path.name})")
    return net.to(device)


# ---------------------------------------------------------------------------
# SwanLab Tracker
# ---------------------------------------------------------------------------

class SwanLabTracker:
    def __init__(self, args: argparse.Namespace, out_dir: Path, config: Dict[str, object], logger: logging.Logger) -> None:
        self.logger = logger
        self.enabled = bool(args.swanlab) and args.swanlab_mode != "disabled"
        self._swanlab = None
        self.run = None
        self.resumed_existing = False
        self.run_id_file = out_dir / "swanlab_run_id.txt"
        if not self.enabled:
            return
        try:
            import swanlab
        except ImportError as e:
            logger.warning(f"[SwanLab] Missing package ({e}); continuing without SwanLab.")
            self.enabled = False
            return
        self._swanlab = swanlab
        exp_name = args.swanlab_name.strip() or out_dir.name
        tags = [t.strip() for t in str(args.swanlab_tags).split(",") if t.strip()]

        def _kw(mode: str, allow_resume: bool) -> Dict[str, object]:
            d: Dict[str, object] = {
                "project": args.swanlab_project,
                "name": exp_name,
                "mode": mode,
                "config": config,
                "log_dir": str(out_dir / "swanlog"),
            }
            if tags:
                d["tags"] = tags
            if args.swanlab_workspace.strip():
                d["workspace"] = args.swanlab_workspace.strip()
            if args.swanlab_description.strip():
                d["description"] = args.swanlab_description.strip()
            if allow_resume:
                rid = args.swanlab_resume_id.strip()
                if not rid and args.resume != "none" and self.run_id_file.is_file():
                    rid = self.run_id_file.read_text(encoding="utf-8").strip()
                if rid:
                    d["resume"] = "must"
                    d["id"] = rid
            return d

        kw = _kw(args.swanlab_mode, allow_resume=True)
        try:
            self.run = swanlab.init(**kw)
            self.resumed_existing = bool(kw.get("resume") == "must")
            mode_used = args.swanlab_mode
        except Exception as e:
            if args.swanlab_mode == "online":
                logger.warning(f"[SwanLab] Online init failed ({e}); falling back to offline.")
                try:
                    self.run = swanlab.init(**_kw("offline", allow_resume=False))
                    mode_used = "offline"
                except Exception as e2:
                    logger.warning(f"[SwanLab] Offline fallback failed ({e2}); disabled.")
                    self.enabled = False
                    return
            else:
                logger.warning(f"[SwanLab] Init failed ({e}); disabled.")
                self.enabled = False
                return
        rid = getattr(self.run, "id", "") or ""
        if rid and mode_used == "online":
            self.run_id_file.write_text(str(rid) + "\n", encoding="utf-8")
        url = ""
        pub = getattr(self.run, "public", None)
        if pub is not None and getattr(pub, "cloud", None) is not None:
            url = getattr(pub.cloud, "experiment_url", "") or ""
        logger.info(
            f"[SwanLab] Initialized project={args.swanlab_project} name={exp_name} "
            f"mode={mode_used} id={rid} resumed={self.resumed_existing}" + (f" | url={url}" if url else "")
        )

    def log(self, data: Dict[str, object], step: Optional[int] = None) -> None:
        if not self.enabled or self._swanlab is None or not data:
            return
        try:
            if step is not None:
                self._swanlab.log(data, step=int(step))
            else:
                self._swanlab.log(data)
        except Exception as e:
            self.logger.warning(f"[SwanLab] log(step={step}) skipped: {e}")

    def log_images(self, key: str, img_paths: List[Path], step: Optional[int] = None, max_items: int = 4) -> None:
        if not self.enabled or self._swanlab is None:
            return
        imgs = [self._swanlab.Image(str(p), caption=p.stem) for p in img_paths[:max_items] if p.is_file()]
        if imgs:
            self.log({key: imgs if len(imgs) > 1 else imgs[0]}, step=step)

    def finish(self, state: str = "success", error: Optional[str] = None) -> None:
        if not self.enabled or self._swanlab is None:
            return
        try:
            if state == "crashed" and error:
                self._swanlab.finish(state="crashed", error=error[:500])
            else:
                self._swanlab.finish(state=state)
        except Exception as e:
            self.logger.warning(f"[SwanLab] finish() warning: {e}")


# ---------------------------------------------------------------------------
# Safe VGG19 ContrastLoss (matching official CoA + 020a identity guard)
# ---------------------------------------------------------------------------

class SafeVGG19ContrastLoss(nn.Module):
    """Exact VGG19 multi-layer contrastive loss (`loss/cr.py`) with device-safety & identity floor."""

    def __init__(self, device: torch.device, denom_floor: float = 0.05, max_layer_ratio: float = 4.0) -> None:
        super().__init__()
        feats = models.vgg19(weights=VGG19_Weights.DEFAULT).features
        self.slices = nn.ModuleList([
            nn.Sequential(*[feats[i] for i in range(0, 2)]),
            nn.Sequential(*[feats[i] for i in range(2, 7)]),
            nn.Sequential(*[feats[i] for i in range(7, 12)]),
            nn.Sequential(*[feats[i] for i in range(12, 21)]),
            nn.Sequential(*[feats[i] for i in range(21, 30)]),
        ]).to(device).eval()
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))
        self.weights = (1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 1.0)
        self.denom_floor = float(denom_floor)
        self.max_layer_ratio = float(max_layer_ratio)

    def _extract(self, x: torch.Tensor) -> List[torch.Tensor]:
        h = (x.float() - self.mean) / self.std
        out = []
        for s in self.slices:
            h = s(h)
            out.append(h)
        return out

    def forward(self, pred_01: torch.Tensor, gt_01: torch.Tensor, hazy_01: torch.Tensor) -> torch.Tensor:
        a_vgg = self._extract(pred_01)
        with torch.no_grad():
            p_vgg = self._extract(gt_01)
            n_vgg = self._extract(hazy_01)
        loss = torch.zeros((), device=pred_01.device, dtype=torch.float32)
        for w, af, pf, nf in zip(self.weights, a_vgg, p_vgg, n_vgg):
            d_ap = F.l1_loss(af, pf)
            d_an = F.l1_loss(af, nf).clamp_min(self.denom_floor)
            ratio = (d_ap / d_an).clamp_max(self.max_layer_ratio)
            loss = loss + w * ratio
        return loss


# ---------------------------------------------------------------------------
# Exact device-agnostic DEConv reparameterization (Student -> Student_x)
# ---------------------------------------------------------------------------

def _convert_cdc(w: torch.Tensor) -> torch.Tensor:
    shape = w.shape
    wf = Rearrange("c_out c_in k1 k2 -> c_out c_in (k1 k2)")(w.float())
    out = wf.clone()
    out[:, :, 4] = wf[:, :, 4] - wf.sum(dim=2)
    return Rearrange("c_out c_in (k1 k2) -> c_out c_in k1 k2", k1=shape[2], k2=shape[3])(out)


def _convert_hdc(w: torch.Tensor) -> torch.Tensor:
    shape = w.shape
    out = torch.zeros((shape[0], shape[1], 9), dtype=torch.float32, device=w.device)
    wf = w.float()
    out[:, :, [0, 3, 6]] = wf[:, :, :]
    out[:, :, [2, 5, 8]] = -wf[:, :, :]
    return Rearrange("c_out c_in (k1 k2) -> c_out c_in k1 k2", k1=shape[2], k2=shape[2])(out)


def _convert_vdc(w: torch.Tensor) -> torch.Tensor:
    shape = w.shape
    out = torch.zeros((shape[0], shape[1], 9), dtype=torch.float32, device=w.device)
    wf = w.float()
    out[:, :, [0, 1, 2]] = wf[:, :, :]
    out[:, :, [6, 7, 8]] = -wf[:, :, :]
    return Rearrange("c_out c_in (k1 k2) -> c_out c_in k1 k2", k1=shape[2], k2=shape[2])(out)


def _convert_adc(w: torch.Tensor) -> torch.Tensor:
    shape = w.shape
    wf = Rearrange("c_out c_in k1 k2 -> c_out c_in (k1 k2)")(w.float())
    out = wf - wf[:, :, [3, 0, 1, 6, 4, 2, 7, 8, 5]]
    return Rearrange("c_out c_in (k1 k2) -> c_out c_in k1 k2", k1=shape[2], k2=shape[3])(out)


def reparam_student_state_dict(sd: Dict[str, torch.Tensor]) -> OrderedDict:
    """Fold 5-branch DEConv (`conv1_1..conv1_5`) into single 3x3 conv strictly loadable by `Student_x`."""
    cleaned = clean_state_dict(sd)
    groups: Dict[str, Dict[str, torch.Tensor]] = {}
    out = OrderedDict()
    branch_tags = ("conv1_1.", "conv1_2.", "conv1_3.", "conv1_4.", "conv1_5.")
    for k, v in cleaned.items():
        matched = None
        for tag in branch_tags:
            if tag in k:
                matched = tag
                break
        if matched is None:
            out[k] = v
            continue
        prefix, suffix = k.split(matched, 1)
        groups.setdefault(prefix, {})[matched[:-1] + "." + suffix] = v

    def _pick(g: Dict[str, torch.Tensor], branch: str, kind: str) -> torch.Tensor:
        for cand in (f"{branch}.conv.{kind}", f"{branch}.{kind}"):
            if cand in g:
                return g[cand]
        raise KeyError(f"Missing {branch}.{kind} in keys {sorted(g.keys())}")

    for prefix, g in groups.items():
        w = (
            _convert_cdc(_pick(g, "conv1_1", "weight"))
            + _convert_hdc(_pick(g, "conv1_2", "weight"))
            + _convert_vdc(_pick(g, "conv1_3", "weight"))
            + _convert_adc(_pick(g, "conv1_4", "weight"))
            + _pick(g, "conv1_5", "weight").float()
        )
        b = (
            _pick(g, "conv1_1", "bias").float()
            + _pick(g, "conv1_2", "bias").float()
            + _pick(g, "conv1_3", "bias").float()
            + _pick(g, "conv1_4", "bias").float()
            + _pick(g, "conv1_5", "bias").float()
        )
        out[prefix + "weight"] = w.contiguous()
        out[prefix + "bias"] = b.contiguous()
    return out


def reparam_and_verify(src_pth: Path, dst_pth: Path, device: torch.device, logger: logging.Logger) -> Path:
    raw_sd = torch.load(src_pth, map_location="cpu")
    rep_sd = reparam_student_state_dict(raw_sd)
    atomic_torch_save(rep_sd, dst_pth)
    with torch.no_grad():
        m_src = Student().to(device).eval()
        m_src.load_state_dict(clean_state_dict(raw_sd), strict=True)
        m_dst = Student_x().to(device).eval()
        m_dst.load_state_dict(rep_sd, strict=True)
        x = torch.randn(1, 3, 128, 128, device=device)
        diff = float((m_src(x)[0] - m_dst(x)[0]).abs().max().item())
    n_p = sum(p.numel() for p in m_dst.parameters())
    logger.info(f"[Reparam] {src_pth.name} -> {dst_pth.name} ({n_p/1e6:.2f}M) | max_abs_diff={diff:.3e}")
    if diff > 5e-3:
        logger.warning(f"[Reparam] Unexpected max_abs_diff={diff:.3e} on {src_pth.name}!")
    del m_src, m_dst
    return dst_pth


# ---------------------------------------------------------------------------
# Metrics, tiling inference, strips, and plots
# ---------------------------------------------------------------------------

def calc_psnr_rgb(pred: torch.Tensor, gt: torch.Tensor) -> float:
    d = pred.float().clamp(0.0, 1.0) - gt.float().clamp(0.0, 1.0)
    mse = float(torch.mean(d * d).item())
    return 100.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)


def calc_ssim_rgb(pred: torch.Tensor, gt: torch.Tensor, window_size: int = 11) -> float:
    img1 = pred.float().clamp(0.0, 1.0)
    img2 = gt.float().clamp(0.0, 1.0)
    ch = img1.shape[1]
    key = (ch, str(img1.device), img1.dtype)
    win = _SSIM_WIN_CACHE.get(key)
    if win is None:
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
        g = g / g.sum()
        w2d = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
        win = w2d.expand(ch, 1, window_size, window_size).contiguous().to(device=img1.device, dtype=img1.dtype)
        _SSIM_WIN_CACHE[key] = win
    pad = window_size // 2
    mu1 = F.conv2d(img1, win, padding=pad, groups=ch)
    mu2 = F.conv2d(img2, win, padding=pad, groups=ch)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1_sq = F.conv2d(img1 * img1, win, padding=pad, groups=ch) - mu1_sq
    s2_sq = F.conv2d(img2 * img2, win, padding=pad, groups=ch) - mu2_sq
    s12 = F.conv2d(img1 * img2, win, padding=pad, groups=ch) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2.0 * mu1_mu2 + c1) * (2.0 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2))).mean().item())


def calc_upper_sky_b_minus_r(img_01: torch.Tensor) -> float:
    im = img_01[0] if img_01.ndim == 4 else img_01
    ht = max(1, im.shape[1] // 4)
    top = im[:, :ht, :].float().clamp(0.0, 1.0)
    return float((top[2].mean() - top[0].mean()).item())


@torch.no_grad()
def forward_coa_padded_or_tiled(
    model: nn.Module,
    x: torch.Tensor,
    pad_mult: int = 16,
    max_pixels_full: int = 3_500_000,
    tile_size: int = 1536,
    tile_overlap: int = 128,
) -> torch.Tensor:
    b, _, h, w = x.shape
    if h * w <= max_pixels_full:
        ph = (pad_mult - h % pad_mult) % pad_mult
        pw = (pad_mult - w % pad_mult) % pad_mult
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        out = model(xp)[0]
        return out[:, :, :h, :w].float().clamp(0.0, 1.0)

    ts = (tile_size // pad_mult) * pad_mult
    ov = min(tile_overlap, ts // 4)
    stride = ts - ov
    acc = torch.zeros((b, 3, h, w), device=x.device, dtype=torch.float32)
    w_acc = torch.zeros((1, 1, h, w), device=x.device, dtype=torch.float32)
    ys = list(range(0, max(1, h - ts + 1), stride))
    if ys[-1] + ts < h:
        ys.append(max(0, h - ts))
    xs = list(range(0, max(1, w - ts + 1), stride))
    if xs[-1] + ts < w:
        xs.append(max(0, w - ts))
    for y0 in ys:
        y1 = min(h, y0 + ts)
        for x0 in xs:
            x1 = min(w, x0 + ts)
            patch = x[:, :, y0:y1, x0:x1]
            ph_t, pw_t = patch.shape[2], patch.shape[3]
            pad_h = (pad_mult - ph_t % pad_mult) % pad_mult
            pad_w = (pad_mult - pw_t % pad_mult) % pad_mult
            pp = F.pad(patch, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else patch
            po = model(pp)[0][:, :, :ph_t, :pw_t].float()
            wy = torch.ones(ph_t, device=x.device)
            wx = torch.ones(pw_t, device=x.device)
            if y0 > 0 and ov > 0:
                wy[:ov] = torch.linspace(0.0, 1.0, ov, device=x.device)
            if y1 < h and ov > 0:
                wy[-ov:] = torch.linspace(1.0, 0.0, ov, device=x.device)
            if x0 > 0 and ov > 0:
                wx[:ov] = torch.linspace(0.0, 1.0, ov, device=x.device)
            if x1 < w and ov > 0:
                wx[-ov:] = torch.linspace(1.0, 0.0, ov, device=x.device)
            win = (wy[:, None] * wx[None, :]).view(1, 1, ph_t, pw_t).clamp_min(1e-3)
            acc[:, :, y0:y1, x0:x1] += po * win
            w_acc[:, :, y0:y1, x0:x1] += win
    return (acc / w_acc).clamp(0.0, 1.0)


def save_strip(tensors: Sequence[torch.Tensor], out_path: Path, max_width: int = 1920) -> None:
    panels = [(t[0] if t.ndim == 4 else t).detach().float().clamp(0.0, 1.0).cpu() for t in tensors]
    cat = torch.cat(panels, dim=2)
    rgb = (cat.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    h, w = rgb.shape[:2]
    if w > max_width:
        nh = max(1, int(round(h * max_width / float(w))))
        rgb = cv2.resize(rgb, (max_width, nh), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def run_synth_sanity(train_ds: OnlineMaritimeHazePairDataset, s_dir: Path, logger: logging.Logger, sw: Optional[SwanLabTracker]) -> None:
    sanity_dir = s_dir / "synth_sanity"
    sanity_json = s_dir / "synth_sanity.json"
    if sanity_json.is_file():
        return
    sanity_dir.mkdir(parents=True, exist_ok=True)
    dl1s, saved = [], []
    stride = max(1, len(train_ds.items) // 8)
    for i in range(min(8, len(train_ds.items))):
        lq_n, gt = train_ds[(i * stride) % len(train_ds.items)]
        lq_01 = unnorm_clip(lq_n)
        d = float((lq_01 - gt).abs().mean().item())
        dl1s.append(d)
        op = sanity_dir / f"pair_{i:02d}_dl1_{d:.3f}.png"
        save_strip([lq_01, gt], op, max_width=1280)
        saved.append(op)
    # Check non-repeating online synthesis
    a, _ = train_ds[0]
    b, _ = train_ds[0]
    rep = float((unnorm_clip(a) - unnorm_clip(b)).abs().mean().item())
    info = {
        "synth_method": train_ds.synth_method,
        "num_unique": len(train_ds.items),
        "crop_size": train_ds.crop_size,
        "mean_dl1": round(float(np.mean(dl1s)), 5),
        "repeat_diff": round(rep, 5),
    }
    sanity_json.write_text(json.dumps(info, indent=2), encoding="utf-8")
    logger.info(f"[SynthSanity] {info}")
    _ = sw  # Keep synth_sanity PNGs on disk only.


def plot_stage_curves(loss_csv: Path, val_csv: Path, out_png: Path, title: str, has_ema: bool = True) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        if loss_csv.is_file():
            sx, ly = [], []
            with open(loss_csv, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    sx.append(int(float(r["step"])))
                    ly.append(float(r["loss"]))
            if sx:
                axes[0].plot(sx, ly, label="total loss")
                axes[0].set_title(f"{title} Loss")
                axes[0].grid(True, alpha=0.3); axes[0].legend()
        if val_csv.is_file():
            vx, pr, pe = [], [], []
            with open(val_csv, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    vx.append(int(float(r["step"])))
                    pr.append(float(r["psnr_raw"]))
                    if has_ema and "psnr_ema" in r and r["psnr_ema"] != "":
                        pe.append(float(r["psnr_ema"]))
            if vx:
                axes[1].plot(vx, pr, "o--", label="raw PSNR")
                if pe:
                    axes[1].plot(vx[: len(pe)], pe, "s-", label="EMA PSNR")
                axes[1].set_title(f"{title} val_fast200 PSNR (dB)")
                axes[1].grid(True, alpha=0.3); axes[1].legend()
        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_png), dpi=130)
        plt.close(fig)
    except Exception:
        pass


@torch.no_grad()
def evaluate_paired(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    per_image_csv: Optional[Path] = None,
    sample_dir: Optional[Path] = None,
    max_samples_save: int = 8,
) -> Tuple[float, float]:
    model.eval()
    psnrs, ssims, rows = [], [], []
    for idx, (x, y, rels) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = forward_coa_padded_or_tiled(model, x)
        pv, sv = calc_psnr_rgb(pred, y), calc_ssim_rgb(pred, y)
        psnrs.append(pv); ssims.append(sv)
        name = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
        rows.append({"image": name, "psnr": round(pv, 4), "ssim": round(sv, 5)})
        if sample_dir is not None and idx < max_samples_save:
            save_strip([unnorm_clip(x), pred, y], sample_dir / f"{idx:02d}_{Path(name).stem}.png", max_width=1920)
    if per_image_csv is not None and rows:
        per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "psnr", "ssim"])
            w.writeheader(); w.writerows(rows)
    return float(np.mean(psnrs)), float(np.mean(ssims))


CLIP_PREPROC = TT.Compose([
    TT.Resize((224, 224), interpolation=TT.InterpolationMode.BICUBIC, antialias=True),
    TT.Normalize(CLIP_MEAN, CLIP_STD),
])


def batched_clip_haze_loss(clip_model, img_01: torch.Tensor, text_features_norm: torch.Tensor) -> torch.Tensor:
    """Exact batched equivalent of `CLIP/clip_score_.py::get_clip_score_from_feature`."""
    inp = CLIP_PREPROC(img_01.float().clamp(0.0, 1.0))
    img_f = clip_model.encode_image(inp).float()
    img_f = img_f / img_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    logits = 100.0 * (img_f @ text_features_norm.float().T)
    probs = logits.softmax(dim=-1)
    return probs[:, 0].mean()  # index 0 = hazy prompt, index 1 = clear prompt


@torch.no_grad()
def evaluate_real_hazy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    clip_model=None,
    text_features_norm: Optional[torch.Tensor] = None,
    per_image_csv: Optional[Path] = None,
    sample_dir: Optional[Path] = None,
    max_samples_save: int = 10,
    use_pyiqa: bool = False,
) -> Dict[str, float]:
    model.eval()
    iqa = {}
    if use_pyiqa:
        try:
            import pyiqa
            for mn in ("musiq", "niqe", "clipiqa"):
                try:
                    iqa[mn] = pyiqa.create_metric(mn, device=device)
                except Exception:
                    pass
        except ImportError:
            pass
    agg: Dict[str, List[float]] = {"mean_dl1": [], "delta_sky_br": [], "sky_br_in": [], "sky_br_out": []}
    if clip_model is not None and text_features_norm is not None:
        agg["clip_haze_prob"] = []
    for k in iqa:
        agg[k] = []
    rows = []
    for idx, (xn, xr, rels) in enumerate(loader):
        xn = xn.to(device, non_blocking=True)
        xr = xr.to(device, non_blocking=True)
        pred = forward_coa_padded_or_tiled(model, xn)
        dl1 = float((pred - xr).abs().mean().item())
        bri = calc_upper_sky_b_minus_r(xr)
        bro = calc_upper_sky_b_minus_r(pred)
        dbr = bro - bri
        name = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
        row: Dict[str, object] = {
            "image": name, "mean_dl1": round(dl1, 5),
            "sky_br_in": round(bri, 5), "sky_br_out": round(bro, 5), "delta_sky_br": round(dbr, 5),
        }
        agg["mean_dl1"].append(dl1); agg["sky_br_in"].append(bri)
        agg["sky_br_out"].append(bro); agg["delta_sky_br"].append(dbr)
        if clip_model is not None and text_features_norm is not None:
            cp = float(batched_clip_haze_loss(clip_model, pred, text_features_norm).item())
            row["clip_haze_prob"] = round(cp, 5)
            agg["clip_haze_prob"].append(cp)
        for k, fn in iqa.items():
            try:
                v = float(fn(pred).item())
                row[k] = round(v, 4); agg[k].append(v)
            except Exception:
                row[k] = ""
        rows.append(row)
        if sample_dir is not None and idx < max_samples_save:
            safe = name.replace("/", "__")
            save_strip([xr, pred], sample_dir / f"{idx:02d}_{Path(safe).stem}.png", max_width=1920)
    if per_image_csv is not None and rows:
        per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    return {k: round(float(np.mean(v)), 5) for k, v in agg.items() if v}


def make_m6_loader(args: argparse.Namespace, batch_size: int, crop_size: int, seed_off: int, device: torch.device):
    dr = Path(args.data_root)
    ds = OnlineMaritimeHazePairDataset(
        dataroot_gt=str(dr / "synthetic" / "train" / "gt"),
        dataroot_depth=str(dr / "synthetic" / "train" / "depth"),
        meta_info_file=str(dr / "synthetic" / "meta_info_train.txt"),
        priors_json=args.priors_json,
        synth_method=args.synth_method,
        synth_kwargs=dict(args.synth_kwargs),
        resize_short_side_range=(args.resize_short_min, args.resize_short_max),
        max_synth_long_side=1600,
        crop_size=crop_size,
        use_hflip=True,
        use_rot=False,
        input_norm="clip",
        enlarge_ratio=10,
    )
    dl = DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
        worker_init_fn=make_worker_init_fn(args.seed + seed_off),
    )
    return ds, dl


def make_val_loaders(args: argparse.Namespace, device: torch.device):
    dr = Path(args.data_root)
    vm = dr / "synthetic" / args.val_meta
    syn_ds = PairedMaritimeEvalDataset(
        dataroot_lq=str(dr / "synthetic" / "val" / args.lq_subdir),
        dataroot_gt=str(dr / "synthetic" / "val" / "gt"),
        meta_info_file=str(vm) if vm.exists() else None,
        input_norm="clip",
        max_samples=args.val_max_samples,
    )
    syn_dl = DataLoader(syn_ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))
    real_ds = UnpairedRealHazyDataset(root=str(Path(args.real_data_root) / "val"), crop_size=None, train=False, input_norm="clip")
    if args.val_max_samples is not None and args.val_max_samples > 0:
        real_ds.paths = real_ds.paths[: args.val_max_samples]
    real_dl = DataLoader(real_ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))
    return syn_dl, real_dl


# ---------------------------------------------------------------------------
# Stage 1: Teacher (Res2Net-101, 52.83M)
# ---------------------------------------------------------------------------

def run_stage1_teacher(
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    vgg_cr: SafeVGG19ContrastLoss,
    sw: Optional[SwanLabTracker],
) -> Path:
    s1 = out_dir / "stage1_teacher"
    vis_dir = s1 / "val_samples"
    fw = out_dir / "final_weights"
    res_dir = out_dir / "resume"
    for d in (s1, vis_dir, fw, res_dir):
        d.mkdir(parents=True, exist_ok=True)
    best_p = fw / "Teacher.pth"
    loss_csv, val_csv = s1 / "loss_teacher.csv", s1 / "val_teacher.csv"
    res_p = res_dir / "teacher_resume_latest.pth"

    train_ds, train_dl = make_m6_loader(args, args.teacher_batch_size, args.crop_size, 101, device)
    run_synth_sanity(train_ds, s1, logger, sw)
    syn_val_dl, _ = make_val_loaders(args, device)

    teacher = build_teacher(device, logger)
    teacher_ema = copy.deepcopy(teacher).eval()
    for p in teacher_ema.parameters():
        p.requires_grad = False
    n_p = sum(p.numel() for p in teacher.parameters())

    use_amp = (device.type == "cuda" and args.teacher_amp in ("bf16", "fp16"))
    amp_dt = torch.bfloat16 if args.teacher_amp == "bf16" else torch.float16
    scaler = make_grad_scaler(enabled=(use_amp and amp_dt == torch.float16))
    ssim_fn = OfficialSSIM().to(device)
    opt = torch.optim.Adam(teacher.parameters(), lr=args.teacher_lr, betas=(0.9, 0.999), eps=1e-8)

    start_step, best_psnr, best_ssim, best_src = 0, -1.0, -1.0, "raw"
    if args.resume != "none" and res_p.is_file():
        ck = torch.load(res_p, map_location=device)
        teacher.load_state_dict(ck["model"], strict=True)
        teacher_ema.load_state_dict(ck["ema"], strict=True)
        opt.load_state_dict(ck["opt"])
        if ck.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        start_step = int(ck["step"])
        best_psnr = float(ck.get("best_psnr", -1.0))
        best_ssim = float(ck.get("best_ssim", -1.0))
        best_src = str(ck.get("best_src", "raw"))
        logger.info(f"[Stage1:Teacher] Resumed @ {start_step}/{args.teacher_iters} (best={best_psnr:.4f} [{best_src}])")
        trim_csv_after_step(loss_csv, "step", start_step, logger)
        trim_csv_after_step(val_csv, "step", start_step, logger)
    elif args.resume != "none" and best_p.is_file() and (s1 / ".done").is_file():
        logger.info(f"[Stage1:Teacher] Already completed; reusing {best_p}")
        return best_p

    logger.info(
        f"[Stage1:Teacher] params={n_p:,} ({n_p/1e6:.2f}M) | iters={args.teacher_iters}, "
        f"bs={args.teacher_batch_size}x{args.grad_accum}, crop={args.crop_size}, amp={args.teacher_amp}, "
        f"lr={args.teacher_lr}->{args.end_lr} (w: L1=0.8, SSIM=0.2, Cr=0.05)"
    )

    l_fields = ["step", "loss", "l1", "ssim", "cr", "lr", "sec_per_iter", "data_sec", "vram_gb"]
    v_fields = ["step", "psnr_raw", "ssim_raw", "psnr_ema", "ssim_ema", "best_psnr", "best_ssim", "best_src"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    it = iter(train_dl)
    t_win = time.perf_counter()
    st = sl = ss = sc = ds_sum = 0.0
    cnt = bad = 0

    for step in range(start_step + 1, args.teacher_iters + 1):
        teacher.train()
        lr = get_warmup_cosine_lr(step, args.teacher_iters, args.warmup_iters, args.teacher_lr, args.end_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        acc_tot = acc_l1 = acc_ss = acc_cr = 0.0
        step_ok = True
        for _ in range(args.grad_accum):
            td0 = time.perf_counter()
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(train_dl)
                x, y = next(it)
            ds_sum += time.perf_counter() - td0
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x_01 = unnorm_clip(x)
            with amp_autocast(use_amp, amp_dt):
                pred = teacher(x)[0]
            pf = pred.float()
            l_l1 = F.l1_loss(pf, y)
            l_ss = 1.0 - ssim_fn(pf, y)
            l_cr = vgg_cr(pf, y, x_01)
            loss = (0.8 * l_l1 + 0.2 * l_ss + 0.05 * l_cr) / float(args.grad_accum)
            if not torch.isfinite(loss):
                step_ok = False
                break
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            acc_tot += float(loss.item())
            acc_l1 += float(l_l1.item()) / args.grad_accum
            acc_ss += float(l_ss.item()) / args.grad_accum
            acc_cr += float(l_cr.item()) / args.grad_accum

        if not step_ok:
            bad += 1
            opt.zero_grad(set_to_none=True)
            logger.warning(f"[Stage1:Teacher] step {step}: non-finite loss ({bad}/20)")
            if bad >= 20:
                raise RuntimeError("Stage1 Teacher aborted after 20 non-finite steps")
            continue
        if scaler.is_enabled():
            scaler.unscale_(opt)
        if args.grad_clip > 0:
            gn = float(nn.utils.clip_grad_norm_(teacher.parameters(), args.grad_clip).item())
            if not math.isfinite(gn):
                bad += 1
                opt.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.update()
                continue
        bad = 0
        if scaler.is_enabled():
            scaler.step(opt); scaler.update()
        else:
            opt.step()
        update_ema(teacher_ema, teacher, args.ema_decay)

        st += acc_tot; sl += acc_l1; ss += acc_ss; sc += acc_cr; cnt += 1
        if step % args.log_freq == 0 or step == 1 or step == args.teacher_iters:
            s_it = (time.perf_counter() - t_win) / max(1, cnt)
            d_it = ds_sum / max(1, cnt)
            vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            eta_h = (args.teacher_iters - step) * s_it / 3600.0
            at, al, ass, ac = st / cnt, sl / cnt, ss / cnt, sc / cnt
            logger.info(
                f"[Stage1:Teacher] step {step:>6d}/{args.teacher_iters} | loss={at:.4f} "
                f"(l1={al:.4f}, ssim={ass:.4f}, cr={ac:.4f}) | lr={lr:.2e} | "
                f"s/it={s_it:.3f} (data={d_it:.3f}) | vram={vram:.2f}GB | eta={eta_h:.2f}h"
            )
            append_csv(loss_csv, {
                "step": step, "loss": round(at, 5), "l1": round(al, 5), "ssim": round(ass, 5),
                "cr": round(ac, 5), "lr": f"{lr:.6e}", "sec_per_iter": round(s_it, 4),
                "data_sec": round(d_it, 4), "vram_gb": round(vram, 2),
            }, l_fields)
            if sw is not None:
                sw.log(format_train_log(at, lr, loss_l1=al), step=step)
            t_win = time.perf_counter()
            st = sl = ss = sc = ds_sum = 0.0; cnt = 0

        if step % args.val_freq == 0 or step == args.teacher_iters:
            tv0 = time.perf_counter()
            pr, sr = evaluate_paired(teacher, syn_val_dl, device)
            sdir = vis_dir / f"step_{step:06d}"
            pe, se = evaluate_paired(teacher_ema, syn_val_dl, device, sample_dir=sdir, max_samples_save=4)
            use_e = pe >= pr
            cp, cs, csrc = (pe, se, "ema") if use_e else (pr, sr, "raw")
            is_best = cp > best_psnr
            if is_best:
                best_psnr, best_ssim, best_src = cp, cs, csrc
                atomic_torch_save(clean_state_dict((teacher_ema if use_e else teacher).state_dict()), best_p)
            logger.info(
                f"[Stage1:Teacher][VAL] step {step:>6d} ({time.perf_counter()-tv0:.1f}s) | "
                f"raw={pr:.4f}/{sr:.4f} | ema={pe:.4f}/{se:.4f} | best={best_psnr:.4f} [{best_src}] "
                f"{'*BEST*' if is_best else ''}"
            )
            append_csv(val_csv, {
                "step": step, "psnr_raw": round(pr, 4), "ssim_raw": round(sr, 5),
                "psnr_ema": round(pe, 4), "ssim_ema": round(se, 5),
                "best_psnr": round(best_psnr, 4), "best_ssim": round(best_ssim, 5), "best_src": best_src,
            }, v_fields)
            cp_png = s1 / "curves_teacher.png"
            plot_stage_curves(loss_csv, val_csv, cp_png, "CoA Stage 1 Teacher")
            if sw is not None:
                sw.log(format_val_log(cp, cs, best_psnr, best_ssim), step=step)
                sw.log_images(VIS_VAL_SYN, sorted(sdir.glob("*.png")), step=step, max_items=4)
            t_win = time.perf_counter()

        if step % args.save_freq == 0 or step == args.teacher_iters:
            atomic_torch_save({
                "step": step, "model": clean_state_dict(teacher.state_dict()),
                "ema": clean_state_dict(teacher_ema.state_dict()),
                "opt": opt.state_dict(), "scaler": scaler.state_dict() if scaler.is_enabled() else {},
                "best_psnr": best_psnr, "best_ssim": best_ssim, "best_src": best_src,
            }, res_p)

    if not best_p.is_file():
        atomic_torch_save(clean_state_dict(teacher_ema.state_dict()), best_p)
    (s1 / ".done").write_text(f"best_psnr={best_psnr:.4f}\n", encoding="utf-8")
    logger.info(f"[Stage1:Teacher] Done! best={best_psnr:.4f} dB -> {best_p}")
    del teacher, teacher_ema, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_p


# ---------------------------------------------------------------------------
# Stage 2: KD (Student distilled from frozen Teacher, FP32+TF32)
# ---------------------------------------------------------------------------

def run_stage2_kd(
    args: argparse.Namespace,
    teacher_path: Path,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    vgg_cr: SafeVGG19ContrastLoss,
    step_offset: int,
    sw: Optional[SwanLabTracker],
) -> Tuple[Path, Path]:
    s2 = out_dir / "stage2_kd"
    vis_dir = s2 / "val_samples"
    fw = out_dir / "final_weights"
    res_dir = out_dir / "resume"
    for d in (s2, vis_dir, fw, res_dir):
        d.mkdir(parents=True, exist_ok=True)
    best_p = fw / "Student.pth"
    best_rep_p = fw / "Student_r.pth"
    loss_csv, val_csv = s2 / "loss_kd.csv", s2 / "val_kd.csv"
    res_p = res_dir / "kd_resume_latest.pth"

    if args.resume != "none" and best_p.is_file() and (s2 / ".done").is_file():
        if not best_rep_p.is_file():
            reparam_and_verify(best_p, best_rep_p, device, logger)
        logger.info(f"[Stage2:KD] Already completed; reusing {best_p}")
        return best_p, best_rep_p

    _, train_dl = make_m6_loader(args, args.kd_batch_size, args.crop_size, 202, device)
    syn_val_dl, _ = make_val_loaders(args, device)

    teacher = build_teacher(device, logger)
    teacher.load_state_dict(clean_state_dict(torch.load(teacher_path, map_location="cpu")), strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = Student().to(device).train()
    student_ema = copy.deepcopy(student).eval()
    for p in student_ema.parameters():
        p.requires_grad = False
    n_s = sum(p.numel() for p in student.parameters())

    fa_fn = FA().to(device)
    ssim_fn = OfficialSSIM().to(device)
    opt = torch.optim.Adam(student.parameters(), lr=args.kd_lr, betas=(0.9, 0.999), eps=1e-8)

    start_step, best_psnr, best_ssim, best_src = 0, -1.0, -1.0, "raw"
    if args.resume != "none" and res_p.is_file():
        ck = torch.load(res_p, map_location=device)
        student.load_state_dict(ck["model"], strict=True)
        student_ema.load_state_dict(ck["ema"], strict=True)
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_psnr = float(ck.get("best_psnr", -1.0))
        best_ssim = float(ck.get("best_ssim", -1.0))
        best_src = str(ck.get("best_src", "raw"))
        logger.info(f"[Stage2:KD] Resumed @ {start_step}/{args.kd_iters} (best={best_psnr:.4f} [{best_src}])")
        trim_csv_after_step(loss_csv, "step", start_step, logger)
        trim_csv_after_step(val_csv, "step", start_step, logger)

    logger.info(
        f"[Stage2:KD] Student train params={n_s:,} ({n_s/1e6:.2f}M -> 1.69M reparam) | "
        f"iters={args.kd_iters}, bs={args.kd_batch_size}, crop={args.crop_size}, lr={args.kd_lr}->{args.end_lr} "
        f"(w: FA=1.0, L1=0.8, SSIM=0.2, Cr=0.05)"
    )

    t_amp = (device.type == "cuda" and args.teacher_amp == "bf16")
    l_fields = ["step", "loss", "fa", "l1", "ssim", "cr", "lr", "sec_per_iter", "data_sec", "vram_gb"]
    v_fields = ["step", "psnr_raw", "ssim_raw", "psnr_ema", "ssim_ema", "best_psnr", "best_ssim", "best_src"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    it = iter(train_dl)
    t_win = time.perf_counter()
    st = sfa = sl = ss = sc = ds_sum = 0.0
    cnt = bad = 0

    for step in range(start_step + 1, args.kd_iters + 1):
        student.train()
        lr = get_warmup_cosine_lr(step, args.kd_iters, args.warmup_iters, args.kd_lr, args.end_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        td0 = time.perf_counter()
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(train_dl)
            x, y = next(it)
        ds_sum += time.perf_counter() - td0
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x_01 = unnorm_clip(x)

        with torch.no_grad():
            with amp_autocast(t_amp, torch.bfloat16):
                t_feats = teacher(x)[1]
            t_feats = [f.float().detach() for f in t_feats]

        s_pred, s_feats = student(x)
        l_fa = fa_fn(t_feats, [f.float() for f in s_feats])
        l_l1 = F.l1_loss(s_pred.float(), y)
        l_ss = 1.0 - ssim_fn(s_pred.float(), y)
        l_cr = vgg_cr(s_pred.float(), y, x_01)
        loss = args.w_kd_fa * l_fa + 0.8 * l_l1 + 0.2 * l_ss + 0.05 * l_cr

        if not torch.isfinite(loss):
            bad += 1
            opt.zero_grad(set_to_none=True)
            logger.warning(f"[Stage2:KD] step {step}: non-finite loss ({bad}/20)")
            if bad >= 20:
                raise RuntimeError("Stage2 KD aborted after 20 non-finite steps")
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            gn = float(nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip).item())
            if not math.isfinite(gn):
                bad += 1
                opt.zero_grad(set_to_none=True)
                continue
        bad = 0
        opt.step()
        update_ema(student_ema, student, args.ema_decay)

        st += float(loss.item()); sfa += float(l_fa.item())
        sl += float(l_l1.item()); ss += float(l_ss.item()); sc += float(l_cr.item()); cnt += 1

        if step % args.log_freq == 0 or step == 1 or step == args.kd_iters:
            s_it = (time.perf_counter() - t_win) / max(1, cnt)
            d_it = ds_sum / max(1, cnt)
            vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            eta_h = (args.kd_iters - step) * s_it / 3600.0
            at, afa, al, ass, ac = st / cnt, sfa / cnt, sl / cnt, ss / cnt, sc / cnt
            logger.info(
                f"[Stage2:KD] step {step:>6d}/{args.kd_iters} | loss={at:.4f} "
                f"(fa={afa:.4f}, l1={al:.4f}, ssim={ass:.4f}, cr={ac:.4f}) | lr={lr:.2e} | "
                f"s/it={s_it:.3f} (data={d_it:.3f}) | vram={vram:.2f}GB | eta={eta_h:.2f}h"
            )
            append_csv(loss_csv, {
                "step": step, "loss": round(at, 5), "fa": round(afa, 5), "l1": round(al, 5),
                "ssim": round(ass, 5), "cr": round(ac, 5), "lr": f"{lr:.6e}",
                "sec_per_iter": round(s_it, 4), "data_sec": round(d_it, 4), "vram_gb": round(vram, 2),
            }, l_fields)
            if sw is not None:
                sw.log(format_train_log(at, lr, loss_l1=al), step=step_offset + step)
            t_win = time.perf_counter()
            st = sfa = sl = ss = sc = ds_sum = 0.0; cnt = 0

        if step % args.val_freq == 0 or step == args.kd_iters:
            tv0 = time.perf_counter()
            pr, sr = evaluate_paired(student, syn_val_dl, device)
            sdir = vis_dir / f"step_{step:06d}"
            pe, se = evaluate_paired(student_ema, syn_val_dl, device, sample_dir=sdir, max_samples_save=4)
            use_e = pe >= pr
            cp, cs, csrc = (pe, se, "ema") if use_e else (pr, sr, "raw")
            is_best = cp > best_psnr
            if is_best:
                best_psnr, best_ssim, best_src = cp, cs, csrc
                atomic_torch_save(clean_state_dict((student_ema if use_e else student).state_dict()), best_p)
            logger.info(
                f"[Stage2:KD][VAL] step {step:>6d} ({time.perf_counter()-tv0:.1f}s) | "
                f"raw={pr:.4f}/{sr:.4f} | ema={pe:.4f}/{se:.4f} | best={best_psnr:.4f} [{best_src}] "
                f"{'*BEST*' if is_best else ''}"
            )
            append_csv(val_csv, {
                "step": step, "psnr_raw": round(pr, 4), "ssim_raw": round(sr, 5),
                "psnr_ema": round(pe, 4), "ssim_ema": round(se, 5),
                "best_psnr": round(best_psnr, 4), "best_ssim": round(best_ssim, 5), "best_src": best_src,
            }, v_fields)
            cp_png = s2 / "curves_kd.png"
            plot_stage_curves(loss_csv, val_csv, cp_png, "CoA Stage 2 KD Student")
            if sw is not None:
                sw.log(format_val_log(cp, cs, best_psnr, best_ssim), step=step_offset + step)
                sw.log_images(VIS_VAL_SYN, sorted(sdir.glob("*.png")), step=step_offset + step, max_items=4)
            t_win = time.perf_counter()

        if step % args.save_freq == 0 or step == args.kd_iters:
            atomic_torch_save({
                "step": step, "model": clean_state_dict(student.state_dict()),
                "ema": clean_state_dict(student_ema.state_dict()), "opt": opt.state_dict(),
                "best_psnr": best_psnr, "best_ssim": best_ssim, "best_src": best_src,
            }, res_p)

    if not best_p.is_file():
        atomic_torch_save(clean_state_dict(student_ema.state_dict()), best_p)
    reparam_and_verify(best_p, best_rep_p, device, logger)
    (s2 / ".done").write_text(f"best_psnr={best_psnr:.4f}\n", encoding="utf-8")
    logger.info(f"[Stage2:KD] Done! best={best_psnr:.4f} dB -> {best_p} / {best_rep_p}")
    del teacher, student, student_ema, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_p, best_rep_p


# ---------------------------------------------------------------------------
# Stage 3: CLIP-LIT Maritime Haze Prompt Pair (zero-leakage, ~30s)
# ---------------------------------------------------------------------------

class CLIPTextEncoder(nn.Module):
    def __init__(self, clip_model) -> None:
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts: torch.Tensor, tokenized_prompts: torch.Tensor) -> torch.Tensor:
        x = prompts.type(self.dtype) + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        eot = tokenized_prompts.argmax(dim=-1)
        return x[torch.arange(x.shape[0], device=x.device), eot] @ self.text_projection


def load_clip_vit_b32(clip_dir: Path, device: torch.device, logger: logging.Logger):
    import clip
    clip_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"[CLIP] Loading ViT-B/32 (download_root={clip_dir})")
    cm, _ = clip.load("ViT-B/32", device=torch.device("cpu"), download_root=str(clip_dir))
    cm = cm.to(device).eval()
    for p in cm.parameters():
        p.requires_grad = False
    return cm


def build_or_load_haze_prompt(
    args: argparse.Namespace,
    clip_model,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[Path, torch.Tensor]:
    import clip
    p_dir = out_dir / "stage3_ema"
    p_dir.mkdir(parents=True, exist_ok=True)
    prompt_out = out_dir / "final_weights" / "haze_prompt.pth"
    text_enc = CLIPTextEncoder(clip_model).to(device).eval()
    tok_tmpl = clip.tokenize([" ".join(["X"] * 16)]).to(device)

    # 1. Explicit checkpoint or manual zero-shot prompts
    if args.haze_prompt_ckpt and Path(args.haze_prompt_ckpt).is_file():
        data = torch.load(args.haze_prompt_ckpt, map_location="cpu")
        emb = data.get("module.embedding_prompt", data.get("embedding_prompt")).to(device)
        with torch.no_grad():
            tf = text_enc(emb, tok_tmpl.expand(emb.shape[0], -1)).float()
            tf = tf / tf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        atomic_torch_save({"module.embedding_prompt": emb.detach().cpu()}, prompt_out)
        logger.info(f"[Prompt] Loaded official haze_prompt from {args.haze_prompt_ckpt}")
        return prompt_out, tf.detach()

    if args.prompt_mode == "manual":
        toks = clip.tokenize(["a photo with haze and sea fog", "a clear maritime photo"]).to(device)
        with torch.no_grad():
            tf = clip_model.encode_text(toks).float()
            tf = tf / tf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        logger.info("[Prompt] Using manual zero-shot maritime CLIP prompts")
        return prompt_out, tf.detach()

    if args.resume != "none" and prompt_out.is_file():
        data = torch.load(prompt_out, map_location="cpu")
        emb = data["module.embedding_prompt"].to(device)
        with torch.no_grad():
            tf = text_enc(emb, tok_tmpl.expand(2, -1)).float()
            tf = tf / tf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        logger.info(f"[Prompt] Reusing cached learned prompt: {prompt_out}")
        return prompt_out, tf.detach()

    # 2. Faithful CLIP-LIT 16-token prompt learning on MHv2 train splits (zero leakage!)
    t0 = time.perf_counter()
    dr = Path(args.data_root)
    hazy_paths = sorted(str(p) for p in (Path(args.real_data_root) / "train").rglob("*") if p.suffix.lower() in IMG_EXTS)
    meta_tr = dr / "synthetic" / "meta_info_train.txt"
    gt_root = dr / "synthetic" / "train" / "gt"
    clear_paths = [str(gt_root / ln.strip()) for ln in meta_tr.read_text().splitlines() if ln.strip() and (gt_root / ln.strip()).exists()]

    rng = random.Random(args.seed + 555)
    clear_sub = rng.sample(clear_paths, min(len(clear_paths), 600))
    logger.info(f"[Prompt] Caching CLIP ViT-B/32 features for {len(hazy_paths)} hazy + {len(clear_sub)} clear train images...")

    def _encode_paths(paths: List[str]) -> torch.Tensor:
        feats = []
        buf = []
        for p in paths:
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            t = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
            buf.append(t)
            if len(buf) >= 64:
                bt = CLIP_PREPROC(torch.stack(buf, 0).to(device))
                with torch.no_grad():
                    ef = clip_model.encode_image(bt).float()
                    ef = ef / ef.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                feats.append(ef)
                buf.clear()
        if buf:
            bt = CLIP_PREPROC(torch.stack(buf, 0).to(device))
            with torch.no_grad():
                ef = clip_model.encode_image(bt).float()
                ef = ef / ef.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            feats.append(ef)
        return torch.cat(feats, dim=0)

    hz_f = _encode_paths(hazy_paths)
    cl_f = _encode_paths(clear_sub)

    # Build [2, 77, 512] template: SOS at 0, 16 learnable ctx tokens at 1..16, EOT at 17, pads 18..76
    with torch.no_grad():
        base_emb = clip_model.token_embedding(tok_tmpl.expand(2, -1)).float()  # [2, 77, 512]
        init_h = clip_model.token_embedding(clip.tokenize(["a maritime photo with dense heavy sea fog haze mist low visibility"]).to(device)).float()
        init_c = clip_model.token_embedding(clip.tokenize(["a clear crisp sharp outdoor maritime sea harbor sky photograph no fog"]).to(device)).float()
    ctx = nn.Parameter(torch.cat([init_h[:, 1:17, :], init_c[:, 1:17, :]], dim=0).clone().to(device))
    prefix = base_emb[:, :1, :].detach()
    suffix = base_emb[:, 17:, :].detach()
    opt_p = torch.optim.AdamW([ctx], lr=args.prompt_lr, weight_decay=1e-2)

    tok_2 = tok_tmpl.expand(2, -1)
    for stp in range(1, args.prompt_iters + 1):
        ih = torch.randint(0, hz_f.shape[0], (32,), device=device)
        ic = torch.randint(0, cl_f.shape[0], (32,), device=device)
        bf = torch.cat([hz_f[ih], cl_f[ic]], dim=0)
        labels = torch.cat([torch.zeros(32, dtype=torch.long, device=device), torch.ones(32, dtype=torch.long, device=device)], dim=0)
        emb_full = torch.cat([prefix, ctx, suffix], dim=1)
        tf = text_enc(emb_full, tok_2).float()
        tf = tf / tf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        logits = 30.0 * (bf @ tf.T)
        loss = F.cross_entropy(logits, labels)
        opt_p.zero_grad(set_to_none=True)
        loss.backward()
        opt_p.step()

    with torch.no_grad():
        emb_final = torch.cat([prefix, ctx, suffix], dim=1)
        tf_final = text_enc(emb_final, tok_2).float()
        tf_final = tf_final / tf_final.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        hz_acc = float(((hz_f @ tf_final.T).argmax(dim=-1) == 0).float().mean().item())
        cl_acc = float(((cl_f @ tf_final.T).argmax(dim=-1) == 1).float().mean().item())
    atomic_torch_save({"module.embedding_prompt": emb_final.detach().cpu()}, prompt_out)
    logger.info(
        f"[Prompt] Learned 16-token CLIP-LIT maritime prompt in {time.perf_counter()-t0:.1f}s "
        f"| train acc hazy={hz_acc*100:.1f}%, clear={cl_acc*100:.1f}% -> {prompt_out.name}"
    )
    return prompt_out, tf_final.detach()


# ---------------------------------------------------------------------------
# Stage 4: Mean-Teacher EMA Real-World Adaptation (official 20k steps)
# ---------------------------------------------------------------------------

def run_stage3_ema(
    args: argparse.Namespace,
    student_init_path: Path,
    clip_model,
    text_features_norm: torch.Tensor,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    step_offset: int,
    sw: Optional[SwanLabTracker],
) -> Dict[str, Path]:
    s3 = out_dir / "stage3_ema"
    vis_dir = s3 / "val_samples"
    fw = out_dir / "final_weights"
    res_dir = out_dir / "resume"
    for d in (s3, vis_dir, fw, res_dir):
        d.mkdir(parents=True, exist_ok=True)
    best_psnr_p = fw / "EMA.pth"
    best_clip_p = fw / "EMA_best_clip.pth"
    final_p = fw / "EMA_final.pth"
    loss_csv, val_csv = s3 / "loss_ema.csv", s3 / "val_ema.csv"
    res_p = res_dir / "ema_resume_latest.pth"

    dr = Path(args.data_root)
    real_tr_ds = UnpairedRealHazyDataset(
        root=str(Path(args.real_data_root) / "train"),
        meta_info_file=args.real_train_manifest,
        crop_size=args.ema_crop_size,
        train=True,
        use_hflip=True,
        input_norm="clip",
    )
    real_tr_dl = DataLoader(
        real_tr_ds, batch_size=args.ema_batch_size, shuffle=True,
        num_workers=min(4, args.num_workers), pin_memory=(device.type == "cuda"), drop_last=True,
        persistent_workers=(args.num_workers > 0),
        worker_init_fn=make_worker_init_fn(args.seed + 303),
    )
    syn_val_dl, real_val_dl = make_val_loaders(args, device)

    init_sd = clean_state_dict(torch.load(student_init_path, map_location="cpu"))
    teacher_ema = Student().to(device).eval()
    teacher_ema.load_state_dict(init_sd, strict=True)
    for p in teacher_ema.parameters():
        p.requires_grad = False
    student = Student().to(device).train()
    student.load_state_dict(init_sd, strict=True)

    opt = torch.optim.Adam(student.parameters(), lr=args.ema_lr, betas=(0.9, 0.999), eps=1e-8)
    start_step, best_psnr, best_clip = 0, -1.0, 1e9
    if args.resume != "none" and res_p.is_file():
        ck = torch.load(res_p, map_location=device)
        student.load_state_dict(ck["student"], strict=True)
        teacher_ema.load_state_dict(ck["teacher_ema"], strict=True)
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_psnr = float(ck.get("best_psnr", -1.0))
        best_clip = float(ck.get("best_clip", 1e9))
        logger.info(f"[Stage3:EMA] Resumed @ {start_step}/{args.ema_iters} (best_psnr={best_psnr:.4f}, best_clip={best_clip:.4f})")
        trim_csv_after_step(loss_csv, "step", start_step, logger)
        trim_csv_after_step(val_csv, "step", start_step, logger)

    logger.info(
        f"[Stage3:EMA] real_hazy/train={len(real_tr_ds)} imgs | iters={args.ema_iters}, bs={args.ema_batch_size}, "
        f"crop={args.ema_crop_size}, lr={args.ema_lr:.2e}->{args.ema_end_lr:.2e}, "
        f"ema_alpha={args.ema_alpha} every {args.ema_update_freq} steps (w: L1_r={args.w_ema_l1}, Clip={args.w_ema_clip})"
    )

    l_fields = ["step", "loss", "l1_r", "clip", "lr", "sec_per_iter", "vram_gb"]
    v_fields = ["step", "psnr_raw", "ssim_raw", "real_clip", "real_dl1", "real_delta_sky_br", "best_psnr", "best_clip"]
    it = iter(real_tr_dl)
    t_win = time.perf_counter()
    st = sl = sc = 0.0; cnt = 0

    for step in range(start_step + 1, args.ema_iters + 1):
        student.train(); teacher_ema.eval()
        lr = get_warmup_cosine_lr(step, args.ema_iters, 0, args.ema_lr, args.ema_end_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        try:
            x_n, _ = next(it)
        except StopIteration:
            it = iter(real_tr_dl)
            x_n, _ = next(it)
        x_n = x_n.to(device, non_blocking=True)
        with torch.no_grad():
            t_out = teacher_ema(x_n)[0]
        s_out = student(x_n)[0]
        l_l1r = F.l1_loss(s_out.float(), t_out.float())
        l_clp = batched_clip_haze_loss(clip_model, s_out, text_features_norm)
        loss = args.w_ema_l1 * l_l1r + args.w_ema_clip * l_clp
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
        opt.step()

        # Official CoA EMA teacher update every `ema_update_freq` steps (alpha=0.95)
        if step % args.ema_update_freq == 0:
            update_ema(teacher_ema, student, args.ema_alpha)

        st += float(loss.item()); sl += float(l_l1r.item()); sc += float(l_clp.item()); cnt += 1
        if step % max(50, args.log_freq) == 0 or step == 1 or step == args.ema_iters:
            s_it = (time.perf_counter() - t_win) / max(1, cnt)
            vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            eta_m = (args.ema_iters - step) * s_it / 60.0
            at, al, ac = st / cnt, sl / cnt, sc / cnt
            logger.info(
                f"[Stage3:EMA] step {step:>6d}/{args.ema_iters} | loss={at:.4f} (l1_r={al:.5f}, clip={ac:.4f}) "
                f"| lr={lr:.2e} | s/it={s_it:.3f} | vram={vram:.2f}GB | eta={eta_m:.1f}m"
            )
            append_csv(loss_csv, {
                "step": step, "loss": round(at, 5), "l1_r": round(al, 6), "clip": round(ac, 5),
                "lr": f"{lr:.6e}", "sec_per_iter": round(s_it, 4), "vram_gb": round(vram, 2),
            }, l_fields)
            if sw is not None:
                # Stage-3 EMA is unpaired real adaptation (l1_r is teacher consistency, not GT L1).
                sw.log(format_train_log(at, lr), step=step_offset + step)
            t_win = time.perf_counter(); st = sl = sc = 0.0; cnt = 0

        if step % args.ema_val_freq == 0 or step == args.ema_iters:
            tv0 = time.perf_counter()
            psnr_v, ssim_v = evaluate_paired(student, syn_val_dl, device)
            rdir = vis_dir / f"step_{step:06d}_real"
            rstats = evaluate_real_hazy(
                student, real_val_dl, device, clip_model=clip_model,
                text_features_norm=text_features_norm, sample_dir=rdir, max_samples_save=4, use_pyiqa=False,
            )
            rclip = float(rstats.get("clip_haze_prob", 1.0))
            ib_p = psnr_v > best_psnr
            ib_c = rclip < best_clip
            if ib_p:
                best_psnr = psnr_v
                atomic_torch_save(clean_state_dict(student.state_dict()), best_psnr_p)
            if ib_c:
                best_clip = rclip
                atomic_torch_save(clean_state_dict(student.state_dict()), best_clip_p)
            logger.info(
                f"[Stage3:EMA][VAL] step {step:>6d} ({time.perf_counter()-tv0:.1f}s) | "
                f"syn={psnr_v:.4f}/{ssim_v:.4f} | real_clip={rclip:.4f} | "
                f"real_dL1={rstats.get('mean_dl1', 0):.4f} | Δsky={rstats.get('delta_sky_br', 0):+.4f} "
                f"{'*BEST_P*' if ib_p else ''}{'*BEST_C*' if ib_c else ''}"
            )
            append_csv(val_csv, {
                "step": step, "psnr_raw": round(psnr_v, 4), "ssim_raw": round(ssim_v, 5),
                "real_clip": round(rclip, 5), "real_dl1": rstats.get("mean_dl1", ""),
                "real_delta_sky_br": rstats.get("delta_sky_br", ""),
                "best_psnr": round(best_psnr, 4), "best_clip": round(best_clip, 5),
            }, v_fields)
            if sw is not None:
                sw.log(
                    format_val_log(
                        psnr_v,
                        ssim_v,
                        real_dl1=rstats.get("mean_dl1"),
                        real_delta_sky_br=rstats.get("delta_sky_br"),
                    ),
                    step=step_offset + step,
                )
                sw.log_images(VIS_VAL_REAL, sorted(rdir.glob("*.png")), step=step_offset + step, max_items=4)
            atomic_torch_save({
                "step": step, "student": clean_state_dict(student.state_dict()),
                "teacher_ema": clean_state_dict(teacher_ema.state_dict()), "opt": opt.state_dict(),
                "best_psnr": best_psnr, "best_clip": best_clip,
            }, res_p)
            t_win = time.perf_counter()

    atomic_torch_save(clean_state_dict(student.state_dict()), final_p)
    if not best_psnr_p.is_file():
        shutil.copy2(final_p, best_psnr_p)
    if not best_clip_p.is_file():
        shutil.copy2(final_p, best_clip_p)

    ema_r = reparam_and_verify(best_psnr_p, fw / "EMA_r.pth", device, logger)
    ema_c_r = reparam_and_verify(best_clip_p, fw / "EMA_best_clip_r.pth", device, logger)
    ema_f_r = reparam_and_verify(final_p, fw / "EMA_final_r.pth", device, logger)
    return {"ema_best_r": ema_r, "ema_best_clip_r": ema_c_r, "ema_final_r": ema_f_r}


# ---------------------------------------------------------------------------
# Final Strict FP32 Evaluation
# ---------------------------------------------------------------------------

def run_final_eval(
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    eval_step: int,
    clip_model=None,
    text_features_norm: Optional[torch.Tensor] = None,
    sw: Optional[SwanLabTracker] = None,
) -> Dict[str, object]:
    # Enforce strict FP32 during evaluation matching zeroshot_eval/common.py
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    fw = out_dir / "final_weights"
    eval_dir = out_dir / "final_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    dr = Path(args.data_root)

    arms_spec = [
        ("teacher_best", "teacher", fw / "Teacher.pth"),
        ("student_kd_r", "student_x", fw / "Student_r.pth"),
        ("ema_best_r", "student_x", fw / "EMA_r.pth"),
        ("ema_best_clip_r", "student_x", fw / "EMA_best_clip_r.pth"),
        ("ema_final_r", "student_x", fw / "EMA_final_r.pth"),
    ]
    summary: Dict[str, object] = {
        "model": "04_2025_CoA",
        "dataset": "MaritimeHazeV2",
        "synth_method": args.synth_method,
        "precision": "strict_fp32",
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "arms": {},
    }

    for arm_name, kind, ckpt_p in arms_spec:
        if not ckpt_p.is_file():
            continue
        logger.info(f"[Eval] Evaluating arm: {arm_name} ({ckpt_p.name})")
        if kind == "teacher":
            m = build_teacher(device, logger)
        else:
            m = Student_x().to(device)
        m.load_state_dict(clean_state_dict(torch.load(ckpt_p, map_location="cpu")), strict=True)
        m.eval()

        arm_res: Dict[str, object] = {}
        for sname, mfile, sub in [("syn_val", "meta_info_val.txt", "val"), ("syn_test", "meta_info_test.txt", "test")]:
            mp = dr / "synthetic" / mfile
            ds = PairedMaritimeEvalDataset(
                dataroot_lq=str(dr / "synthetic" / sub / args.lq_subdir),
                dataroot_gt=str(dr / "synthetic" / sub / "gt"),
                meta_info_file=str(mp) if mp.exists() else None,
                input_norm="clip",
                max_samples=args.eval_max_samples,
            )
            dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))
            pv, sv = evaluate_paired(
                m, dl, device, per_image_csv=eval_dir / f"{arm_name}_{sname}.csv",
                sample_dir=eval_dir / "samples" / f"{arm_name}_{sname}", max_samples_save=8,
            )
            arm_res[sname] = {"n": len(ds), "psnr": round(pv, 4), "ssim": round(sv, 5)}
            logger.info(f"  {arm_name} | {sname} (n={len(ds)}): PSNR={pv:.4f} dB, SSIM={sv:.5f}")

        for rsub in ("val", "test"):
            rdir = Path(args.real_data_root) / rsub
            if not rdir.is_dir():
                continue
            ds_r = UnpairedRealHazyDataset(root=str(rdir), crop_size=None, train=False, input_norm="clip")
            if args.eval_max_samples is not None and args.eval_max_samples > 0:
                ds_r.paths = ds_r.paths[: args.eval_max_samples]
            dl_r = DataLoader(ds_r, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))
            rs = evaluate_real_hazy(
                m, dl_r, device, clip_model=clip_model, text_features_norm=text_features_norm,
                per_image_csv=eval_dir / f"{arm_name}_real_{rsub}.csv",
                sample_dir=eval_dir / "samples" / f"{arm_name}_real_{rsub}",
                max_samples_save=8, use_pyiqa=args.eval_pyiqa,
            )
            rs["n"] = len(ds_r)
            arm_res[f"real_{rsub}"] = rs
            logger.info(f"  {arm_name} | real_{rsub} (n={len(ds_r)}): {rs}")

        summary["arms"][arm_name] = arm_res  # type: ignore[index]
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sp = eval_dir / "final_summary.json"
    sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"[Eval] Summary written -> {sp}")
    if sw is not None:
        chosen_arm, flat = format_final_eval(
            summary, preferred_arms=PRIMARY_ARM_PRIORITY["04_2025_CoA"]
        )
        if flat:
            sw.log(flat, step=eval_step)
            logger.info(f"[SwanLab] Logged {len(flat)} final/* metrics for primary arm '{chosen_arm}'.")
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CoA (CVPR 2025) MaritimeHazeV2 3-stage online trainer")
    ap.add_argument("--stage", choices=["all", "teacher", "kd", "prompt", "ema", "reparam", "eval"], default="all")
    ap.add_argument("--data_root", type=str, default=str(REPO_ROOT / "datasets" / "MaritimeHazeV2"))
    ap.add_argument("--protocol", choices=["m61", "m6"], default="m61")
    ap.add_argument("--real_data_root", type=str, default="")
    ap.add_argument("--priors_json", type=str, default="")
    ap.add_argument("--clip_dir", type=str, default=str(THIS_DIR / "clip_model"))
    ap.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "outputs" / "04_2025_CoA_MHv2_M6online"))
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--resume", choices=["auto", "none"], default="auto")
    ap.add_argument("--cleanup_resume_on_finish", action="store_true", default=False)

    # Shared paired M6 settings (aligned with official crop=256, bs=24)
    ap.add_argument("--crop_size", type=int, default=256)
    ap.add_argument("--resize_short_min", type=int, default=288)
    ap.add_argument("--resize_short_max", type=int, default=512)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--warmup_iters", type=int, default=500)
    ap.add_argument("--end_lr", type=float, default=1e-6)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--log_freq", type=int, default=UNIFIED_LOG_FREQ)
    ap.add_argument("--val_freq", type=int, default=UNIFIED_VAL_FREQ)
    ap.add_argument("--save_freq", type=int, default=5000)
    ap.add_argument("--val_meta", type=str, default="meta_info_val_fast200.txt")
    ap.add_argument("--val_max_samples", type=int, default=None)

    # Stage 1: Teacher (official: 20 ep x 5000 = 100,000 steps, bs=24, lr=1e-4)
    ap.add_argument("--teacher_iters", type=int, default=100000)
    ap.add_argument("--teacher_batch_size", type=int, default=24)
    ap.add_argument("--teacher_lr", type=float, default=1e-4)
    ap.add_argument("--teacher_amp", choices=["bf16", "fp16", "fp32"], default="bf16")

    # Stage 2: KD Student (official: 20 ep x 5000 = 100,000 steps, bs=24, lr=1e-4)
    ap.add_argument("--kd_iters", type=int, default=100000)
    ap.add_argument("--kd_batch_size", type=int, default=24)
    ap.add_argument("--kd_lr", type=float, default=1e-4)
    ap.add_argument("--w_kd_fa", type=float, default=1.0)

    # Stage 3: CLIP-LIT Prompt + Mean-Teacher EMA (official: 20 ep x 1000 = 20,000 steps, lr=1e-7)
    ap.add_argument("--prompt_mode", choices=["cliplit", "manual"], default="cliplit")
    ap.add_argument("--haze_prompt_ckpt", type=str, default="")
    ap.add_argument("--prompt_iters", type=int, default=400)
    ap.add_argument("--prompt_lr", type=float, default=2e-3)
    ap.add_argument("--ema_iters", type=int, default=20000)
    ap.add_argument("--ema_batch_size", type=int, default=24)
    ap.add_argument("--ema_crop_size", type=int, default=256)
    ap.add_argument("--ema_lr", type=float, default=1e-7)
    ap.add_argument("--ema_end_lr", type=float, default=1e-8)
    ap.add_argument("--ema_alpha", type=float, default=0.95)
    ap.add_argument("--ema_update_freq", type=int, default=1000)
    ap.add_argument("--ema_val_freq", type=int, default=UNIFIED_VAL_FREQ)
    ap.add_argument("--w_ema_l1", type=float, default=1.0)
    ap.add_argument("--w_ema_clip", type=float, default=0.5)

    # Eval
    ap.add_argument("--eval_max_samples", type=int, default=None)
    ap.add_argument("--eval_pyiqa", action="store_true", default=True)
    ap.add_argument("--no_eval_pyiqa", action="store_false", dest="eval_pyiqa")

    # SwanLab
    ap.add_argument("--swanlab", action="store_true", default=False)
    ap.add_argument("--swanlab_project", type=str, default="dehaze")
    ap.add_argument("--swanlab_name", type=str, default="")
    ap.add_argument("--swanlab_mode", choices=["online", "offline", "local", "disabled"], default="online")
    ap.add_argument("--swanlab_workspace", type=str, default="")
    ap.add_argument("--swanlab_tags", type=str, default="DehazeBench,CoA,MaritimeHazeV2,M6online")
    ap.add_argument("--swanlab_description", type=str, default="")
    ap.add_argument("--swanlab_resume_id", type=str, default="")
    args = ap.parse_args()
    _preset = get_synth_preset(args.protocol)
    args.synth_method = str(_preset["synth_method"])
    args.synth_kwargs = dict(_preset["synth_kwargs"])
    args.lq_subdir = str(_preset["lq_subdir"])
    if not args.priors_json:
        args.priors_json = str(_preset["priors_json"])
    _rroot, _rman = resolve_real_data_root(str(REPO_ROOT), args.real_data_root or None, args.protocol)
    args.real_data_root = _rroot
    args.real_train_manifest = _rman
    return args


def main() -> None:
    args = parse_args()
    args.data_root = str(Path(args.data_root).resolve())
    args.priors_json = str(Path(args.priors_json).resolve())
    args.clip_dir = str(Path(args.clip_dir).resolve())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "final_weights").mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "train.log")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info: Dict[str, object] = {"type": device.type}
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gname = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if args.teacher_amp == "bf16" and cap < (8, 0):
            args.teacher_amp = "fp16"
        gpu_info.update({"name": gname, "compute_cap": f"{cap[0]}.{cap[1]}", "vram_gb": round(vram, 2), "torch": torch.__version__})
        logger.info(f"Device: {gname} (sm_{cap[0]}{cap[1]}, {vram:.1f} GB VRAM) | torch={torch.__version__}")

    cfg = {
        "model": "04_2025_CoA",
        "git_sha": get_git_sha(REPO_ROOT),
        "device": gpu_info,
        "synth_kwargs": args.synth_kwargs,
        "args": vars(args),
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    sw = SwanLabTracker(args, out_dir, cfg, logger)

    t0 = time.perf_counter()
    sw_state, sw_err = "success", None
    fw = out_dir / "final_weights"
    teacher_p = fw / "Teacher.pth"
    student_p = fw / "Student.pth"
    kd_off = args.teacher_iters
    ema_off = kd_off + args.kd_iters
    eval_step = ema_off + args.ema_iters + 1

    try:
        vgg_cr: Optional[SafeVGG19ContrastLoss] = None
        if args.stage in ("all", "teacher", "kd"):
            vgg_cr = SafeVGG19ContrastLoss(device, denom_floor=0.05, max_layer_ratio=4.0)

        if args.stage in ("all", "teacher"):
            assert vgg_cr is not None
            teacher_p = run_stage1_teacher(args, out_dir, device, logger, vgg_cr, sw)

        if args.stage in ("all", "kd"):
            assert vgg_cr is not None
            student_p, _ = run_stage2_kd(args, teacher_p, out_dir, device, logger, vgg_cr, kd_off, sw)

        if vgg_cr is not None:
            del vgg_cr
            if device.type == "cuda":
                torch.cuda.empty_cache()

        clip_model, tf_norm = None, None
        if args.stage in ("all", "prompt", "ema", "eval"):
            clip_dir = Path(args.clip_dir)
            if not (clip_dir / "ViT-B-32.pt").is_file():
                alt = REPO_ROOT / "repos" / "01_2026_BiLaLoRA" / "clip_model"
                if (alt / "ViT-B-32.pt").is_file():
                    clip_dir = alt
            clip_model = load_clip_vit_b32(clip_dir, device, logger)
            _, tf_norm = build_or_load_haze_prompt(args, clip_model, out_dir, device, logger)

        if args.stage in ("all", "ema"):
            assert clip_model is not None and tf_norm is not None
            run_stage3_ema(args, student_p, clip_model, tf_norm, out_dir, device, logger, ema_off, sw)

        if args.stage == "reparam":
            for src_n, dst_n in [
                ("Student.pth", "Student_r.pth"),
                ("EMA.pth", "EMA_r.pth"),
                ("EMA_best_clip.pth", "EMA_best_clip_r.pth"),
                ("EMA_final.pth", "EMA_final_r.pth"),
            ]:
                if (fw / src_n).is_file():
                    reparam_and_verify(fw / src_n, fw / dst_n, device, logger)

        if args.stage in ("all", "eval"):
            run_final_eval(args, out_dir, device, logger, eval_step, clip_model=clip_model, text_features_norm=tf_norm, sw=sw)

        if args.cleanup_resume_on_finish:
            rd = out_dir / "resume"
            if rd.exists():
                shutil.rmtree(rd, ignore_errors=True)
                logger.info(f"[Cleanup] Removed {rd}")

        (out_dir / "DONE.json").write_text(json.dumps({
            "status": "completed",
            "model": "04_2025_CoA",
            "stage": args.stage,
            "elapsed_hours": round((time.perf_counter() - t0) / 3600.0, 3),
            "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        }, indent=2), encoding="utf-8")
        logger.info(f"ALL DONE in {(time.perf_counter() - t0) / 3600.0:.2f} hours -> {out_dir}")
    except KeyboardInterrupt:
        sw_state = "aborted"
        raise
    except Exception as exc:
        sw_state = "crashed"
        sw_err = f"{type(exc).__name__}: {exc}"
        logger.exception(f"[FATAL] Training failed: {sw_err}")
        raise
    finally:
        sw.finish(state=sw_state, error=sw_err)


if __name__ == "__main__":
    main()
