#!/usr/bin/env python3
"""BiLaLoRA (CVPR 2026) end-to-end MaritimeHazeV2 online-synthesis training script (A100-tuned).

Does NOT modify the original `Base_Train.py`, `Reparam.py`, or `BiLaLoRA_Train.py`.

Implements all three faithful BiLaLoRA stages aligned with BasicSR 020a (`M6_maritime_wide_online`):
  1. Stage 1 (`base`): Supervised training of `DEANet(base_dim=32)` on `MaritimeHazeV2/synthetic/train`
     using on-the-fly `M6_maritime_wide_online` physics-grounded haze synthesis (official CLIP input
     normalization + official L1 loss), enhanced with A100-friendly AMP (bf16), TF32, linear warmup +
     cosine annealing, gradient clipping, EMA(0.999), deterministic full-image validation on
     `meta_info_val_fast200.txt` (tiled fallback for ultra-large images), and rolling resumable state.
  2. Reparam (`reparam`): Exact multi-branch -> single-conv reparameterization (`DEANet` -> `Backbonecs`),
     device-agnostic (fixes original `torch.cuda.FloatTensor`), with numerical equivalence verification.
  3. Stage 2 (`lora`): Bilevel Layer-Positioning LoRA adaptation on `MaritimeHazeV2/real_hazy/train`
     (356 real maritime hazy images, 50/50 split into train/val for unrolled implicit alpha updates,
     followed by top-k=3 submodule fine-tuning with directional CLIP loss). Fixes two original bugs:
       - Parameter filtering uses `named_parameters()` instead of `'alpha' not in str(p)`.
       - Removes unused `RN101` CLIP load.
     Saves checkpoints with BOTH `lora_config` and `nas_lora_config` keys so both `BiLaLoRA_Eval.py`
     and `DehazeBench/scripts/zeroshot_eval/infer_worker.py` load them out-of-the-box.
  4. Final Evaluation (`eval`): Evaluates both `Base_best.pth` and `Base+LoRA_best.pth` on frozen
     `synthetic/val` (584), `synthetic/test` (583), `real_hazy/val` (47), and `real_hazy/test` (47),
     writing per-image CSVs, summary JSON, loss/PSNR curves, and side-by-side sample PNGs.
  5. Optional intermediate cleanup (`--cleanup_resume_on_finish`): removes rolling `resume/` artifacts
     once all requested stages succeed, preserving best/final model weights, logs, CSVs, and plots.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as TT
from einops.layers.torch import Rearrange
from torch.utils.data import DataLoader, Subset

# Ensure both `repos/01_2026_BiLaLoRA` and `<DehazeBench>/scripts` are importable
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from DEAmodel import Backbonecs, DEANet
from maritime_synth import (
    CLIP_MEAN,
    CLIP_STD,
    DEFAULT_020A_PRIORS_JSON,
    DEFAULT_020A_SYNTH_KWARGS,
    OnlineMaritimeHazePairDataset,
    PairedMaritimeEvalDataset,
    UnpairedRealHazyDataset,
)
from metric import ssim as calc_ssim_torch

LORA_SEARCH_SPACE = [
    "down_level1_block1", "down_level1_block2", "down_level1_block3", "down_level1_block4",
    "down_level2_block1", "down_level2_block2", "down_level2_block3", "down_level2_block4",
    "level3_block1", "level3_block2", "level3_block3", "level3_block4",
    "level3_block5", "level3_block6", "level3_block7", "level3_block8",
]

CLIP_PREPROCESSOR = TT.Compose([
    TT.Resize((224, 224), interpolation=TT.InterpolationMode.BICUBIC, antialias=True),
    TT.Normalize(CLIP_MEAN, CLIP_STD),
])


# ---------------------------------------------------------------------------
# Logging, seeding, and utility helpers
# ---------------------------------------------------------------------------

def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("bilalora_mhv2")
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


def append_csv(path: Path, row: Dict[str, object], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)


def trim_csv_after_step(path: Path, step_col: str, max_step: int, logger: logging.Logger) -> None:
    """Remove trailing CSV rows with step > max_step so resumed runs keep clean monotonic logs."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames or step_col not in fieldnames:
            return
        rows = list(reader)
    kept = []
    dropped = 0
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


class SwanLabTracker:
    """Optional fault-tolerant SwanLab experiment logger (supports resume ID + CSV backfill)."""

    def __init__(self, args: argparse.Namespace, out_dir: Path, config: Dict[str, object], logger: logging.Logger) -> None:
        self.logger = logger
        self.enabled = bool(getattr(args, "swanlab", False)) and getattr(args, "swanlab_mode", "online") != "disabled"
        self._swanlab = None
        self.run = None
        self.resumed_existing = False
        self.run_id_file = out_dir / "swanlab_run_id.txt"
        if not self.enabled:
            return

        import swanlab  # lazy import so runs without --swanlab have zero dependency

        self._swanlab = swanlab
        exp_name = args.swanlab_name.strip() if getattr(args, "swanlab_name", "").strip() else out_dir.name
        tags = [t.strip() for t in str(getattr(args, "swanlab_tags", "")).split(",") if t.strip()]
        init_kwargs: Dict[str, object] = {
            "project": args.swanlab_project,
            "name": exp_name,
            "mode": args.swanlab_mode,
            "config": config,
            "log_dir": str(out_dir / "swanlog"),
        }
        if tags:
            init_kwargs["tags"] = tags
        if getattr(args, "swanlab_workspace", "").strip():
            init_kwargs["workspace"] = args.swanlab_workspace.strip()
        if getattr(args, "swanlab_description", "").strip():
            init_kwargs["description"] = args.swanlab_description.strip()

        resume_id = getattr(args, "swanlab_resume_id", "").strip()
        if not resume_id and args.resume != "none" and self.run_id_file.is_file():
            resume_id = self.run_id_file.read_text(encoding="utf-8").strip()
        if resume_id:
            init_kwargs["resume"] = "must"
            init_kwargs["id"] = resume_id
            self.resumed_existing = True

        self.run = swanlab.init(**init_kwargs)
        rid = getattr(self.run, "id", "") or ""
        if rid:
            self.run_id_file.write_text(str(rid) + "\n", encoding="utf-8")
        public_info = getattr(self.run, "public", None)
        cloud_url = ""
        if public_info is not None:
            cloud_obj = getattr(public_info, "cloud", None)
            if cloud_obj is not None:
                cloud_url = getattr(cloud_obj, "experiment_url", "") or ""
        url_str = f" | url={cloud_url}" if cloud_url else ""
        logger.info(
            f"[SwanLab] Initialized project={args.swanlab_project} name={exp_name} "
            f"mode={args.swanlab_mode} id={rid} resumed={self.resumed_existing}{url_str}"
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
            self.logger.warning(f"[SwanLab] log(step={step}) skipped due to error: {e}")

    def log_images(self, key: str, img_paths: List[Path], step: Optional[int] = None, max_items: int = 4) -> None:
        if not self.enabled or self._swanlab is None:
            return
        imgs = []
        for p in img_paths[:max_items]:
            if p.is_file():
                imgs.append(self._swanlab.Image(str(p), caption=p.stem))
        if not imgs:
            return
        payload: Dict[str, object] = {key: imgs if len(imgs) > 1 else imgs[0]}
        self.log(payload, step=step)

    def backfill_stage1_csv(self, loss_csv: Path, val_csv: Path, max_step: int) -> None:
        """Replay prior Stage-1 CSV history into a newly created SwanLab run in monotonic step order."""
        if not self.enabled or self.resumed_existing or max_step <= 0:
            return
        by_step: Dict[int, Dict[str, float]] = {}
        if loss_csv.is_file():
            with open(loss_csv, "r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    try:
                        s = int(float(r["step"]))
                        if s <= 0 or s > max_step:
                            continue
                        d = by_step.setdefault(s, {})
                        d["stage1/loss_l1"] = float(r["loss_l1"])
                        d["stage1/lr"] = float(r["lr"])
                        if r.get("sec_per_iter"):
                            d["stage1/sec_per_iter"] = float(r["sec_per_iter"])
                        if r.get("data_sec"):
                            d["stage1/data_sec"] = float(r["data_sec"])
                        if r.get("vram_gb"):
                            d["stage1/vram_gb"] = float(r["vram_gb"])
                    except (KeyError, TypeError, ValueError):
                        continue
        if val_csv.is_file():
            with open(val_csv, "r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    try:
                        s = int(float(r["step"]))
                        if s <= 0 or s > max_step:
                            continue
                        d = by_step.setdefault(s, {})
                        d["stage1_val/psnr_raw"] = float(r["psnr_raw"])
                        d["stage1_val/ssim_raw"] = float(r["ssim_raw"])
                        d["stage1_val/psnr_ema"] = float(r["psnr_ema"])
                        d["stage1_val/ssim_ema"] = float(r["ssim_ema"])
                        d["stage1_val/best_psnr"] = float(r["best_psnr"])
                        d["stage1_val/best_ssim"] = float(r["best_ssim"])
                    except (KeyError, TypeError, ValueError):
                        continue
        if not by_step:
            return
        steps_sorted = sorted(by_step.keys())
        for s in steps_sorted:
            self.log(by_step[s], step=s)
        self.logger.info(
            f"[SwanLab] Backfilled {len(steps_sorted)} Stage-1 historical step(s) "
            f"({steps_sorted[0]}..{steps_sorted[-1]}) from CSV."
        )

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


def atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def calc_psnr_rgb(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Strict RGB PSNR on float32 tensors in [0, 1] (crop_border=0)."""
    diff = pred.clamp(0.0, 1.0) - gt.clamp(0.0, 1.0)
    mse = float(torch.mean(diff * diff).item())
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def calc_upper_sky_b_minus_r(img_rgb_01: torch.Tensor) -> float:
    """Diagnostic mean(B - R) in top 25% strip to monitor CLIP blue-sky color shift."""
    # img_rgb_01: [1, 3, H, W] or [3, H, W]
    if img_rgb_01.ndim == 4:
        img = img_rgb_01[0]
    else:
        img = img_rgb_01
    h_top = max(1, img.shape[1] // 4)
    top = img[:, :h_top, :].clamp(0.0, 1.0)
    return float((top[2].mean() - top[0].mean()).item())


@torch.no_grad()
def forward_padded_or_tiled(
    model: nn.Module,
    x: torch.Tensor,
    pad_mult: int = 16,
    max_pixels_full: int = 3_500_000,
    tile_size: int = 1024,
    tile_overlap: int = 64,
) -> torch.Tensor:
    """Inference helper with reflect padding (mult of 16) and smooth overlap tiling for huge images."""
    b, c, h, w = x.shape
    if h * w <= max_pixels_full:
        ph = (pad_mult - h % pad_mult) % pad_mult
        pw = (pad_mult - w % pad_mult) % pad_mult
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        out = model(xp)
        if isinstance(out, tuple):
            out = out[0]
        return out[:, :, :h, :w].clamp(0.0, 1.0)

    # Smooth feathered tiling for ultra-high-res inputs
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
            po = model(pp)
            if isinstance(po, tuple):
                po = po[0]
            po = po[:, :, :ph_t, :pw_t].float()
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


def save_side_by_side(
    raw_lq_01: torch.Tensor,
    pred_01: torch.Tensor,
    out_path: Path,
    gt_01: Optional[torch.Tensor] = None,
    max_width: int = 1920,
) -> None:
    panels = [raw_lq_01[0], pred_01[0]]
    if gt_01 is not None:
        panels.append(gt_01[0])
    cat = torch.cat([p.clamp(0.0, 1.0).cpu() for p in panels], dim=2)  # [3, H, W*N]
    rgb = (cat.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    h, w = rgb.shape[:2]
    if w > max_width:
        nh = max(1, int(round(h * max_width / float(w))))
        rgb = cv2.resize(rgb, (max_width, nh), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def unnorm_clip(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CLIP_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0.0, 1.0)


def plot_curves_stage1(loss_csv: Path, val_csv: Path, out_png: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        if loss_csv.exists():
            steps, losses = [], []
            with open(loss_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    steps.append(int(row["step"]))
                    losses.append(float(row["loss_l1"]))
            if steps:
                axes[0].plot(steps, losses, linewidth=1.2, color="#1f77b4")
                axes[0].set_title("Stage 1 Base Training L1 Loss")
                axes[0].set_xlabel("Iteration")
                axes[0].set_ylabel("L1 Loss")
                axes[0].grid(True, alpha=0.3)

        if val_csv.exists():
            steps, psnrs, psnrs_ema = [], [], []
            with open(val_csv, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    steps.append(int(row["step"]))
                    psnrs.append(float(row["psnr_raw"]))
                    psnrs_ema.append(float(row["psnr_ema"]))
            if steps:
                axes[1].plot(steps, psnrs, "o--", label="Raw", alpha=0.75)
                axes[1].plot(steps, psnrs_ema, "s-", label="EMA (0.999)", linewidth=2)
                axes[1].set_title("MaritimeHazeV2 val_fast200 PSNR (dB)")
                axes[1].set_xlabel("Iteration")
                axes[1].set_ylabel("PSNR (dB)")
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
    except Exception:
        pass


def plot_curves_stage2(val_csv: Path, out_png: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not val_csv.exists():
            return
        epochs, clip_losses, psnrs, sky_br = [], [], [], []
        with open(val_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                epochs.append(int(row["epoch"]))
                clip_losses.append(float(row["avg_clip_loss"]))
                psnrs.append(float(row["syn_val_psnr"]))
                sky_br.append(float(row["real_val_delta_sky_br"]))
        if not epochs:
            return

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
        axes[0].plot(epochs, clip_losses, "o-", color="#d62728")
        axes[0].set_title("Stage 2 Avg Directional CLIP Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(epochs, psnrs, "s-", color="#1f77b4")
        axes[1].set_title("Synthetic val_fast200 PSNR (dB)")
        axes[1].set_xlabel("Epoch")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(epochs, sky_br, "^-", color="#2ca02c")
        axes[2].set_title("Real Val Upper-Strip Δ(B - R)")
        axes[2].set_xlabel("Epoch")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# EMA & Device-agnostic Reparameterization (DEANet -> Backbonecs)
# ---------------------------------------------------------------------------

def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema_model.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(src, alpha=1.0 - decay)
            else:
                v.copy_(src)


def _convert_cdc(w: torch.Tensor) -> torch.Tensor:
    s = w.shape
    wf = Rearrange("c_out c_in k1 k2 -> c_out c_in (k1 k2)")(w)
    out = wf.clone()
    out[:, :, 4] = wf[:, :, 4] - wf.sum(dim=2)
    return Rearrange("c_out c_in (k1 k2) -> c_out c_in k1 k2", k1=s[2], k2=s[3])(out)


def _convert_hdc(w: torch.Tensor) -> torch.Tensor:
    # Conv2d_hd wraps nn.Conv1d with 3D weight shape (c_out, c_in, 3)
    s = w.shape
    out = torch.zeros((s[0], s[1], 9), dtype=w.dtype, device=w.device)
    out[:, :, [0, 3, 6]] = w
    out[:, :, [2, 5, 8]] = -w
    return Rearrange("c_out c_in (k1 k2) -> c_out c_in k1 k2", k1=s[2], k2=s[2])(out)


def _convert_vdc(w: torch.Tensor) -> torch.Tensor:
    # Conv2d_vd wraps nn.Conv1d with 3D weight shape (c_out, c_in, 3)
    s = w.shape
    out = torch.zeros((s[0], s[1], 9), dtype=w.dtype, device=w.device)
    out[:, :, [0, 1, 2]] = w
    out[:, :, [6, 7, 8]] = -w
    return Rearrange("c_out c_in (k1 k2) -> c_out c_in k1 k2", k1=s[2], k2=s[2])(out)


def _convert_adc(w: torch.Tensor) -> torch.Tensor:
    s = w.shape
    wf = Rearrange("c_out c_in k1 k2 -> c_out c_in (k1 k2)")(w)
    out = wf - wf[:, :, [3, 0, 1, 6, 4, 2, 7, 8, 5]]
    return Rearrange("c_out c_in (k1 k2) -> c_out c_in k1 k2", k1=s[2], k2=s[3])(out)


def reparam_deanet_state_dict(train_sd: Dict[str, torch.Tensor]) -> OrderedDict:
    """Exact multi-branch DEConv -> single Conv2d reparameterization (device- & dtype-safe).

    In `DEConv`, `conv1_1`..`conv1_4` store weights under `conv1_x.conv.{weight,bias}`,
    while `conv1_5` is a plain `nn.Conv2d` (`conv1_5.{weight,bias}`).
    """
    simplified = OrderedDict()
    buckets: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in train_sd.items():
        v_fp32 = v.detach().float().cpu()
        matched_branch = None
        for b in ("conv1_1", "conv1_2", "conv1_3", "conv1_4", "conv1_5"):
            if f"{b}." in k:
                matched_branch = b
                break
        if matched_branch is not None:
            prefix, leaf = k.split(f"{matched_branch}.", 1)
            # Normalize `conv.weight` -> `weight` and `conv.bias` -> `bias`
            leaf_kind = "weight" if leaf.endswith("weight") else "bias"
            buckets.setdefault(prefix, {})[f"{matched_branch}.{leaf_kind}"] = v_fp32
        else:
            simplified[k] = v_fp32

    for prefix, bdict in buckets.items():
        w = (
            _convert_cdc(bdict["conv1_1.weight"])
            + _convert_hdc(bdict["conv1_2.weight"])
            + _convert_vdc(bdict["conv1_3.weight"])
            + _convert_adc(bdict["conv1_4.weight"])
            + bdict["conv1_5.weight"]
        )
        b = (
            bdict["conv1_1.bias"]
            + bdict["conv1_2.bias"]
            + bdict["conv1_3.bias"]
            + bdict["conv1_4.bias"]
            + bdict["conv1_5.bias"]
        )
        simplified[f"{prefix}weight"] = w
        simplified[f"{prefix}bias"] = b
    return simplified


def run_reparam(src_path: Path, dst_path: Path, device: torch.device, logger: logging.Logger) -> None:
    logger.info(f"[Reparam] Converting {src_path} -> {dst_path}")
    raw_sd = torch.load(src_path, map_location="cpu")
    if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
        raw_sd = raw_sd["state_dict"]
    clean_sd = OrderedDict((k.replace("module.", ""), v) for k, v in raw_sd.items())
    reparam_sd = reparam_deanet_state_dict(clean_sd)

    # Verify strict load and numerical equivalence against DEANet
    m_train = DEANet().to(device).eval()
    m_train.load_state_dict(clean_sd, strict=True)
    m_infer = Backbonecs().to(device).eval()
    m_infer.load_state_dict(reparam_sd, strict=True)
    with torch.no_grad():
        dummy = torch.randn(1, 3, 128, 128, device=device)
        y1 = m_train(dummy)
        y2 = m_infer(dummy)
        max_diff = float((y1 - y2).abs().max().item())
    logger.info(f"[Reparam] Verified DEANet <-> Backbonecs equivalence: max_abs_diff={max_diff:.3e}")
    if max_diff > 5e-3:
        raise RuntimeError(f"Reparam equivalence check failed: max_abs_diff={max_diff}")
    atomic_torch_save(reparam_sd, dst_path)
    logger.info(f"[Reparam] Saved reparameterized Base weights -> {dst_path}")


# ---------------------------------------------------------------------------
# Stage 2: Faithful BiLaLoRA Modules & Architect (bug-fixed)
# ---------------------------------------------------------------------------

class LoRALayer(nn.Module):
    def __init__(
        self,
        original_layer: nn.Conv2d,
        r: int,
        lora_alpha: int,
        shared_alpha: Optional[nn.Parameter] = None,
    ) -> None:
        super().__init__()
        self.original_layer = original_layer
        for p in self.original_layer.parameters():
            p.requires_grad = False
        in_c = original_layer.in_channels
        out_c = original_layer.out_channels
        k = original_layer.kernel_size[0]
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = float(lora_alpha) / float(r)
        self.lora_A = nn.Parameter(torch.zeros(r * k, in_c * k))
        self.lora_B = nn.Parameter(torch.zeros(out_c * k, r * k))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.alpha = shared_alpha if shared_alpha is not None else nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lora_w = (self.lora_B @ self.lora_A).view(self.original_layer.weight.shape)
        gate = torch.sigmoid(self.alpha)
        combined = self.original_layer.weight + gate * self.scaling * lora_w
        return F.conv2d(
            x,
            combined,
            self.original_layer.bias,
            self.original_layer.stride,
            self.original_layer.padding,
            self.original_layer.dilation,
            self.original_layer.groups,
        )


def inject_shared_alpha_lora(
    model: nn.Module,
    target_submodules: List[str],
    r: int,
    lora_alpha: int,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, nn.Parameter]]:
    for p in model.parameters():
        p.requires_grad = False
    submodule_alphas: Dict[str, nn.Parameter] = {}
    for sub_name in target_submodules:
        parent = model.get_submodule(sub_name)
        shared_alpha = nn.Parameter(torch.zeros(1, device=device))
        submodule_alphas[sub_name] = shared_alpha
        for child_name, child_mod in list(parent.named_children()):
            if isinstance(child_mod, nn.Conv2d):
                layer = LoRALayer(child_mod, r=r, lora_alpha=lora_alpha, shared_alpha=shared_alpha).to(device)
                setattr(parent, child_name, layer)
    return model, submodule_alphas


def split_lora_and_alpha_params(
    model: nn.Module, submodule_alphas: Dict[str, nn.Parameter]
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    alpha_ids = {id(p) for p in submodule_alphas.values()}
    lora_params = [
        p for _, p in model.named_parameters() if p.requires_grad and id(p) not in alpha_ids
    ]
    alpha_params = list(submodule_alphas.values())
    return lora_params, alpha_params


def extract_lora_state_dict(
    model: nn.Module, selected_submodules: Optional[List[str]] = None
) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if selected_submodules is None or any(s in name for s in selected_submodules):
            out[name] = param.detach().cpu().clone()
    return out


def directional_clip_loss(
    output_images: torch.Tensor,
    input_images_01: torch.Tensor,
    clip_model: nn.Module,
    text_features: torch.Tensor,
) -> torch.Tensor:
    proc_out = CLIP_PREPROCESSOR(output_images.clamp(0.0, 1.0))
    proc_in = CLIP_PREPROCESSOR(input_images_01.clamp(0.0, 1.0))
    e_out = F.normalize(clip_model.encode_image(proc_out).float(), p=2, dim=-1)
    e_in = F.normalize(clip_model.encode_image(proc_in).float(), p=2, dim=-1)
    v_neg = F.normalize(text_features[0:1].float(), p=2, dim=-1)
    v_pos = F.normalize(text_features[1:2].float(), p=2, dim=-1)
    d_img = F.normalize(e_out - e_in, p=2, dim=-1, eps=1e-6)
    d_txt = F.normalize(v_pos - v_neg, p=2, dim=-1, eps=1e-6)
    cos_sim = (d_img @ d_txt.T).squeeze(-1)
    return (1.0 - cos_sim).mean()


class BilevelArchitect:
    def __init__(
        self,
        model: nn.Module,
        submodule_alphas: Dict[str, nn.Parameter],
        clip_model: nn.Module,
        text_features: torch.Tensor,
        w_loss_h2c: float,
        arch_lr: float = 3e-4,
        arch_weight_decay: float = 1e-3,
    ) -> None:
        self.model = model
        self.submodule_alphas = submodule_alphas
        self.clip_model = clip_model
        self.text_features = text_features
        self.w_loss_h2c = w_loss_h2c
        self.optimizer = torch.optim.AdamW(
            list(submodule_alphas.values()),
            lr=arch_lr,
            betas=(0.5, 0.999),
            weight_decay=arch_weight_decay,
        )

    def step(
        self,
        trn_x: torch.Tensor,
        trn_raw: torch.Tensor,
        val_x: torch.Tensor,
        val_raw: torch.Tensor,
        eta: float,
    ) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self.model.zero_grad(set_to_none=True)

        pred_val = self.model(val_x)
        val_loss = self.w_loss_h2c * directional_clip_loss(
            pred_val, val_raw, self.clip_model, self.text_features
        )
        val_loss.backward()

        lora_params, alpha_params = split_lora_and_alpha_params(self.model, self.submodule_alphas)
        dalpha = [
            a.grad.detach().clone() if a.grad is not None else torch.zeros_like(a)
            for a in alpha_params
        ]
        vec_f = [
            p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            for p in lora_params
        ]

        self.model.zero_grad(set_to_none=True)
        pred_trn = self.model(trn_x)
        lower_loss = self.w_loss_h2c * directional_clip_loss(
            pred_trn, trn_raw, self.clip_model, self.text_features
        )
        dfy = torch.autograd.grad(lower_loss, lora_params, retain_graph=True, allow_unused=True)

        gfyfy = torch.zeros((), device=trn_x.device, dtype=torch.float32)
        gFyfy = torch.zeros((), device=trn_x.device, dtype=torch.float32)
        for g_lo, g_hi in zip(dfy, vec_f):
            if g_lo is None:
                continue
            gfyfy = gfyfy + torch.sum(g_lo.float() * g_lo.float())
            gFyfy = gFyfy + torch.sum(g_hi.float() * g_lo.float())

        gn_loss = -(gFyfy.detach() / (gfyfy.detach() + 1e-8)) * lower_loss
        implicit_grads = torch.autograd.grad(gn_loss, alpha_params, allow_unused=True)

        for a_param, g, ig in zip(alpha_params, dalpha, implicit_grads):
            ig_t = torch.zeros_like(g) if ig is None else ig.detach()
            a_param.grad = (g - eta * ig_t).clone()

        self.optimizer.step()
        self.model.zero_grad(set_to_none=True)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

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
    psnrs: List[float] = []
    ssims: List[float] = []
    rows: List[Dict[str, object]] = []

    for idx, (x, y, rels) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = forward_padded_or_tiled(model, x, pad_mult=16)
        p_val = calc_psnr_rgb(pred, y)
        s_val = float(calc_ssim_torch(pred, y).item())
        psnrs.append(p_val)
        ssims.append(s_val)
        name = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
        rows.append({"image": name, "psnr": round(p_val, 4), "ssim": round(s_val, 5)})
        if sample_dir is not None and idx < max_samples_save:
            stem = Path(name).stem
            save_side_by_side(unnorm_clip(x), pred, sample_dir / f"{idx:02d}_{stem}.png", gt_01=y)

    if per_image_csv is not None and rows:
        per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "psnr", "ssim"])
            w.writeheader()
            w.writerows(rows)

    return float(np.mean(psnrs)), float(np.mean(ssims))


@torch.no_grad()
def evaluate_real_hazy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    clip_model: Optional[nn.Module] = None,
    text_features: Optional[torch.Tensor] = None,
    per_image_csv: Optional[Path] = None,
    sample_dir: Optional[Path] = None,
    max_samples_save: int = 12,
    use_pyiqa: bool = False,
) -> Dict[str, float]:
    model.eval()
    iqa_metrics = {}
    if use_pyiqa:
        try:
            import pyiqa
            for m_name in ("musiq", "niqe", "clipiqa"):
                try:
                    iqa_metrics[m_name] = pyiqa.create_metric(m_name, device=device)
                except Exception:
                    pass
        except ImportError:
            pass

    rows: List[Dict[str, object]] = []
    agg: Dict[str, List[float]] = {
        "mean_dl1": [],
        "delta_sky_br": [],
        "sky_br_out": [],
        "sky_br_in": [],
    }
    if clip_model is not None and text_features is not None:
        agg["clip_dir_loss"] = []
    for k in iqa_metrics:
        agg[k] = []

    for idx, (x_norm, x_raw, rels) in enumerate(loader):
        x_norm = x_norm.to(device, non_blocking=True)
        x_raw = x_raw.to(device, non_blocking=True)
        pred = forward_padded_or_tiled(model, x_norm, pad_mult=16)
        dl1 = float((pred - x_raw).abs().mean().item())
        br_in = calc_upper_sky_b_minus_r(x_raw)
        br_out = calc_upper_sky_b_minus_r(pred)
        dbr = br_out - br_in

        name = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
        row: Dict[str, object] = {
            "image": name,
            "mean_dl1": round(dl1, 5),
            "sky_br_in": round(br_in, 5),
            "sky_br_out": round(br_out, 5),
            "delta_sky_br": round(dbr, 5),
        }
        agg["mean_dl1"].append(dl1)
        agg["sky_br_in"].append(br_in)
        agg["sky_br_out"].append(br_out)
        agg["delta_sky_br"].append(dbr)

        if clip_model is not None and text_features is not None:
            cl = float(directional_clip_loss(pred, x_raw, clip_model, text_features).item())
            row["clip_dir_loss"] = round(cl, 5)
            agg["clip_dir_loss"].append(cl)

        for k, fn in iqa_metrics.items():
            try:
                val = float(fn(pred).item())
                row[k] = round(val, 4)
                agg[k].append(val)
            except Exception:
                row[k] = ""

        rows.append(row)
        if sample_dir is not None and idx < max_samples_save:
            safe_name = name.replace("/", "__")
            save_side_by_side(x_raw, pred, sample_dir / f"{idx:02d}_{Path(safe_name).stem}.png")

    if per_image_csv is not None and rows:
        per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    return {k: round(float(np.mean(v)), 5) for k, v in agg.items() if v}


# ---------------------------------------------------------------------------
# Stage 1: Base DEANet online M6_maritime_wide_online training
# ---------------------------------------------------------------------------

def get_warmup_cosine_lr(step: int, total_steps: int, warmup_steps: int, start_lr: float, end_lr: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return start_lr * float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return end_lr + 0.5 * (start_lr - end_lr) * (1.0 + math.cos(math.pi * progress))


def run_stage1_base(
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    sw: Optional[SwanLabTracker] = None,
) -> Path:
    s1_dir = out_dir / "stage1_base"
    ckpt_dir = s1_dir / "weights"
    resume_dir = out_dir / "resume"
    sample_dir = s1_dir / "val_samples"
    for d in (s1_dir, ckpt_dir, resume_dir, sample_dir):
        d.mkdir(parents=True, exist_ok=True)

    loss_csv = s1_dir / "loss_stage1.csv"
    val_csv = s1_dir / "val_stage1.csv"
    resume_path = resume_dir / "stage1_resume_latest.pth"
    best_raw_path = ckpt_dir / "base_train_best_raw.pth"
    best_ema_path = ckpt_dir / "base_train_best_ema.pth"
    final_ema_path = ckpt_dir / "base_train_final_ema.pth"

    data_root = Path(args.data_root)
    synth_kwargs = dict(DEFAULT_020A_SYNTH_KWARGS)
    train_ds = OnlineMaritimeHazePairDataset(
        dataroot_gt=str(data_root / "synthetic" / "train" / "gt"),
        dataroot_depth=str(data_root / "synthetic" / "train" / "depth"),
        meta_info_file=str(data_root / "synthetic" / "meta_info_train.txt"),
        priors_json=args.priors_json,
        synth_method="M6_maritime_wide_online",
        synth_kwargs=synth_kwargs,
        resize_short_side_range=(args.resize_short_min, args.resize_short_max),
        max_synth_long_side=args.max_synth_long_side,
        crop_size=args.crop_size,
        use_hflip=True,
        use_rot=False,
        input_norm="clip",
        enlarge_ratio=10,
    )
    val_meta = data_root / "synthetic" / args.val_meta
    val_ds = PairedMaritimeEvalDataset(
        dataroot_lq=str(data_root / "synthetic" / "val" / "lq"),
        dataroot_gt=str(data_root / "synthetic" / "val" / "gt"),
        meta_info_file=str(val_meta) if val_meta.exists() else None,
        input_norm="clip",
        max_samples=args.val_max_samples,
    )

    loader_train = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    loader_val = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=min(4, args.num_workers),
        pin_memory=True,
    )

    model = DEANet(base_dim=32).to(device)
    if args.init_base_train_ckpt:
        sd = torch.load(args.init_base_train_ckpt, map_location="cpu")
        model.load_state_dict(sd, strict=True)
        logger.info(f"[Stage1] Initialized DEANet from {args.init_base_train_ckpt}")

    ema_model = copy.deepcopy(model).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad = False

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"[Stage1] DEANet params={n_params:,} | train_unique={train_ds.num_unique} | val={len(val_ds)} | "
        f"airlight_bank={0 if train_ds.synthesizer.airlight_bank is None else len(train_ds.synthesizer.airlight_bank)}"
    )
    logger.info(
        f"[Stage1] A100 config: iters={args.stage1_iters}, bs={args.batch_size}x{args.grad_accum}, "
        f"crop={args.crop_size}, resize_short=[{args.resize_short_min},{args.resize_short_max}], "
        f"lr={args.stage1_lr}->{args.stage1_end_lr} (warmup={args.warmup_iters}), "
        f"ema={args.ema_decay}, amp={args.amp_dtype}"
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.stage1_lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    use_amp = args.amp_dtype in ("bf16", "fp16") and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp_dtype == "fp16" and device.type == "cuda"))
    criterion = nn.L1Loss()

    start_step = 0
    best_psnr = -1.0
    best_ssim = -1.0
    best_source = "ema"

    if args.resume != "none":
        rp = resume_path if args.resume == "auto" else Path(args.resume)
        if rp.exists():
            ck = torch.load(rp, map_location=device)
            model.load_state_dict(ck["model"])
            ema_model.load_state_dict(ck["ema_model"])
            optimizer.load_state_dict(ck["optimizer"])
            if "scaler" in ck and scaler.is_enabled():
                scaler.load_state_dict(ck["scaler"])
            start_step = int(ck["step"])
            best_psnr = float(ck.get("best_psnr", -1.0))
            best_ssim = float(ck.get("best_ssim", -1.0))
            best_source = str(ck.get("best_source", "ema"))
            logger.info(
                f"[Stage1] Resumed from {rp} at step {start_step}/{args.stage1_iters} "
                f"(best_psnr={best_psnr:.4f}, best_ssim={best_ssim:.4f}, src={best_source})"
            )
            trim_csv_after_step(loss_csv, "step", start_step, logger)
            trim_csv_after_step(val_csv, "step", start_step, logger)
            if sw is not None and getattr(args, "swanlab_backfill_csv", True):
                sw.backfill_stage1_csv(loss_csv, val_csv, start_step)

    if start_step >= args.stage1_iters:
        logger.info("[Stage1] Already completed target iterations; skipping training loop.")
        return best_ema_path if best_ema_path.exists() else final_ema_path

    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(log_dir=str(s1_dir / "tb"))
    except Exception:
        pass

    train_iter = iter(loader_train)
    t_window = time.perf_counter()
    data_time_sum = 0.0
    loss_sum = 0.0
    count_sum = 0

    for step in range(start_step + 1, args.stage1_iters + 1):
        model.train()
        lr = get_warmup_cosine_lr(
            step, args.stage1_iters, args.warmup_iters, args.stage1_lr, args.stage1_end_lr
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            td0 = time.perf_counter()
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(loader_train)
                x, y = next(train_iter)
            data_time_sum += time.perf_counter() - td0

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                pred = model(x)
                loss = criterion(pred, y) / float(args.grad_accum)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if args.grad_clip > 0:
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        update_ema(ema_model, model, args.ema_decay)

        loss_sum += step_loss
        count_sum += 1

        if step % args.log_freq == 0 or step == 1 or step == args.stage1_iters:
            dt = time.perf_counter() - t_window
            sec_per_step = dt / max(1, count_sum)
            data_per_step = data_time_sum / max(1, count_sum)
            avg_loss = loss_sum / max(1, count_sum)
            eta_h = (args.stage1_iters - step) * sec_per_step / 3600.0
            mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            logger.info(
                f"[Stage1] step {step:>6d}/{args.stage1_iters} | l1={avg_loss:.5f} | lr={lr:.3e} | "
                f"s/it={sec_per_step:.3f} (data={data_per_step:.3f}) | vram={mem_gb:.2f}GB | eta={eta_h:.2f}h"
            )
            append_csv(
                loss_csv,
                {
                    "step": step,
                    "loss_l1": round(avg_loss, 6),
                    "lr": f"{lr:.6e}",
                    "sec_per_iter": round(sec_per_step, 4),
                    "data_sec": round(data_per_step, 4),
                    "vram_gb": round(mem_gb, 2),
                },
                ["step", "loss_l1", "lr", "sec_per_iter", "data_sec", "vram_gb"],
            )
            if tb_writer is not None:
                tb_writer.add_scalar("stage1/loss_l1", avg_loss, step)
                tb_writer.add_scalar("stage1/lr", lr, step)
            if sw is not None:
                sw.log(
                    {
                        "stage1/loss_l1": avg_loss,
                        "stage1/lr": lr,
                        "stage1/sec_per_iter": sec_per_step,
                        "stage1/data_sec": data_per_step,
                        "stage1/vram_gb": mem_gb,
                    },
                    step=step,
                )
            t_window = time.perf_counter()
            data_time_sum = 0.0
            loss_sum = 0.0
            count_sum = 0

        if step % args.save_freq == 0 and step % args.val_freq != 0:
            atomic_torch_save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else {},
                    "best_psnr": best_psnr,
                    "best_ssim": best_ssim,
                    "best_source": best_source,
                },
                resume_path,
            )
            logger.info(f"[Stage1] Saved rolling resume checkpoint @ step {step}")

        if step % args.val_freq == 0 or step == args.stage1_iters:
            tv0 = time.perf_counter()
            psnr_raw, ssim_raw = evaluate_paired(model, loader_val, device)
            psnr_ema, ssim_ema = evaluate_paired(
                ema_model,
                loader_val,
                device,
                sample_dir=(sample_dir / f"step_{step:06d}") if args.save_val_samples else None,
                max_samples_save=6,
            )
            is_best = False
            cand_psnr, cand_ssim, cand_src = (
                (psnr_ema, ssim_ema, "ema") if psnr_ema >= psnr_raw else (psnr_raw, ssim_raw, "raw")
            )
            if cand_psnr > best_psnr:
                best_psnr = cand_psnr
                best_ssim = cand_ssim
                best_source = cand_src
                is_best = True
                atomic_torch_save(model.state_dict(), best_raw_path)
                atomic_torch_save(ema_model.state_dict(), best_ema_path)

            logger.info(
                f"[Stage1][VAL] step {step:>6d} ({time.perf_counter()-tv0:.1f}s) | "
                f"raw: {psnr_raw:.4f} dB / {ssim_raw:.4f} | "
                f"ema: {psnr_ema:.4f} dB / {ssim_ema:.4f} | "
                f"best: {best_psnr:.4f} dB ({best_source}) {'*NEW BEST*' if is_best else ''}"
            )
            append_csv(
                val_csv,
                {
                    "step": step,
                    "psnr_raw": round(psnr_raw, 4),
                    "ssim_raw": round(ssim_raw, 5),
                    "psnr_ema": round(psnr_ema, 4),
                    "ssim_ema": round(ssim_ema, 5),
                    "best_psnr": round(best_psnr, 4),
                    "best_ssim": round(best_ssim, 5),
                    "best_source": best_source,
                },
                ["step", "psnr_raw", "ssim_raw", "psnr_ema", "ssim_ema", "best_psnr", "best_ssim", "best_source"],
            )
            if tb_writer is not None:
                tb_writer.add_scalar("stage1_val/psnr_raw", psnr_raw, step)
                tb_writer.add_scalar("stage1_val/psnr_ema", psnr_ema, step)
                tb_writer.add_scalar("stage1_val/ssim_ema", ssim_ema, step)

            atomic_torch_save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else {},
                    "best_psnr": best_psnr,
                    "best_ssim": best_ssim,
                    "best_source": best_source,
                },
                resume_path,
            )
            curve_path = s1_dir / "curves_stage1.png"
            plot_curves_stage1(loss_csv, val_csv, curve_path)
            if sw is not None:
                sw.log(
                    {
                        "stage1_val/psnr_raw": psnr_raw,
                        "stage1_val/ssim_raw": ssim_raw,
                        "stage1_val/psnr_ema": psnr_ema,
                        "stage1_val/ssim_ema": ssim_ema,
                        "stage1_val/best_psnr": best_psnr,
                        "stage1_val/best_ssim": best_ssim,
                    },
                    step=step,
                )
                step_vis_dir = sample_dir / f"step_{step:06d}"
                if step_vis_dir.is_dir():
                    sw.log_images("stage1_val/samples", sorted(step_vis_dir.glob("*.png")), step=step, max_items=4)
                if curve_path.is_file():
                    sw.log_images("stage1_val/curves", [curve_path], step=step, max_items=1)

    atomic_torch_save(ema_model.state_dict(), final_ema_path)
    if tb_writer is not None:
        tb_writer.close()

    chosen = best_ema_path if (best_source == "ema" and best_ema_path.exists()) else best_raw_path
    if not chosen.exists():
        chosen = final_ema_path
    logger.info(f"[Stage1] Finished! Best={best_psnr:.4f} dB / {best_ssim:.4f} ({best_source}) -> {chosen}")
    return chosen


# ---------------------------------------------------------------------------
# Stage 2: BiLaLoRA Bilevel Search + Top-K LoRA Fine-tuning on real_hazy/train
# ---------------------------------------------------------------------------

def load_clip_vit_b32(clip_dir: Path, device: torch.device, logger: logging.Logger):
    import clip
    clip_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"[CLIP] Loading ViT-B/32 (download_root={clip_dir})...")
    clip_model, _ = clip.load("ViT-B/32", device=torch.device("cpu"), download_root=str(clip_dir))
    clip_model = clip_model.to(device).eval()
    for p in clip_model.parameters():
        p.requires_grad = False
    prompts = ["a photo with haze", "a clear photo"]
    with torch.no_grad():
        tokens = clip.tokenize(prompts).to(device)
        text_features = clip_model.encode_text(tokens).detach()
    return clip_model, text_features


def run_stage2_lora(
    args: argparse.Namespace,
    base_reparam_path: Path,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    sw: Optional[SwanLabTracker] = None,
) -> Tuple[Path, Path]:
    s2_dir = out_dir / "stage2_lora"
    ckpt_dir = s2_dir / "weights"
    resume_dir = out_dir / "resume"
    sample_dir = s2_dir / "val_samples"
    for d in (s2_dir, ckpt_dir, resume_dir, sample_dir):
        d.mkdir(parents=True, exist_ok=True)

    loss_csv = s2_dir / "loss_stage2.csv"
    val_csv = s2_dir / "val_stage2.csv"
    arch_json = s2_dir / "architecture_gates.json"
    resume_path = resume_dir / "stage2_resume_latest.pth"
    best_lora_path = ckpt_dir / "LoRA_best.pth"
    best_clip_lora_path = ckpt_dir / "LoRA_best_clip.pth"
    final_lora_path = ckpt_dir / "LoRA_final.pth"

    clip_model, text_features = load_clip_vit_b32(Path(args.clip_dir), device, logger)

    data_root = Path(args.data_root)
    real_train_ds = UnpairedRealHazyDataset(
        root=str(data_root / "real_hazy" / "train"),
        crop_size=args.lora_crop_size,
        train=True,
        use_hflip=True,
        input_norm="clip",
    )
    n_total = len(real_train_ds)
    n_trn = n_total // 2
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n_total, generator=g).tolist()
    ds_trn = Subset(real_train_ds, perm[:n_trn])
    ds_val = Subset(real_train_ds, perm[n_trn:])

    loader_w = DataLoader(
        ds_trn, batch_size=args.lora_batch_size, shuffle=True,
        num_workers=min(6, args.num_workers), pin_memory=True,
    )
    loader_a = DataLoader(
        ds_val, batch_size=args.lora_batch_size, shuffle=True,
        num_workers=min(6, args.num_workers), pin_memory=True,
    )

    val_meta = data_root / "synthetic" / args.val_meta
    syn_val_loader = DataLoader(
        PairedMaritimeEvalDataset(
            dataroot_lq=str(data_root / "synthetic" / "val" / "lq"),
            dataroot_gt=str(data_root / "synthetic" / "val" / "gt"),
            meta_info_file=str(val_meta) if val_meta.exists() else None,
            input_norm="clip",
            max_samples=args.val_max_samples,
        ),
        batch_size=1, shuffle=False, num_workers=min(4, args.num_workers), pin_memory=True,
    )
    real_val_loader = DataLoader(
        UnpairedRealHazyDataset(
            root=str(data_root / "real_hazy" / "val"),
            crop_size=None, train=False, input_norm="clip",
        ),
        batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=True,
    )

    total_epochs = args.lora_epochs
    search_epochs = max(1, min(args.lora_search_epochs, total_epochs))

    def _build_fresh_base() -> Backbonecs:
        m = Backbonecs(base_dim=32).to(device)
        m.load_state_dict(torch.load(base_reparam_path, map_location=device), strict=True)
        return m

    lora_model, submodule_alphas = inject_shared_alpha_lora(
        _build_fresh_base(), LORA_SEARCH_SPACE, r=args.lora_r, lora_alpha=args.lora_alpha, device=device
    )
    lora_params, _ = split_lora_and_alpha_params(lora_model, submodule_alphas)
    w_optim = torch.optim.Adam(lora_params, lr=args.lora_lr, betas=(0.9, 0.999), eps=1e-8)
    architect = BilevelArchitect(
        lora_model, submodule_alphas, clip_model, text_features,
        w_loss_h2c=args.w_loss_h2c, arch_lr=args.alpha_lr, arch_weight_decay=args.alpha_weight_decay,
    )

    start_epoch = 0
    switched = False
    selected_submodules: Optional[List[str]] = None
    best_score = -1e9
    best_clip_loss = 1e9
    arch_history: Dict[str, Dict[str, Dict[str, float]]] = {}

    if args.resume != "none" and resume_path.exists():
        ck = torch.load(resume_path, map_location=device)
        switched = bool(ck["switched"])
        selected_submodules = ck.get("selected_submodules")
        target = selected_submodules if (switched and selected_submodules) else LORA_SEARCH_SPACE
        lora_model, submodule_alphas = inject_shared_alpha_lora(
            _build_fresh_base(), target, r=args.lora_r, lora_alpha=args.lora_alpha, device=device
        )
        lora_model.load_state_dict(ck["lora_state_dict"], strict=False)
        lora_params, _ = split_lora_and_alpha_params(lora_model, submodule_alphas)
        w_optim = torch.optim.Adam(lora_params, lr=args.lora_lr, betas=(0.9, 0.999), eps=1e-8)
        w_optim.load_state_dict(ck["w_optim"])
        architect = BilevelArchitect(
            lora_model, submodule_alphas, clip_model, text_features,
            w_loss_h2c=args.w_loss_h2c, arch_lr=args.alpha_lr, arch_weight_decay=args.alpha_weight_decay,
        )
        if not switched and "arch_optim" in ck:
            architect.optimizer.load_state_dict(ck["arch_optim"])
        start_epoch = int(ck["epoch"])
        best_score = float(ck.get("best_score", -1e9))
        arch_history = ck.get("arch_history", {})
        logger.info(
            f"[Stage2] Resumed from {resume_path} at epoch {start_epoch}/{total_epochs} "
            f"(switched={switched}, selected={selected_submodules})"
        )

    logger.info(
        f"[Stage2] real_hazy/train={n_total} ({len(ds_trn)} w / {len(ds_val)} alpha) | "
        f"epochs={total_epochs} (search={search_epochs}, finetune={total_epochs - search_epochs}) | "
        f"r={args.lora_r}, alpha={args.lora_alpha}, top_k={args.top_k_lora}, lr={args.lora_lr}, bs={args.lora_batch_size}"
    )

    steps_per_epoch = len(loader_w)
    total_steps = total_epochs * max(1, steps_per_epoch)

    for epoch in range(start_epoch + 1, total_epochs + 1):
        if epoch == search_epochs + 1 and not switched:
            ranked = sorted(
                ((name, float(torch.sigmoid(p).item())) for name, p in submodule_alphas.items()),
                key=lambda x: x[1],
                reverse=True,
            )
            selected_submodules = [name for name, _ in ranked[: args.top_k_lora]]
            logger.info(f"[Stage2] Switching to Top-{args.top_k_lora} LoRA fine-tuning: {selected_submodules}")
            carried_sd = extract_lora_state_dict(lora_model, selected_submodules)
            lora_model, submodule_alphas = inject_shared_alpha_lora(
                _build_fresh_base(), selected_submodules,
                r=args.lora_r, lora_alpha=args.lora_alpha, device=device,
            )
            lora_model.load_state_dict(carried_sd, strict=False)
            lora_params, _ = split_lora_and_alpha_params(lora_model, submodule_alphas)
            # Freeze alpha gates during fine-tuning or allow standard joint update (match official paper: keep w_optim on all trainable LoRA+alpha)
            trainable_ft = [p for p in lora_model.parameters() if p.requires_grad]
            w_optim = torch.optim.Adam(trainable_ft, lr=args.lora_lr, betas=(0.9, 0.999), eps=1e-8)
            switched = True

        lora_model.train()
        iter_a = iter(loader_a)
        ep_losses: List[float] = []
        t_ep = time.perf_counter()

        for b_idx, (trn_x, trn_raw) in enumerate(loader_w):
            g_step = (epoch - 1) * steps_per_epoch + b_idx + 1
            lr = get_warmup_cosine_lr(g_step, total_steps, 0, args.lora_lr, args.lora_end_lr)
            for pg in w_optim.param_groups:
                pg["lr"] = lr

            trn_x = trn_x.to(device, non_blocking=True)
            trn_raw = trn_raw.to(device, non_blocking=True)

            if not switched:
                try:
                    val_x, val_raw = next(iter_a)
                except StopIteration:
                    iter_a = iter(loader_a)
                    val_x, val_raw = next(iter_a)
                val_x = val_x.to(device, non_blocking=True)
                val_raw = val_raw.to(device, non_blocking=True)
                architect.step(trn_x, trn_raw, val_x, val_raw, eta=lr)

            w_optim.zero_grad(set_to_none=True)
            pred = lora_model(trn_x)
            loss = args.w_loss_h2c * directional_clip_loss(pred, trn_raw, clip_model, text_features)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in lora_model.parameters() if p.requires_grad], args.lora_grad_clip
            )
            w_optim.step()
            l_val = float(loss.item())
            ep_losses.append(l_val)
            append_csv(
                loss_csv,
                {
                    "global_step": g_step,
                    "epoch": epoch,
                    "mode": "finetune" if switched else "bilevel",
                    "clip_loss": round(l_val, 6),
                    "lr": f"{lr:.6e}",
                },
                ["global_step", "epoch", "mode", "clip_loss", "lr"],
            )

        avg_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        gates = {
            name: {"alpha": round(float(p.item()), 6), "gate": round(float(torch.sigmoid(p).item()), 6)}
            for name, p in submodule_alphas.items()
        }
        arch_history[f"epoch_{epoch}"] = gates
        arch_json.write_text(json.dumps(arch_history, indent=2), encoding="utf-8")

        # Build dual-key LoRA checkpoint (compatible with BOTH BiLaLoRA_Eval and BiLaLoRA_Test/infer_worker)
        if switched and selected_submodules is not None:
            active_layers = list(selected_submodules)
        else:
            ranked = sorted(gates.items(), key=lambda kv: kv[1]["gate"], reverse=True)
            active_layers = [k for k, _ in ranked[: args.top_k_lora]]
        lora_sd = extract_lora_state_dict(lora_model, active_layers)
        cfg_dict = {
            "selected_layers": active_layers,
            "r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "top_k": len(active_layers),
            "is_finetuned": switched,
            "epoch": epoch,
        }
        ckpt_payload = {
            "lora_state_dict": lora_sd,
            "lora_config": cfg_dict,
            "nas_lora_config": cfg_dict,
        }

        val_freq = max(1, int(getattr(args, "lora_val_freq", 1)))
        do_val = (
            epoch == 1
            or epoch == search_epochs
            or epoch == search_epochs + 1
            or epoch % val_freq == 0
            or epoch == total_epochs
        )
        mode_str = "finetune" if switched else "bilevel"
        if not do_val:
            if epoch % max(1, val_freq // 2) == 0:
                logger.info(
                    f"[Stage2][{mode_str}] ep {epoch:>3d}/{total_epochs} (step {g_step}/{total_steps}, "
                    f"{time.perf_counter()-t_ep:.1f}s) | clip_loss={avg_loss:.5f} | lr={lr:.2e}"
                )
            continue

        # Validate on synthetic val_fast200 + real_hazy/val
        syn_psnr, syn_ssim = evaluate_paired(lora_model, syn_val_loader, device)
        vis_every = max(5, val_freq * 3)
        save_vis = args.save_val_samples and (epoch == 1 or epoch == search_epochs or epoch % vis_every == 0 or epoch == total_epochs)
        real_stats = evaluate_real_hazy(
            lora_model,
            real_val_loader,
            device,
            clip_model=clip_model,
            text_features=text_features,
            sample_dir=(sample_dir / f"epoch_{epoch:03d}") if save_vis else None,
            max_samples_save=6,
        )

        # Select best checkpoint faithfully by synthetic val PSNR (matching official BiLaLoRA_Train.py)
        is_best = False
        if (switched or total_epochs == search_epochs) and syn_psnr > best_score:
            best_score = syn_psnr
            is_best = True
            atomic_torch_save(ckpt_payload, best_lora_path)
        elif not best_lora_path.exists():
            atomic_torch_save(ckpt_payload, best_lora_path)

        # Also track lowest real-val directional CLIP loss during fine-tuning
        is_best_clip = False
        r_clip_val = real_stats.get("clip_dir_loss")
        if r_clip_val is not None and (switched or total_epochs == search_epochs) and float(r_clip_val) < best_clip_loss:
            best_clip_loss = float(r_clip_val)
            is_best_clip = True
            atomic_torch_save(ckpt_payload, best_clip_lora_path)
        elif not best_clip_lora_path.exists():
            atomic_torch_save(ckpt_payload, best_clip_lora_path)

        logger.info(
            f"[Stage2][{mode_str}] ep {epoch:>3d}/{total_epochs} (step {g_step}/{total_steps}, "
            f"{time.perf_counter()-t_ep:.1f}s) | "
            f"clip_loss={avg_loss:.5f} | syn_val={syn_psnr:.4f}dB/{syn_ssim:.4f} | "
            f"real_clip={real_stats.get('clip_dir_loss', 0):.4f} | "
            f"real_dL1={real_stats.get('mean_dl1', 0):.4f} | "
            f"real_Δsky(B-R)={real_stats.get('delta_sky_br', 0):+.4f} "
            f"{'*BEST*' if is_best else ''}{'*BEST_CLIP*' if is_best_clip else ''}"
        )
        append_csv(
            val_csv,
            {
                "epoch": epoch,
                "mode": mode_str,
                "avg_clip_loss": round(avg_loss, 6),
                "syn_val_psnr": round(syn_psnr, 4),
                "syn_val_ssim": round(syn_ssim, 5),
                "real_val_clip_loss": real_stats.get("clip_dir_loss", ""),
                "real_val_dl1": real_stats.get("mean_dl1", ""),
                "real_val_delta_sky_br": real_stats.get("delta_sky_br", ""),
                "active_layers": ",".join(active_layers),
            },
            [
                "epoch", "mode", "avg_clip_loss", "syn_val_psnr", "syn_val_ssim",
                "real_val_clip_loss", "real_val_dl1", "real_val_delta_sky_br", "active_layers",
            ],
        )

        # Save rolling resume checkpoint
        atomic_torch_save(
            {
                "epoch": epoch,
                "switched": switched,
                "selected_submodules": selected_submodules,
                "lora_state_dict": extract_lora_state_dict(lora_model),
                "w_optim": w_optim.state_dict(),
                "arch_optim": architect.optimizer.state_dict(),
                "best_score": best_score,
                "arch_history": arch_history,
            },
            resume_path,
        )
        s2_curve = s2_dir / "curves_stage2.png"
        plot_curves_stage2(val_csv, s2_curve)
        if sw is not None:
            s2_step = int(args.stage1_iters) + int(epoch)
            s2_payload: Dict[str, object] = {
                "stage2/epoch": epoch,
                "stage2/clip_loss": avg_loss,
                "stage2/lr": lr,
                "stage2/syn_val_psnr": syn_psnr,
                "stage2/syn_val_ssim": syn_ssim,
            }
            if "clip_dir_loss" in real_stats:
                s2_payload["stage2/real_val_clip_loss"] = float(real_stats["clip_dir_loss"])
            if "mean_dl1" in real_stats:
                s2_payload["stage2/real_val_dl1"] = float(real_stats["mean_dl1"])
            if "delta_sky_br" in real_stats:
                s2_payload["stage2/real_val_delta_sky_br"] = float(real_stats["delta_sky_br"])
            for gname, gval in gates.items():
                s2_payload[f"stage2_gates/{gname}"] = float(gval["gate"])
            sw.log(s2_payload, step=s2_step)
            ep_vis_dir = sample_dir / f"epoch_{epoch:03d}"
            if save_vis and ep_vis_dir.is_dir():
                sw.log_images("stage2/samples", sorted(ep_vis_dir.glob("*.png")), step=s2_step, max_items=4)
            if s2_curve.is_file():
                sw.log_images("stage2/curves", [s2_curve], step=s2_step, max_items=1)

    atomic_torch_save(ckpt_payload, final_lora_path)
    logger.info(f"[Stage2] Finished! Best={best_lora_path}, Final={final_lora_path}")
    return best_lora_path, final_lora_path


# ---------------------------------------------------------------------------
# Final full evaluation on MaritimeHazeV2 val/test + real_hazy val/test
# ---------------------------------------------------------------------------

def run_final_eval(
    args: argparse.Namespace,
    base_reparam_path: Path,
    lora_paths: Dict[str, Path],
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    sw: Optional[SwanLabTracker] = None,
) -> Dict[str, object]:
    eval_dir = out_dir / "final_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    clip_model, text_features = (None, None)
    try:
        clip_model, text_features = load_clip_vit_b32(Path(args.clip_dir), device, logger)
    except Exception as e:
        logger.warning(f"[Eval] Could not load CLIP for real_hazy diagnostic ({e}).")

    summary: Dict[str, object] = {
        "model": "01_2026_BiLaLoRA",
        "dataset": "MaritimeHazeV2",
        "synth_method": "M6_maritime_wide_online",
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "arms": {},
    }

    arms: List[Tuple[str, Optional[Path]]] = [("base_reparam", None)]
    for tag, lp in lora_paths.items():
        if lp.exists():
            arms.append((tag, lp))

    for arm_name, lora_path in arms:
        logger.info(f"[Eval] Evaluating arm: {arm_name}")
        m = Backbonecs(base_dim=32).to(device)
        m.load_state_dict(torch.load(base_reparam_path, map_location=device), strict=True)
        if lora_path is not None:
            ck = torch.load(lora_path, map_location=device)
            cfg = ck.get("nas_lora_config") or ck["lora_config"]
            m, _ = inject_shared_alpha_lora(
                m, cfg["selected_layers"], r=cfg["r"], lora_alpha=cfg["lora_alpha"], device=device
            )
            m.load_state_dict(ck["lora_state_dict"], strict=False)
        m.eval()

        arm_res: Dict[str, object] = {}
        for split_name, meta_name in [("syn_val", "meta_info_val.txt"), ("syn_test", "meta_info_test.txt")]:
            sub = "val" if split_name == "syn_val" else "test"
            meta_p = data_root / "synthetic" / meta_name
            ds = PairedMaritimeEvalDataset(
                dataroot_lq=str(data_root / "synthetic" / sub / "lq"),
                dataroot_gt=str(data_root / "synthetic" / sub / "gt"),
                meta_info_file=str(meta_p) if meta_p.exists() else None,
                input_norm="clip",
                max_samples=args.eval_max_samples,
            )
            dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=min(4, args.num_workers), pin_memory=True)
            psnr_v, ssim_v = evaluate_paired(
                m, dl, device,
                per_image_csv=eval_dir / f"{arm_name}_{split_name}.csv",
                sample_dir=eval_dir / "samples" / f"{arm_name}_{split_name}",
                max_samples_save=10,
            )
            arm_res[split_name] = {"n": len(ds), "psnr": round(psnr_v, 4), "ssim": round(ssim_v, 5)}
            logger.info(f"  {arm_name} | {split_name} (n={len(ds)}): PSNR={psnr_v:.4f} dB, SSIM={ssim_v:.5f}")

        for rsplit in ("val", "test"):
            rdir = data_root / "real_hazy" / rsplit
            if not rdir.is_dir():
                continue
            ds_r = UnpairedRealHazyDataset(root=str(rdir), crop_size=None, train=False, input_norm="clip")
            dl_r = DataLoader(ds_r, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=True)
            rstats = evaluate_real_hazy(
                m, dl_r, device,
                clip_model=clip_model,
                text_features=text_features,
                per_image_csv=eval_dir / f"{arm_name}_real_{rsplit}.csv",
                sample_dir=eval_dir / "samples" / f"{arm_name}_real_{rsplit}",
                max_samples_save=10,
                use_pyiqa=args.eval_pyiqa,
            )
            rstats["n"] = len(ds_r)
            arm_res[f"real_{rsplit}"] = rstats
            logger.info(f"  {arm_name} | real_{rsplit} (n={len(ds_r)}): {rstats}")

        summary["arms"][arm_name] = arm_res

    sum_path = eval_dir / "final_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"[Eval] Summary written -> {sum_path}")
    if sw is not None:
        eval_step = int(args.stage1_iters) + int(args.lora_epochs) + 1
        flat_metrics: Dict[str, object] = {}
        for arm_name, arm_dict in summary.get("arms", {}).items():
            if not isinstance(arm_dict, dict):
                continue
            for sp_name, sp_dict in arm_dict.items():
                if not isinstance(sp_dict, dict):
                    continue
                for mk, mv in sp_dict.items():
                    if isinstance(mv, (int, float)) and mk != "n":
                        flat_metrics[f"final_eval/{arm_name}/{sp_name}_{mk}"] = float(mv)
        if flat_metrics:
            sw.log(flat_metrics, step=eval_step)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="BiLaLoRA MaritimeHazeV2 online-synthesis A100 trainer")
    ap.add_argument("--stage", choices=["all", "base", "reparam", "lora", "eval", "lora_eval"], default="all")
    ap.add_argument("--data_root", type=str, default=str(REPO_ROOT / "datasets" / "MaritimeHazeV2"))
    ap.add_argument("--priors_json", type=str, default=DEFAULT_020A_PRIORS_JSON)
    ap.add_argument("--clip_dir", type=str, default=str(THIS_DIR / "clip_model"))
    ap.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "outputs" / "01_2026_BiLaLoRA_MHv2_online"))
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or explicit checkpoint path")
    ap.add_argument("--cleanup_resume_on_finish", action="store_true",
                    help="Delete rolling resume/ checkpoints after all requested stages finish cleanly")

    # Stage 1 (Base DEANet online M6_maritime_wide_online) — A100 defaults aligned with BasicSR 020a
    ap.add_argument("--stage1_iters", type=int, default=60000,
                    help="Total Stage-1 iterations (60k @ bs=16,512 -> ~3-4h on A100; set 100000 to exactly match 020a)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--crop_size", type=int, default=512)
    ap.add_argument("--resize_short_min", type=int, default=512)
    ap.add_argument("--resize_short_max", type=int, default=768)
    ap.add_argument("--max_synth_long_side", type=int, default=1600)
    ap.add_argument("--stage1_lr", type=float, default=2e-4)
    ap.add_argument("--stage1_end_lr", type=float, default=1e-6)
    ap.add_argument("--warmup_iters", type=int, default=500)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--amp_dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--init_base_train_ckpt", type=str, default="")
    ap.add_argument("--log_freq", type=int, default=100)
    ap.add_argument("--val_freq", type=int, default=2500)
    ap.add_argument("--save_freq", type=int, default=1000)
    ap.add_argument("--val_meta", type=str, default="meta_info_val_fast200.txt")
    ap.add_argument("--val_max_samples", type=int, default=None)
    ap.add_argument("--save_val_samples", action="store_true", default=True)
    ap.add_argument("--no_save_val_samples", action="store_false", dest="save_val_samples")

    # Stage 2 (BiLaLoRA Bilevel Search + Top-K Fine-tuning on real_hazy/train)
    ap.add_argument("--base_reparam_ckpt", type=str, default="")
    ap.add_argument("--lora_epochs", type=int, default=30)
    ap.add_argument("--lora_search_epochs", type=int, default=5)
    ap.add_argument("--lora_val_freq", type=int, default=1, help="Validate every N LoRA epochs (plus first/switch/last)")
    ap.add_argument("--lora_batch_size", type=int, default=24)
    ap.add_argument("--lora_crop_size", type=int, default=256)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--top_k_lora", type=int, default=3)
    ap.add_argument("--lora_lr", type=float, default=2e-5)
    ap.add_argument("--lora_end_lr", type=float, default=5e-6)
    ap.add_argument("--alpha_lr", type=float, default=3e-4)
    ap.add_argument("--alpha_weight_decay", type=float, default=1e-3)
    ap.add_argument("--w_loss_h2c", type=float, default=1.0)
    ap.add_argument("--lora_grad_clip", type=float, default=5.0)

    # Final eval
    ap.add_argument("--eval_max_samples", type=int, default=None)
    ap.add_argument("--eval_pyiqa", action="store_true", default=True)
    ap.add_argument("--no_eval_pyiqa", action="store_false", dest="eval_pyiqa")

    # SwanLab experiment tracking (optional, opt-in)
    ap.add_argument("--swanlab", action="store_true", default=False, help="Enable SwanLab cloud/local tracking")
    ap.add_argument("--swanlab_project", type=str, default="dehaze")
    ap.add_argument("--swanlab_name", type=str, default="", help="Defaults to out_dir basename")
    ap.add_argument("--swanlab_mode", choices=["online", "offline", "local", "disabled"], default="online")
    ap.add_argument("--swanlab_workspace", type=str, default="")
    ap.add_argument("--swanlab_tags", type=str, default="DehazeBench,BiLaLoRA,MaritimeHazeV2,M6online")
    ap.add_argument("--swanlab_description", type=str, default="")
    ap.add_argument("--swanlab_resume_id", type=str, default="", help="Existing SwanLab run ID (auto-read from swanlab_run_id.txt on resume)")
    ap.add_argument("--swanlab_backfill_csv", action="store_true", default=True,
                    help="When creating a new SwanLab run while resuming Stage 1, replay prior loss/val CSV rows")
    ap.add_argument("--no_swanlab_backfill_csv", action="store_false", dest="swanlab_backfill_csv")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "train.log")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if args.amp_dtype == "bf16" and cap < (8, 0):
            logger.warning(f"GPU {gpu_name} (sm_{cap[0]}{cap[1]}) lacks native bf16; falling back to fp16.")
            args.amp_dtype = "fp16"
        logger.info(f"Device: {gpu_name} (sm_{cap[0]}{cap[1]}, {vram_gb:.1f} GB VRAM) | torch={torch.__version__}")
    else:
        logger.warning("Running on CPU (CUDA unavailable).")

    # Save exact run configuration for reproducibility
    run_cfg_payload = {
        "args": vars(args),
        "synth_kwargs": DEFAULT_020A_SYNTH_KWARGS,
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "run_config.json").write_text(
        json.dumps(run_cfg_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    sw = SwanLabTracker(args, out_dir, run_cfg_payload, logger)

    final_weights_dir = out_dir / "final_weights"
    final_weights_dir.mkdir(parents=True, exist_ok=True)
    base_reparam_path = Path(args.base_reparam_ckpt) if args.base_reparam_ckpt else (final_weights_dir / "Base.pth")

    t_total = time.perf_counter()
    stage1_best: Optional[Path] = None
    sw_state = "success"
    sw_err: Optional[str] = None

    try:
        if args.stage in ("all", "base"):
            stage1_best = run_stage1_base(args, out_dir, device, logger, sw=sw)

        if args.stage in ("all", "reparam"):
            if stage1_best is None:
                cand_ema = out_dir / "stage1_base" / "weights" / "base_train_best_ema.pth"
                cand_raw = out_dir / "stage1_base" / "weights" / "base_train_best_raw.pth"
                stage1_best = cand_ema if cand_ema.exists() else cand_raw
            if not stage1_best.exists():
                raise FileNotFoundError(f"Missing Stage-1 checkpoint for reparam: {stage1_best}")
            run_reparam(stage1_best, base_reparam_path, device, logger)

        best_lora_path = out_dir / "stage2_lora" / "weights" / "LoRA_best.pth"
        best_clip_lora_path = out_dir / "stage2_lora" / "weights" / "LoRA_best_clip.pth"
        final_lora_path = out_dir / "stage2_lora" / "weights" / "LoRA_final.pth"

        if args.stage in ("all", "lora", "lora_eval"):
            if not base_reparam_path.exists():
                raise FileNotFoundError(f"Missing reparameterized Base.pth: {base_reparam_path}")
            best_lora_path, final_lora_path = run_stage2_lora(args, base_reparam_path, out_dir, device, logger, sw=sw)
            if best_lora_path.exists():
                shutil.copy2(best_lora_path, final_weights_dir / "LoRA_best.pth")
            if best_clip_lora_path.exists():
                shutil.copy2(best_clip_lora_path, final_weights_dir / "LoRA_best_clip.pth")
            if final_lora_path.exists():
                shutil.copy2(final_lora_path, final_weights_dir / "LoRA_final.pth")

        if args.stage in ("all", "eval", "lora_eval"):
            if not base_reparam_path.exists():
                raise FileNotFoundError(f"Missing Base.pth for evaluation: {base_reparam_path}")
            eval_loras = {"lora_best": best_lora_path, "lora_final": final_lora_path}
            if best_clip_lora_path.exists():
                eval_loras["lora_best_clip"] = best_clip_lora_path
            run_final_eval(
                args,
                base_reparam_path,
                eval_loras,
                out_dir,
                device,
                logger,
                sw=sw,
            )

        if args.cleanup_resume_on_finish:
            resume_dir = out_dir / "resume"
            if resume_dir.exists():
                shutil.rmtree(resume_dir, ignore_errors=True)
                logger.info(f"[Cleanup] Removed intermediate resume directory: {resume_dir}")
            # Also remove redundant multi-branch raw training ckpts once Base.pth is verified
            if args.stage == "all" and base_reparam_path.exists():
                s1_w = out_dir / "stage1_base" / "weights"
                if s1_w.exists():
                    for fn in ("base_train_best_raw.pth", "base_train_best_ema.pth", "base_train_final_ema.pth"):
                        p = s1_w / fn
                        if p.exists():
                            p.unlink()
                    logger.info(f"[Cleanup] Pruned redundant Stage-1 intermediate weights in {s1_w}")

        (out_dir / "DONE.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "stage": args.stage,
                    "elapsed_hours": round((time.perf_counter() - t_total) / 3600.0, 3),
                    "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info(f"ALL DONE in {(time.perf_counter() - t_total) / 3600.0:.2f} hours -> {out_dir}")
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
