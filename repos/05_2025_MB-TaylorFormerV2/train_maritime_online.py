#!/usr/bin/env python3
"""MB-TaylorFormerV2 (IEEE TPAMI 2025) MaritimeHazeV2 online-synthesis training script.

Does NOT modify any upstream MB-TaylorFormerV2 files (`basicsr/*`, `Dehazing/*`).

Implements faithful MB-TaylorFormerV2 supervised dehazing on MaritimeHazeV2 using the shared
`M6_maritime_wide_online` physics-grounded haze synthesizer:
  1. Direct Architecture Import: loads `MB_TaylorFormer` from
     `basicsr/models/archs/MB_TaylorFormerV2.py` (bypassing unused `basicsr.utils` `lmdb` import and
     stubbing unused top-level `thop` import if absent). Supports official `B` (2.63M, default) and `L`.
  2. Strict FP32 Execution (`allow_tf32=False`, no AMP): Taylor linear attention is sensitive to
     mantissa precision on high-resolution images (FP16 produces NaN and Ampere/Ada TF32 degrades
     PSNR by 4.9-11.4 dB; see `research/01_zeroshot_maritime_benchmark/README.md` §1.4).
  3. Official Loss & Optimization (`Dehazing/Options/MB-TaylorFormerV2-B.yml`):
     - `1.0 * L1Loss + 0.1 * FFTLoss` (`torch.fft.fft2` stacked `[real, imag]` unnormalized L1).
     - `AdamW(lr=3e-4, weight_decay=1e-4, betas=(0.9, 0.999))`, `clip_grad_norm=0.01`.
     - Official 2-cycle schedule (`40%` constant peak LR + `60%` cosine decay to `1e-6`, matching
       `periods=[200000, 300000] / 500000`), with optional linear warmup (`500` iters) & `EMA(0.999)`.
  4. Online Synthesis & Fork Safety:
     - `OnlineMaritimeHazePairDataset` (`M6_maritime_wide_online`, raw RGB `[0, 1]`, horizontal flip only).
     - OpenCV `fork()` deadlock guard (`cv2.setNumThreads(0)` + `cv2.ocl.setUseOpenCL(False)`).
  5. Evaluation & Checkpoints:
     - Strict FP32 full-image reflect pad (`pad_mult=8`) with feathered overlap tiling
       (`max_pixels_full=2_200_000, tile_size=1024, tile_overlap=64`, matching `zeroshot_eval/common.py`).
     - Saves official-compatible checkpoints (`{"params": state_dict}`) strictly loadable by
       `Dehazing/test.py` and `scripts/zeroshot_eval/infer_worker.py`.
     - Evaluates `best` and `final` on frozen `syn_val (584)`, `syn_test (583)`, `real_val (47)`,
       and `real_test (47)` with per-image CSVs, side-by-side PNGs, `pyiqa`, and `final_summary.json`.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime
import importlib.util
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _load_mb_taylorformer_cls():
    """Load `MB_TaylorFormer` directly without unused `lmdb`/`thop` import side-effects."""
    if "thop" not in sys.modules:
        try:
            import thop  # noqa: F401
        except ImportError:
            stub = types.ModuleType("thop")
            stub.profile = lambda *a, **k: (0, 0)  # type: ignore[attr-defined]
            stub.clever_format = lambda *a, **k: ("0", "0")  # type: ignore[attr-defined]
            sys.modules["thop"] = stub
    arch_p = THIS_DIR / "basicsr" / "models" / "archs" / "MB_TaylorFormerV2.py"
    spec = importlib.util.spec_from_file_location("mb_taylorformer_v2_direct", str(arch_p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate {arch_p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MB_TaylorFormer


MB_TaylorFormer = _load_mb_taylorformer_cls()
from swanlab_schema import (
    PRIMARY_ARM_PRIORITY,
    UNIFIED_LOG_FREQ,
    UNIFIED_VAL_FREQ,
    VIS_VAL_SYN,
    format_final_eval,
    format_train_log,
    format_val_log,
)
from maritime_synth import (
    DEFAULT_020A_PRIORS_JSON,
    DEFAULT_020A_SYNTH_KWARGS,
    get_synth_preset,
    resolve_real_data_root,
    OnlineMaritimeHazePairDataset,
    PairedMaritimeEvalDataset,
    UnpairedRealHazyDataset,
)

ARCH_PRESETS: Dict[str, Dict[str, object]] = {
    "B": {
        "model_name": 16,
        "inp_channels": 3,
        "out_channels": 3,
        "dim": [24, 48, 72, 96],
        "num_blocks": [2, 3, 3, 4],
        "num_refinement_blocks": 4,
        "heads": [1, 2, 4, 8],
        "ffn_expansion_factor": 2.66,
        "bias": False,
        "LayerNorm_type": "WithBias",
        "dual_pixel_task": False,
        "num_path": [2, 2, 2, 2],
        "qk_norm": 0.5,
        "offset_clamp": [-3, 3],
    },
    "L": {
        "model_name": 16,
        "inp_channels": 3,
        "out_channels": 3,
        "dim": [24, 48, 72, 96],
        "num_blocks": [4, 6, 6, 8],
        "num_refinement_blocks": 4,
        "heads": [1, 2, 4, 8],
        "ffn_expansion_factor": 2.66,
        "bias": False,
        "LayerNorm_type": "WithBias",
        "dual_pixel_task": False,
        "num_path": [2, 3, 3, 3],
        "qk_norm": 0.5,
        "offset_clamp": [-3, 3],
    },
}

_SSIM_WIN_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mbtaylorv2_mhv2")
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


def get_official_two_cycle_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    const_frac: float,
    base_lr: float,
    end_lr: float,
) -> float:
    """Official MB-TaylorFormerV2 2-cycle schedule: optional warmup -> flat peak LR (40%) -> cosine (60%)."""
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * float(step) / float(max(1, warmup_steps))
    const_end = int(round(total_steps * const_frac))
    if step <= const_end:
        return base_lr
    denom = max(1, total_steps - const_end)
    prog = min(max(float(step - const_end) / float(denom), 0.0), 1.0)
    return end_lr + 0.5 * (base_lr - end_lr) * (1.0 + math.cos(math.pi * prog))


def official_fft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exact `FFTLoss` from `basicsr/models/losses/losses.py` lines 52-56."""
    pf = torch.fft.fft2(pred.float(), dim=(-2, -1))
    pf = torch.stack([pf.real, pf.imag], dim=-1)
    tf = torch.fft.fft2(target.float(), dim=(-2, -1))
    tf = torch.stack([tf.real, tf.imag], dim=-1)
    return F.l1_loss(pf, tf)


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


@torch.no_grad()
def forward_padded_or_tiled(
    model: nn.Module,
    x: torch.Tensor,
    pad_mult: int = 8,
    max_pixels_full: int = 2_200_000,
    tile_size: int = 1024,
    tile_overlap: int = 64,
) -> torch.Tensor:
    """Strict FP32 inference matching `scripts/zeroshot_eval/common.py` for `05_2025_MB-TaylorFormerV2`."""
    b, _, h, w = x.shape
    if h * w <= max_pixels_full:
        ph = (pad_mult - h % pad_mult) % pad_mult
        pw = (pad_mult - w % pad_mult) % pad_mult
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        return model(xp)[:, :, :h, :w].float().clamp(0.0, 1.0)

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
            po = model(pp)[:, :, :ph_t, :pw_t].float()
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


def plot_curves(loss_csv: Path, val_csv: Path, out_png: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        if loss_csv.is_file():
            sx, lt, l1 = [], [], []
            with open(loss_csv, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    sx.append(int(float(r["step"])))
                    lt.append(float(r["loss"]))
                    l1.append(float(r["l1"]))
            if sx:
                axes[0].plot(sx, lt, label="L1 + 0.1*FFT")
                axes[0].plot(sx, l1, label="L1")
                axes[0].set_title("MB-TaylorFormerV2 Training Loss")
                axes[0].grid(True, alpha=0.3); axes[0].legend()
        if val_csv.is_file():
            vx, pr, pe = [], [], []
            with open(val_csv, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    vx.append(int(float(r["step"])))
                    pr.append(float(r["psnr_raw"]))
                    pe.append(float(r["psnr_ema"]))
            if vx:
                axes[1].plot(vx, pr, "o--", label="raw PSNR")
                axes[1].plot(vx, pe, "s-", label="EMA PSNR")
                axes[1].set_title("MB-TaylorFormerV2 val_fast200 PSNR (dB)")
                axes[1].grid(True, alpha=0.3); axes[1].legend()
        fig.tight_layout()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out_png), dpi=130)
        plt.close(fig)
    except Exception:
        pass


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
            logger.warning(f"[SwanLab] Missing ({e}); disabled.")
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
                logger.warning(f"[SwanLab] Online failed ({e}); offline fallback.")
                try:
                    self.run = swanlab.init(**_kw("offline", allow_resume=False))
                    mode_used = "offline"
                except Exception as e2:
                    logger.warning(f"[SwanLab] Offline failed ({e2}); disabled.")
                    self.enabled = False
                    return
            else:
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
    psnrs, ssims, rows = [], [], []
    for idx, (x, y, rels) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = forward_padded_or_tiled(model, x)
        pv, sv = calc_psnr_rgb(pred, y), calc_ssim_rgb(pred, y)
        psnrs.append(pv); ssims.append(sv)
        name = rels[0] if isinstance(rels, (list, tuple)) else str(rels)
        rows.append({"image": name, "psnr": round(pv, 4), "ssim": round(sv, 5)})
        if sample_dir is not None and idx < max_samples_save:
            save_strip([x, pred, y], sample_dir / f"{idx:02d}_{Path(name).stem}.png", max_width=1920)
    if per_image_csv is not None and rows:
        per_image_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(per_image_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image", "psnr", "ssim"])
            w.writeheader(); w.writerows(rows)
    return float(np.mean(psnrs)), float(np.mean(ssims))


@torch.no_grad()
def evaluate_real_hazy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    per_image_csv: Optional[Path] = None,
    sample_dir: Optional[Path] = None,
    max_samples_save: int = 8,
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
    for k in iqa:
        agg[k] = []
    rows = []
    for idx, (xn, xr, rels) in enumerate(loader):
        xn = xn.to(device, non_blocking=True)
        xr = xr.to(device, non_blocking=True)
        pred = forward_padded_or_tiled(model, xn)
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


def run_train(
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    sw: Optional[SwanLabTracker],
) -> Dict[str, Path]:
    tdir = out_dir / "train"
    vis_dir = tdir / "val_samples"
    fw = out_dir / "final_weights"
    rdir = out_dir / "resume"
    for d in (tdir, vis_dir, fw, rdir):
        d.mkdir(parents=True, exist_ok=True)

    best_p = fw / f"MBTaylorV2_{args.arch_size}_best.pth"
    final_p = fw / f"MBTaylorV2_{args.arch_size}_final.pth"
    loss_csv, val_csv = tdir / "loss.csv", tdir / "val.csv"
    res_p = rdir / "train_resume_latest.pth"

    dr = Path(args.data_root)
    train_ds = OnlineMaritimeHazePairDataset(
        dataroot_gt=str(dr / "synthetic" / "train" / "gt"),
        dataroot_depth=str(dr / "synthetic" / "train" / "depth"),
        meta_info_file=str(dr / "synthetic" / "meta_info_train.txt"),
        priors_json=args.priors_json,
        synth_method=args.synth_method,
        synth_kwargs=dict(args.synth_kwargs),
        resize_short_side_range=(args.resize_short_min, args.resize_short_max),
        max_synth_long_side=1600,
        crop_size=args.crop_size,
        use_hflip=True,
        use_rot=False,
        input_norm="none",
        enlarge_ratio=10,
    )

    # Online synthesis sanity check
    sanity_json = tdir / "synth_sanity.json"
    if not sanity_json.is_file():
        s_dir = tdir / "synth_sanity"
        s_dir.mkdir(parents=True, exist_ok=True)
        dl1s, saved = [], []
        stride = max(1, len(train_ds.items) // 8)
        for i in range(min(8, len(train_ds.items))):
            lq, gt = train_ds[(i * stride) % len(train_ds.items)]
            d = float((lq - gt).abs().mean().item())
            dl1s.append(d)
            op = s_dir / f"pair_{i:02d}_dl1_{d:.3f}.png"
            save_strip([lq, gt], op, max_width=1280)
            saved.append(op)
        a, _ = train_ds[0]
        b, _ = train_ds[0]
        rep = float((a - b).abs().mean().item())
        info = {"synth_method": train_ds.synth_method, "num_unique": len(train_ds.items),
                "crop_size": args.crop_size, "mean_dl1": round(float(np.mean(dl1s)), 5), "repeat_diff": round(rep, 5)}
        sanity_json.write_text(json.dumps(info, indent=2), encoding="utf-8")
        logger.info(f"[SynthSanity] {info}")

    train_dl = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
        worker_init_fn=make_worker_init_fn(args.seed + 505),
    )

    vm = dr / "synthetic" / args.val_meta
    val_ds = PairedMaritimeEvalDataset(
        dataroot_lq=str(dr / "synthetic" / "val" / args.lq_subdir),
        dataroot_gt=str(dr / "synthetic" / "val" / "gt"),
        meta_info_file=str(vm) if vm.exists() else None,
        input_norm="none",
        max_samples=args.val_max_samples,
    )
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))

    arch_kw = dict(ARCH_PRESETS[args.arch_size])
    model = MB_TaylorFormer(**arch_kw).to(device).train()
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad = False
    n_p = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    start_step, best_psnr, best_ssim, best_src = 0, -1.0, -1.0, "raw"
    if args.resume != "none" and res_p.is_file():
        ck = torch.load(res_p, map_location=device)
        model.load_state_dict(ck["model"], strict=False)
        ema_model.load_state_dict(ck["ema"], strict=False)
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_psnr = float(ck.get("best_psnr", -1.0))
        best_ssim = float(ck.get("best_ssim", -1.0))
        best_src = str(ck.get("best_src", "raw"))
        logger.info(f"[Train] Resumed @ {start_step}/{args.total_iters} (best={best_psnr:.4f} [{best_src}])")
        trim_csv_after_step(loss_csv, "step", start_step, logger)
        trim_csv_after_step(val_csv, "step", start_step, logger)

    logger.info(
        f"[Train] MB-TaylorFormerV2-{args.arch_size} params={n_p:,} ({n_p/1e6:.2f}M) | STRICT FP32 (tf32=False) | "
        f"iters={args.total_iters}, bs={args.batch_size}x{args.grad_accum}, crop={args.crop_size}, "
        f"lr={args.lr}->{args.end_lr} (const_frac={args.const_frac}, warmup={args.warmup_iters}, clip={args.grad_clip})"
    )

    l_fields = ["step", "loss", "l1", "fft", "lr", "sec_per_iter", "data_sec", "vram_gb"]
    v_fields = ["step", "psnr_raw", "ssim_raw", "psnr_ema", "ssim_ema", "best_psnr", "best_ssim", "best_src"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    it = iter(train_dl)
    t_win = time.perf_counter()
    st = sl = sf = ds_sum = 0.0
    cnt = bad = 0

    for step in range(start_step + 1, args.total_iters + 1):
        model.train()
        lr = get_official_two_cycle_lr(step, args.total_iters, args.warmup_iters, args.const_frac, args.lr, args.end_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        at_s = al_s = af_s = 0.0
        ok = True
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
            pred = model(x)
            l_l1 = F.l1_loss(pred, y)
            l_fft = official_fft_loss(pred, y)
            loss = (l_l1 + args.fft_weight * l_fft) / float(args.grad_accum)
            if not torch.isfinite(loss):
                ok = False
                break
            loss.backward()
            at_s += float(loss.item())
            al_s += float(l_l1.item()) / args.grad_accum
            af_s += float(l_fft.item()) / args.grad_accum

        if not ok:
            bad += 1
            opt.zero_grad(set_to_none=True)
            logger.warning(f"[Train] step {step}: non-finite loss ({bad}/20)")
            if bad >= 20:
                raise RuntimeError("Aborted after 20 consecutive non-finite steps")
            continue
        if args.grad_clip > 0:
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            if not math.isfinite(gn):
                bad += 1
                opt.zero_grad(set_to_none=True)
                continue
        bad = 0
        opt.step()
        update_ema(ema_model, model, args.ema_decay)

        st += at_s; sl += al_s; sf += af_s; cnt += 1
        if step % args.log_freq == 0 or step == 1 or step == args.total_iters:
            s_it = (time.perf_counter() - t_win) / max(1, cnt)
            d_it = ds_sum / max(1, cnt)
            vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            eta_h = (args.total_iters - step) * s_it / 3600.0
            at, al, af = st / cnt, sl / cnt, sf / cnt
            logger.info(
                f"[Train] step {step:>6d}/{args.total_iters} | loss={at:.4f} (l1={al:.4f}, fft={af:.4f}) "
                f"| lr={lr:.2e} | s/it={s_it:.3f} (data={d_it:.3f}) | vram={vram:.2f}GB | eta={eta_h:.2f}h"
            )
            append_csv(loss_csv, {
                "step": step, "loss": round(at, 5), "l1": round(al, 5), "fft": round(af, 5),
                "lr": f"{lr:.6e}", "sec_per_iter": round(s_it, 4), "data_sec": round(d_it, 4), "vram_gb": round(vram, 2),
            }, l_fields)
            if sw is not None:
                sw.log(format_train_log(at, lr, loss_l1=al), step=step)
            t_win = time.perf_counter(); st = sl = sf = ds_sum = 0.0; cnt = 0

        if step % args.val_freq == 0 or step == args.total_iters:
            tv0 = time.perf_counter()
            sdir = vis_dir / f"step_{step:06d}"
            pe, se = evaluate_paired(ema_model, val_dl, device, sample_dir=sdir, max_samples_save=4)
            if args.val_ema_only:
                pr, sr = pe, se
                use_e = True
            else:
                pr, sr = evaluate_paired(model, val_dl, device)
                use_e = pe >= pr
            cp, cs, csrc = (pe, se, "ema") if use_e else (pr, sr, "raw")
            is_best = cp > best_psnr
            if is_best:
                best_psnr, best_ssim, best_src = cp, cs, csrc
                atomic_torch_save({"params": clean_state_dict((ema_model if use_e else model).state_dict()),
                                   "step": step, "psnr": best_psnr, "ssim": best_ssim, "src": best_src}, best_p)
            logger.info(
                f"[VAL] step {step:>6d} ({time.perf_counter()-tv0:.1f}s) | "
                f"raw={pr:.4f}/{sr:.4f} | ema={pe:.4f}/{se:.4f} | best={best_psnr:.4f} [{best_src}] "
                f"{'*BEST*' if is_best else ''}"
            )
            append_csv(val_csv, {
                "step": step, "psnr_raw": round(pr, 4), "ssim_raw": round(sr, 5),
                "psnr_ema": round(pe, 4), "ssim_ema": round(se, 5),
                "best_psnr": round(best_psnr, 4), "best_ssim": round(best_ssim, 5), "best_src": best_src,
            }, v_fields)
            cp_png = tdir / "curves.png"
            plot_curves(loss_csv, val_csv, cp_png)
            if sw is not None:
                sw.log(format_val_log(cp, cs, best_psnr, best_ssim), step=step)
                sw.log_images(VIS_VAL_SYN, sorted(sdir.glob("*.png")), step=step, max_items=4)
            t_win = time.perf_counter()

        if step % args.save_freq == 0 or step == args.total_iters:
            atomic_torch_save({
                "step": step, "model": clean_state_dict(model.state_dict()),
                "ema": clean_state_dict(ema_model.state_dict()), "opt": opt.state_dict(),
                "best_psnr": best_psnr, "best_ssim": best_ssim, "best_src": best_src,
            }, res_p)

    atomic_torch_save({"params": clean_state_dict(ema_model.state_dict()), "step": args.total_iters}, final_p)
    if not best_p.is_file():
        shutil.copy2(final_p, best_p)
    logger.info(f"[Train] Done! best={best_psnr:.4f} dB -> {best_p}")
    return {"best": best_p, "final": final_p}


def run_final_eval(
    args: argparse.Namespace,
    arms: Dict[str, Path],
    out_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    eval_step: int,
    sw: Optional[SwanLabTracker],
) -> Dict[str, object]:
    eval_dir = out_dir / "final_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    dr = Path(args.data_root)
    arch_kw = dict(ARCH_PRESETS[args.arch_size])
    summary: Dict[str, object] = {
        "model": f"05_2025_MB-TaylorFormerV2-{args.arch_size}",
        "dataset": "MaritimeHazeV2",
        "synth_method": args.synth_method,
        "precision": "strict_fp32",
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "arms": {},
    }

    for aname, ckpt_p in arms.items():
        if not ckpt_p.is_file():
            continue
        logger.info(f"[Eval] Evaluating arm: {aname} ({ckpt_p.name})")
        m = MB_TaylorFormer(**arch_kw).to(device).eval()
        ck = torch.load(ckpt_p, map_location="cpu")
        sd = ck["params"] if isinstance(ck, dict) and "params" in ck else ck
        m.load_state_dict(clean_state_dict(sd), strict=False)
        ares: Dict[str, object] = {}
        for sname, mfile, sub in [("syn_val", "meta_info_val.txt", "val"), ("syn_test", "meta_info_test.txt", "test")]:
            mp = dr / "synthetic" / mfile
            ds = PairedMaritimeEvalDataset(
                dataroot_lq=str(dr / "synthetic" / sub / args.lq_subdir),
                dataroot_gt=str(dr / "synthetic" / sub / "gt"),
                meta_info_file=str(mp) if mp.exists() else None,
                input_norm="none", max_samples=args.eval_max_samples,
            )
            dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))
            pv, sv = evaluate_paired(
                m, dl, device, per_image_csv=eval_dir / f"{aname}_{sname}.csv",
                sample_dir=eval_dir / "samples" / f"{aname}_{sname}", max_samples_save=8,
            )
            ares[sname] = {"n": len(ds), "psnr": round(pv, 4), "ssim": round(sv, 5)}
            logger.info(f"  {aname} | {sname} (n={len(ds)}): PSNR={pv:.4f} dB, SSIM={sv:.5f}")
        for rsub in ("val", "test"):
            rdir = Path(args.real_data_root) / rsub
            if not rdir.is_dir():
                continue
            ds_r = UnpairedRealHazyDataset(root=str(rdir), crop_size=None, train=False, input_norm="none")
            if args.eval_max_samples is not None and args.eval_max_samples > 0:
                ds_r.paths = ds_r.paths[: args.eval_max_samples]
            dl_r = DataLoader(ds_r, batch_size=1, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=(device.type == "cuda"))
            rs = evaluate_real_hazy(
                m, dl_r, device, per_image_csv=eval_dir / f"{aname}_real_{rsub}.csv",
                sample_dir=eval_dir / "samples" / f"{aname}_real_{rsub}",
                max_samples_save=8, use_pyiqa=args.eval_pyiqa,
            )
            rs["n"] = len(ds_r)
            ares[f"real_{rsub}"] = rs
            logger.info(f"  {aname} | real_{rsub} (n={len(ds_r)}): {rs}")
        summary["arms"][aname] = ares  # type: ignore[index]
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sp = eval_dir / "final_summary.json"
    sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"[Eval] Summary written -> {sp}")
    if sw is not None:
        chosen_arm, flat = format_final_eval(
            summary, preferred_arms=PRIMARY_ARM_PRIORITY["05_2025_MB-TaylorFormerV2"]
        )
        if flat:
            sw.log(flat, step=eval_step)
            logger.info(f"[SwanLab] Logged {len(flat)} final/* metrics for primary arm '{chosen_arm}'.")
    return summary


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="MB-TaylorFormerV2 (TPAMI 2025) MaritimeHazeV2 online trainer")
    ap.add_argument("--stage", choices=["all", "train", "eval"], default="all")
    ap.add_argument("--arch_size", choices=["B", "L"], default="B")
    ap.add_argument("--data_root", type=str, default=str(REPO_ROOT / "datasets" / "MaritimeHazeV2"))
    ap.add_argument("--protocol", choices=["m61", "m6"], default="m61")
    ap.add_argument("--real_data_root", type=str, default="")
    ap.add_argument("--priors_json", type=str, default="")
    ap.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "outputs" / "05_2025_MB_TaylorFormerV2_B_MHv2_M6online"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=6)
    ap.add_argument("--resume", choices=["auto", "none"], default="auto")
    ap.add_argument("--cleanup_resume_on_finish", action="store_true", default=False)

    ap.add_argument("--total_iters", type=int, default=100000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--crop_size", type=int, default=256)
    ap.add_argument("--resize_short_min", type=int, default=288)
    ap.add_argument("--resize_short_max", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--end_lr", type=float, default=1e-6)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--const_frac", type=float, default=0.4)
    ap.add_argument("--warmup_iters", type=int, default=500)
    ap.add_argument("--fft_weight", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=0.01)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--log_freq", type=int, default=UNIFIED_LOG_FREQ)
    ap.add_argument("--val_freq", type=int, default=UNIFIED_VAL_FREQ)
    ap.add_argument("--save_freq", type=int, default=5000)
    ap.add_argument("--val_meta", type=str, default="meta_info_val_fast200.txt")
    ap.add_argument("--val_max_samples", type=int, default=None)
    ap.add_argument("--val_ema_only", action="store_true", default=False,
                    help="Skip raw-model periodic val (eval EMA only to cut strict-FP32 val time in half)")
    ap.add_argument("--eval_max_samples", type=int, default=None)
    ap.add_argument("--eval_pyiqa", action="store_true", default=True)
    ap.add_argument("--no_eval_pyiqa", action="store_false", dest="eval_pyiqa")

    ap.add_argument("--swanlab", action="store_true", default=False)
    ap.add_argument("--swanlab_project", type=str, default="dehaze")
    ap.add_argument("--swanlab_name", type=str, default="")
    ap.add_argument("--swanlab_mode", choices=["online", "offline", "local", "disabled"], default="online")
    ap.add_argument("--swanlab_workspace", type=str, default="")
    ap.add_argument("--swanlab_tags", type=str, default="DehazeBench,MB-TaylorFormerV2,MaritimeHazeV2,M6online")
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
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "final_weights").mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir / "train.log")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info: Dict[str, object] = {"type": device.type}
    if device.type == "cuda":
        # CRITICAL: Strict FP32 for Taylor linear attention precision!
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        gname = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        gpu_info.update({"name": gname, "compute_cap": f"{cap[0]}.{cap[1]}", "vram_gb": round(vram, 2), "torch": torch.__version__})
        logger.info(f"Device: {gname} (sm_{cap[0]}{cap[1]}, {vram:.1f} GB VRAM, strict_fp32) | torch={torch.__version__}")

    cfg = {
        "model": f"05_2025_MB-TaylorFormerV2-{args.arch_size}",
        "git_sha": get_git_sha(REPO_ROOT),
        "device": gpu_info,
        "arch": ARCH_PRESETS[args.arch_size],
        "synth_kwargs": args.synth_kwargs,
        "args": vars(args),
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    sw = SwanLabTracker(args, out_dir, cfg, logger)

    t0 = time.perf_counter()
    sw_state, sw_err = "success", None
    fw = out_dir / "final_weights"
    arms = {
        "best": fw / f"MBTaylorV2_{args.arch_size}_best.pth",
        "final": fw / f"MBTaylorV2_{args.arch_size}_final.pth",
    }
    try:
        if args.stage in ("all", "train"):
            arms = run_train(args, out_dir, device, logger, sw)
        if args.stage in ("all", "eval"):
            run_final_eval(args, arms, out_dir, device, logger, args.total_iters + 1, sw)
        if args.cleanup_resume_on_finish:
            rd = out_dir / "resume"
            if rd.exists():
                shutil.rmtree(rd, ignore_errors=True)
                logger.info(f"[Cleanup] Removed {rd}")
        (out_dir / "DONE.json").write_text(json.dumps({
            "status": "completed",
            "model": f"05_2025_MB-TaylorFormerV2-{args.arch_size}",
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
