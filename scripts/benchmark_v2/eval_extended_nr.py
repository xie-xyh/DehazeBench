#!/usr/bin/env python3
"""Unified extended modern NR-IQA + Distribution Realism (FID / KID / FID-DINOv2 / KID-DINOv2) evaluator.

Evaluates 100% third-party, training-free modern quality and realism metrics across all Track A (zeroshot),
Track B (retrained), Ours, and Reference Anchor (Real Hazy Input / Real Clear Maritime GT) folders with
exact cross-server preprocessing parity (pyiqa 0.1.16, >3MP -> 2.5MP cap, clean-FID resize).

Metric-outer, arm-inner execution loads each metric ONCE into GPU memory (<2.5 GB VRAM) and saves
incremental atomic JSONs under `benchmark_results/extended_nr/<track>__<arm>__<split>.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# Stub unused facexlib import in pyiqa/archs/topiq_arch.py (only needed for topiq_nr-face)
for _mod in ("facexlib", "facexlib.utils", "facexlib.utils.face_restoration_helper"):
    sys.modules.setdefault(_mod, types.ModuleType(_mod))
sys.modules["facexlib.utils.face_restoration_helper"].FaceRestoreHelper = None

import cv2
import numpy as np
import timm
import torch
import torch.hub as thub

# Rewrite huggingface.co -> hf-mirror.com inside torch.hub, pyiqa.utils, arch_util, and inception
_orig_thub_dl = thub.download_url_to_file
def _mirror_thub_dl(url, *args, **kwargs):
    if isinstance(url, str) and "huggingface.co" in url:
        url = url.replace("https://huggingface.co/", "https://hf-mirror.com/")
    return _orig_thub_dl(url, *args, **kwargs)
thub.download_url_to_file = _mirror_thub_dl

import pyiqa
from pyiqa.utils import download_util as _du
_du.download_url_to_file = _mirror_thub_dl
_orig_load_url = _du.load_file_from_url
def _mirror_load_url(url, *args, **kwargs):
    if isinstance(url, str) and "huggingface.co" in url:
        url = url.replace("https://huggingface.co/", "https://hf-mirror.com/")
    return _orig_load_url(url, *args, **kwargs)
_du.load_file_from_url = _mirror_load_url

from pyiqa.archs import arch_util as _au, inception as _inc, fid_arch
if hasattr(_au, "load_file_from_url"):
    _au.load_file_from_url = _mirror_load_url
if hasattr(_inc, "load_file_from_url"):
    _inc.load_file_from_url = _mirror_load_url
if hasattr(_inc, "FID_WEIGHTS_URL") and "huggingface.co" in _inc.FID_WEIGHTS_URL:
    _inc.FID_WEIGHTS_URL = _inc.FID_WEIGHTS_URL.replace("https://huggingface.co/", "https://hf-mirror.com/")

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
OUT_ROOT = REPO_ROOT / "benchmark_results" / "extended_nr"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MAX_EVAL_PX = 3_000_000
CAP_EVAL_PX = 2_500_000

sys.path.insert(0, str(THIS_DIR))
from splits import load_split

DEFAULT_NR_METRICS = [
    "liqe",       # CVPR 2023: CLIP multi-task scene + distortion + quality [1, 5] ↑
    "topiq_nr",   # TIP 2024: Top-down semantic-to-distortion NR-IQA [0, 1] ↑
    "clipiqa+",   # AAAI 2023: Calibrated prompt-tuned CLIP-IQA [0, 1] ↑
    "qualiclip+", # 2024: Quality-aware CLIP ranking [0, 1] ↑
    "arniqa",     # WACV 2024: Self-supervised distortion-manifold NR-IQA [0, 1] ↑
    "hyperiqa",   # CVPR 2020: Content-adaptive hypernetwork NR-IQA [0, 1] ↑
    "tres",       # WACV 2022: Transformer relative ranking NR-IQA [0, 100] ↑
]


class _TimmDINOv2Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = timm.create_model(
            "vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224
        ).eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.test_img_size = (224, 224)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float32) / 255.0
        x = (x - self.mean) / self.std
        return self.net(x)


def _build_fid_extractor(backbone: str, device: torch.device):
    if backbone == "inceptionv3":
        m = fid_arch.FID(dims=2048, backbone="inceptionv3").to(device).eval()
        return m, m.test_img_size
    elif backbone == "dinov2":
        m = _TimmDINOv2Wrapper().to(device).eval()
        return m, m.test_img_size
    raise ValueError(backbone)


def _cap_rgb_u8(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h * w > MAX_EVAL_PX:
        scale = math.sqrt(CAP_EVAL_PX / float(h * w))
        rgb = cv2.resize(
            rgb,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def _read_tensor(path: str, device: torch.device) -> torch.Tensor:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read {path}")
    rgb = _cap_rgb_u8(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    return t.to(device, non_blocking=True)


def _find_pred_files(pred_dir: Path, split_id: str) -> List[str]:
    if split_id == "clear_gt_mhv2":
        d = REPO_ROOT / "datasets" / "MaritimeHazeV2" / "synthetic" / "test" / "gt"
        return sorted(str(p) for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if split_id == "clear_gt_owh":
        d = REPO_ROOT / "datasets" / "OWH" / "Mixed" / "test" / "clear"
        return sorted(str(p) for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)

    _, items = load_split(split_id)
    if str(pred_dir) == "__LQ_INPUT__":
        return [it["lq"] for it in items]

    by_stem: Dict[str, str] = {}
    for p in pred_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            by_stem[p.stem] = str(p)
    out = []
    for it in items:
        st = it["name"]
        if st not in by_stem:
            st_base = Path(it["rel"]).stem
            if st_base in by_stem:
                out.append(by_stem[st_base])
                continue
            raise FileNotFoundError(f"Missing {st} in {pred_dir}")
        out.append(by_stem[st])
    return out


def _extract_fid_features(
    files: List[str],
    backbone: str,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
    extractor=None,
) -> np.ndarray:
    own = extractor is None
    if own:
        m, img_sz = _build_fid_extractor(backbone, device)
    else:
        m, img_sz = extractor
    ds = fid_arch.ResizeDataset(files, mode="clean", size=img_sz)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers
    )
    feats = []
    with torch.inference_mode():
        for batch in dl:
            if backbone == "inceptionv3":
                batch = (batch - 128.0) / 128.0
                f = m.model(batch.to(device), False, False)[0]
                f = f.reshape(f.shape[0], f.shape[1])
            else:
                f = m(batch.to(device))
            feats.append(f.detach().cpu().numpy())
    if own:
        del m
        gc.collect()
        torch.cuda.empty_cache()
    return np.concatenate(feats, axis=0)


def _compute_fid_kid(f1: np.ndarray, f2: np.ndarray) -> Tuple[float, float]:
    mu1, sig1 = np.mean(f1, axis=0), np.cov(f1, rowvar=False)
    mu2, sig2 = np.mean(f2, axis=0), np.cov(f2, rowvar=False)
    fid_val = float(fid_arch.frechet_distance(mu1, sig1, mu2, sig2))
    kid_val = float(fid_arch.maximum_mean_discrepancy(f1, f2, kernel_type="polynomial")) * 1000.0
    return round(fid_val, 4), round(kid_val, 4)


def _load_json(p: Path, track: str, arm: str, split: str, n: int) -> dict:
    if p.is_file():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, dict) and "means" in d:
                return d
        except Exception:
            pass
    return {"track": track, "arm": arm, "split": split, "n": n, "means": {}}


def _save_json(p: Path, data: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def discover_jobs(host: str) -> List[Tuple[str, str, str, str]]:
    jobs: List[Tuple[str, str, str, str]] = []
    png_root = REPO_ROOT / "outputs" / "benchmark_v2" / "png"

    if host == "d533":
        jobs.append(("reference", "Real_Hazy_Input", "real_test", "__LQ_INPUT__"))
        jobs.append(("reference", "Real_Hazy_Input", "owh_real_test", "__LQ_INPUT__"))
        jobs.append(("reference", "Real_Clear_GT_MHv2", "clear_gt_mhv2", "__CLEAR_GT__"))

        dehazing_res = Path("/home/xieyuhang/Learn/dehazing/results")
        jobs.append(("ours", "Ours_Base", "real_test", str(dehazing_res / "base_result")))
        jobs.append(("ours", "Ours_Base", "owh_real_test", str(png_root / "ours" / "Ours_Base" / "owh_real_test")))
        jobs.append(("ours", "Ours_LoRA", "real_test", str(dehazing_res / "lora_result")))
        jobs.append(("ours", "Ours_LoRA", "owh_real_test", str(dehazing_res / "owh_real_result")))

        zs_dir = png_root / "zeroshot"
        if zs_dir.is_dir():
            for ad in sorted(zs_dir.iterdir()):
                if not ad.is_dir():
                    continue
                for sp in ("real_test", "owh_real_test"):
                    if (ad / sp).is_dir():
                        jobs.append(("zeroshot", ad.name, sp, str(ad / sp)))

        rt_dir = png_root / "retrained"
        if rt_dir.is_dir():
            for ad in sorted(rt_dir.iterdir()):
                if not ad.is_dir():
                    continue
                for sp in ("real_test", "owh_real_test"):
                    if (ad / sp).is_dir():
                        jobs.append(("retrained", ad.name, sp, str(ad / sp)))

    elif host == "hust":
        rt_dir = png_root / "retrained"
        if rt_dir.is_dir():
            for ad in sorted(rt_dir.iterdir()):
                if not ad.is_dir():
                    continue
                for sp in ("real_test", "owh_real_test"):
                    if (ad / sp).is_dir():
                        jobs.append(("retrained", ad.name, sp, str(ad / sp)))
    else:
        raise ValueError(f"Unknown host={host!r}")

    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", choices=["d533", "hust"], required=True)
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_NR_METRICS)
    ap.add_argument("--skip_fid", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    skip_existing = not args.overwrite
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = discover_jobs(args.host)
    print(f"[EXTENDED_NR host={args.host}] Discovered {len(jobs)} jobs on {torch.cuda.get_device_name(device)}", flush=True)

    resolved = []
    for track, arm, split, pdir in jobs:
        files = _find_pred_files(Path(pdir), split)
        jp = OUT_ROOT / f"{track}__{arm}__{split}.json"
        rec = _load_json(jp, track, arm, split, len(files))
        n_ex = len(rec["means"])
        resolved.append((track, arm, split, files, jp, rec))
        print(f"  - {track}/{arm}/{split}: N={len(files)} (existing keys={n_ex})", flush=True)

    # 1. Distribution-level metrics: FID & KID (Inception-v3 + DINOv2)
    if not args.skip_fid:
        fid_jobs = [r for r in resolved if r[2] in ("real_test", "owh_real_test")]
        for backbone, tag in [("inceptionv3", "fid"), ("dinov2", "fid_dinov2")]:
            kid_tag = "kid" if backbone == "inceptionv3" else "kid_dinov2"
            need_any = any(
                (not skip_existing)
                or (f"{tag}_mhv2" not in r[5]["means"])
                or (r[2] == "owh_real_test" and f"{tag}_owh" not in r[5]["means"])
                for r in fid_jobs
            )
            if not need_any:
                print(f"[SKIP] {tag} already cached for all jobs.", flush=True)
                continue

            t0 = time.time()
            print(f"\n=== Extracting {backbone} reference features ===", flush=True)
            ext = _build_fid_extractor(backbone, device)
            mhv2_ref_files = _find_pred_files(Path("__CLEAR_GT__"), "clear_gt_mhv2")
            ref_mhv2 = _extract_fid_features(
                mhv2_ref_files, backbone, device, batch_size=32, num_workers=args.num_workers, extractor=ext
            )
            print(f"  MHv2 Clear GT ({len(mhv2_ref_files)}): shape={ref_mhv2.shape} ({time.time()-t0:.1f}s)", flush=True)

            need_owh_ref = any(
                r[2] == "owh_real_test" and ((not skip_existing) or (f"{tag}_owh" not in r[5]["means"]))
                for r in fid_jobs
            )
            ref_owh = None
            if need_owh_ref:
                t1 = time.time()
                owh_ref_files = _find_pred_files(Path("__CLEAR_GT__"), "clear_gt_owh")
                ref_owh = _extract_fid_features(
                    owh_ref_files, backbone, device, batch_size=32, num_workers=args.num_workers, extractor=ext
                )
                print(f"  OWH Clear GT ({len(owh_ref_files)}): shape={ref_owh.shape} ({time.time()-t1:.1f}s)", flush=True)

            for track, arm, split, files, jp, rec in fid_jobs:
                need_m = (not skip_existing) or (f"{tag}_mhv2" not in rec["means"])
                need_o = (split == "owh_real_test") and ((not skip_existing) or (f"{tag}_owh" not in rec["means"]))
                if not (need_m or need_o):
                    continue
                tj = time.time()
                feats = _extract_fid_features(
                    files, backbone, device, batch_size=32, num_workers=args.num_workers, extractor=ext
                )
                fm, km = _compute_fid_kid(feats, ref_mhv2)
                rec["means"][f"{tag}_mhv2"] = fm
                rec["means"][f"{kid_tag}_mhv2"] = km
                msg = f"{tag}_mhv2={fm:.2f} {kid_tag}_mhv2={km:.2f}"
                if split == "owh_real_test" and ref_owh is not None:
                    fo, ko = _compute_fid_kid(feats, ref_owh)
                    rec["means"][f"{tag}_owh"] = fo
                    rec["means"][f"{kid_tag}_owh"] = ko
                    msg += f" | {tag}_owh={fo:.2f} {kid_tag}_owh={ko:.2f}"
                _save_json(jp, rec)
                print(f"  [{track}/{arm}/{split}] {msg} ({time.time()-tj:.1f}s)", flush=True)
            del ext, ref_mhv2, ref_owh
            gc.collect()
            torch.cuda.empty_cache()

    # 2. Per-image modern NR-IQA metrics (metric-outer, arm-inner)
    for mname in args.metrics:
        need_jobs = [r for r in resolved if (not skip_existing) or (mname not in r[5]["means"])]
        if not need_jobs:
            print(f"[SKIP] {mname} already cached for all jobs.", flush=True)
            continue

        print(f"\n=== Running NR-IQA metric: {mname} ({len(need_jobs)} jobs) ===", flush=True)
        t_load = time.time()
        metric = pyiqa.create_metric(mname, device=device)
        print(f"  Loaded {mname} in {time.time()-t_load:.1f}s (lower_better={metric.lower_better})", flush=True)

        for track, arm, split, files, jp, rec in need_jobs:
            tj = time.time()
            vals = []
            with torch.inference_mode():
                for fp in files:
                    t = _read_tensor(fp, device)
                    try:
                        v = float(metric(t).item())
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        _, _, hh, ww = t.shape
                        sc = 1024.0 / max(hh, ww)
                        t2 = torch.nn.functional.interpolate(
                            t, size=(max(64, int(hh * sc)), max(64, int(ww * sc))), mode="area"
                        )
                        v = float(metric(t2).item())
                    if math.isfinite(v):
                        vals.append(v)
            mean_v = round(float(np.mean(vals)), 4) if vals else float("nan")
            rec["means"][mname] = mean_v
            _save_json(jp, rec)
            print(f"  [{track}/{arm}/{split}] {mname}={mean_v:.4f} (n={len(vals)}, {time.time()-tj:.1f}s)", flush=True)
            torch.cuda.empty_cache()

        del metric
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n=== ALL EXTENDED NR-IQA & FID JOBS COMPLETED ON {args.host} ===", flush=True)


if __name__ == "__main__":
    main()
