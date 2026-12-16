#!/usr/bin/env python3
"""Compute traditional NR-IQA reference anchors (Real_Hazy_Input & Real_Clear_GT_MHv2)
using the exact same pyiqa 0.1.16 + pyfade evaluator protocol as eval_unified_png.py.
"""
from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pyiqa
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))
from splits import load_split

MAX_EVAL_PX = 3_000_000
CAP_EVAL_PX = 2_500_000
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _cap_rgb(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h * w > MAX_EVAL_PX:
        sc = math.sqrt(CAP_EVAL_PX / float(h * w))
        rgb = cv2.resize(rgb, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    return rgb


def _cpu_one(path: str) -> Dict[str, float]:
    from pyfade import fade_array
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    rgb = _cap_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    fade_v = float(fade_array(rgb))
    f = rgb.astype(np.float32) / 255.0
    y = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
    h_top = max(1, int(f.shape[0] * 0.30))
    sky_br = float(np.mean(f[:h_top, :, 2] - f[:h_top, :, 0]))
    dc = float(np.mean(np.min(f, axis=2)))
    return {
        "fade": fade_v,
        "y_mean": float(np.mean(y)),
        "y_std": float(np.std(y)),
        "dcp_mean": dc,
        "sky_b_minus_r": sky_br,
    }


def eval_files(name: str, split: str, files: List[str], device: torch.device, m_niqe, m_brisque, m_musiq, m_maniqa, m_clipiqa) -> dict:
    t0 = time.time()
    out_p = REPO_ROOT / "benchmark_results" / "reference" / f"{name}__{split}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.is_file():
        print(f"[SKIP] {out_p} exists.", flush=True)
        return json.loads(out_p.read_text(encoding="utf-8"))

    with ProcessPoolExecutor(max_workers=4) as ex:
        cpu_recs = list(ex.map(_cpu_one, files))

    gpu_keys = ["niqe", "brisque", "niqe_640w", "brisque_640w", "musiq", "maniqa", "clipiqa"]
    gpu_vals: Dict[str, List[float]] = {k: [] for k in gpu_keys}
    with torch.inference_mode():
        for i, fp in enumerate(files):
            bgr = cv2.imread(fp, cv2.IMREAD_COLOR)
            rgb = _cap_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            h, w = rgb.shape[:2]
            if w != 640:
                nh = max(32, int(round(h * 640.0 / w)))
                rgb640 = cv2.resize(rgb, (640, nh), interpolation=cv2.INTER_AREA)
            else:
                rgb640 = rgb
            t640 = torch.from_numpy(np.ascontiguousarray(rgb640)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            for k, fn, inp in [
                ("niqe", m_niqe, t),
                ("brisque", m_brisque, t),
                ("niqe_640w", m_niqe, t640),
                ("brisque_640w", m_brisque, t640),
                ("musiq", m_musiq, t),
                ("maniqa", m_maniqa, t),
                ("clipiqa", m_clipiqa, t),
            ]:
                try:
                    v = float(fn(inp).item())
                    if math.isfinite(v):
                        gpu_vals[k].append(v)
                except Exception:
                    pass
            if (i + 1) % 200 == 0 or (i + 1) == len(files):
                print(f"  [REF {name}/{split}] {i+1}/{len(files)} ({time.time()-t0:.1f}s)", flush=True)

    means = {}
    for k in cpu_recs[0].keys():
        vs = [r[k] for r in cpu_recs if math.isfinite(r[k])]
        means[k] = round(float(np.mean(vs)), 4)
    for k in gpu_keys:
        means[k] = round(float(np.mean(gpu_vals[k])), 4) if gpu_vals[k] else float("nan")
    rec = {"track": "reference", "arm": name, "split": split, "n": len(files), "means": means}
    out_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_p} -> {means}", flush=True)
    return rec


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_niqe = pyiqa.create_metric("niqe", device=device)
    m_brisque = pyiqa.create_metric("brisque", device=device)
    m_musiq = pyiqa.create_metric("musiq", device=device)
    m_maniqa = pyiqa.create_metric("maniqa", device=device)
    m_clipiqa = pyiqa.create_metric("clipiqa", device=device)

    _, real_items = load_split("real_test")
    _, owh_items = load_split("owh_real_test")
    clear_dir = REPO_ROOT / "datasets" / "MaritimeHazeV2" / "synthetic" / "test" / "gt"
    clear_files = sorted(str(p) for p in clear_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)

    eval_files("Real_Hazy_Input", "real_test", [it["lq"] for it in real_items], device, m_niqe, m_brisque, m_musiq, m_maniqa, m_clipiqa)
    eval_files("Real_Hazy_Input", "owh_real_test", [it["lq"] for it in owh_items], device, m_niqe, m_brisque, m_musiq, m_maniqa, m_clipiqa)
    eval_files("Real_Clear_GT_MHv2", "clear_gt_mhv2", clear_files, device, m_niqe, m_brisque, m_musiq, m_maniqa, m_clipiqa)


if __name__ == "__main__":
    main()
