#!/usr/bin/env python3
"""Unified lossless PNG inference & strict-FP32 efficiency profiler for DehazeBench v2.

Supports:
  - Track A (`zeroshot`): All 10 official pretrained models in `DehazeBench/checkpoints/`.
  - Track B (`retrained`): Any M6.1 retrained checkpoint (`--ckpt`, optional `--ckpt2` for LoRA / Tde).
  - Strict FP32 inference (`torch.backends.cuda.matmul.allow_tf32 = False` for benchmarking),
    exact per-model preprocessing (CLIP norm / BGR / pad_mult), feathered tiling for >3.5MP or OOM,
    and optional automatic chaining into `eval_unified_png.py`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
REPOS_DIR = REPO_ROOT / "repos"
sys.path.insert(0, str(THIS_DIR))
from splits import load_split

MODEL_SPECS: Dict[str, dict] = {
    "01_2026_BiLaLoRA":        {"cwd": "01_2026_BiLaLoRA",        "pad_mult": 16, "bgr": False, "tile": 1024, "max_px": 3_500_000},
    "02_2026_StarIR":          {"cwd": "02_2026_StarIR",          "pad_mult": 32, "bgr": False, "tile": 1024, "max_px": 2_500_000},
    "03_2026_MDST-Dehaze":     {"cwd": "03_2026_MDST-Dehaze",     "pad_mult": 16, "bgr": False, "tile": 1024, "max_px": 3_500_000},
    "04_2025_CoA":             {"cwd": "04_2025_CoA",             "pad_mult": 16, "bgr": False, "tile": 1024, "max_px": 3_500_000},
    "05_2025_MB-TaylorFormerV2":{"cwd": "05_2025_MB-TaylorFormerV2","pad_mult": 8, "bgr": False, "tile": 768, "max_px": 1_200_000},
    "06_2025_WDMamba":         {"cwd": "06_2025_WDMamba",         "pad_mult": 8,  "bgr": False, "tile": 1024, "max_px": 2_500_000},
    "07_2025_ASTv2":           {"cwd": "07_2025_ASTv2",           "pad_mult": 16, "bgr": False, "tile": 512,  "max_px": 1_200_000},
    "08_2024_DEA-Net":         {"cwd": "08_2024_DEA-Net/code",    "pad_mult": 4,  "bgr": False, "tile": 1024, "max_px": 3_500_000},
    "09_2024_ConvIR":          {"cwd": "09_2024_ConvIR/Dehazing/OTS", "pad_mult": 32, "bgr": False, "tile": 1024, "max_px": 3_000_000},
    "10_2024_CORUN-Colabator": {"cwd": "10_2024_CORUN-Colabator", "pad_mult": 16, "bgr": True,  "tile": 1024, "max_px": 2_500_000},
}

ALL_10_MODELS = list(MODEL_SPECS.keys())


def _extract_sd(ck):
    if isinstance(ck, dict):
        for k in ("params_ema", "ema_state_dict", "params", "model", "state_dict", "net"):
            if k in ck and isinstance(ck[k], dict):
                return ck[k]
    return ck


def build_model_and_forward(
    model_id: str,
    device: torch.device,
    ckpt: Optional[str] = None,
    ckpt2: Optional[str] = None,
):
    spec = MODEL_SPECS[model_id]
    repo_cwd = REPOS_DIR / spec["cwd"]
    os.chdir(repo_cwd)
    if str(repo_cwd) not in sys.path:
        sys.path.insert(0, str(repo_cwd))
    if model_id == "10_2024_CORUN-Colabator":
        for sub in ("basicsr_modified", "corun_colabator"):
            p = str(repo_cwd / sub)
            if p not in sys.path:
                sys.path.insert(0, p)

    if model_id == "01_2026_BiLaLoRA":
        from torchvision.transforms import Normalize
        from BiLaLoRA_Test import Backbonecs, inject_lora_to_layers

        base_p = ckpt or "weight/Base.pth"
        lora_p = ckpt2 if ckpt is not None else "weight/LoRA.pth"
        m = Backbonecs().to(device)
        m.load_state_dict(_extract_sd(torch.load(base_p, map_location="cpu")), strict=True)
        if lora_p and lora_p.lower() != "none":
            lc = torch.load(lora_p, map_location="cpu")
            cfg = lc.get("nas_lora_config") or lc.get("lora_config")
            m, _ = inject_lora_to_layers(
                m, cfg["selected_layers"], r=cfg["r"], lora_alpha=cfg["lora_alpha"], device=device
            )
            m.load_state_dict(lc["lora_state_dict"], strict=False)
        m.eval()
        norm = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        nparam = sum(p.numel() for p in m.parameters()) / 1e6

        def fwd(x):
            out = m(norm(x))
            return out[0] if isinstance(out, tuple) else out

        return nparam, fwd

    if model_id == "02_2026_StarIR":
        import yaml
        from basicsr.models.archs.StarIR_arch import StarIR

        cfg = yaml.safe_load(open("Dehazing/Options/RESIDE-6K.yml", "r"))
        nc = dict(cfg["network_g"]); nc.pop("type", None)
        m = StarIR(**nc).to(device).eval()
        ck = torch.load(ckpt or "Dehazing/pretrained_models/StarIR-RESIDE-6K.pth", map_location="cpu")
        m.load_state_dict(_extract_sd(ck), strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(x)

    if model_id == "03_2026_MDST-Dehaze":
        from models import DSNet

        enc = DSNet.Encoder().to(device).eval()
        dec = DSNet.Decoder().to(device).eval()
        sen_p = ckpt or "results/checkpoints/outdoor/Sen.pth"
        tde_p = ckpt2 or "results/checkpoints/outdoor/Tde.pth"
        enc.load_state_dict(_extract_sd(torch.load(sen_p, map_location="cpu")), strict=True)
        dec.load_state_dict(_extract_sd(torch.load(tde_p, map_location="cpu")), strict=True)
        nparam = (sum(p.numel() for p in enc.parameters()) + sum(p.numel() for p in dec.parameters())) / 1e6

        def fwd(x):
            f, x1, x2 = enc(x)
            return dec(f, x1, x2)

        return nparam, fwd

    if model_id == "04_2025_CoA":
        from torchvision.transforms import Normalize
        from model import Student_x

        m = Student_x().to(device).eval()
        ck = torch.load(ckpt or "model/EMA_model/EMA_r.pth", map_location="cpu")
        m.load_state_dict(_extract_sd(ck), strict=True)
        norm = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        nparam = sum(p.numel() for p in m.parameters()) / 1e6

        def fwd(x):
            out = m(norm(x))
            return out[0] if isinstance(out, tuple) else out

        return nparam, fwd

    if model_id == "05_2025_MB-TaylorFormerV2":
        import types
        import yaml
        sys.modules.setdefault("thop", types.SimpleNamespace(profile=None, clever_format=None))
        from basicsr.models.archs.MB_TaylorFormerV2 import MB_TaylorFormer

        cfg = yaml.safe_load(open("Dehazing/Options/MB-TaylorFormerV2-B.yml", "r"))
        nc = dict(cfg["network_g"]); nc.pop("type", None)
        m = MB_TaylorFormer(**nc).to(device).eval()
        ck = torch.load(ckpt or "Dehazing/pretrained_models/OTS-B.pth", map_location="cpu")
        ret = m.load_state_dict(_extract_sd(ck), strict=False)
        assert len(ret.unexpected_keys) == 0 and all(k.endswith(".one_M") for k in ret.missing_keys), f"Bad keys: {ret}"
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(x)

    if model_id == "06_2025_WDMamba":
        from basicsr.archs.wavemamba_arch import WaveMamba

        m = WaveMamba(in_chn=3, wf=16, n_l_blocks=[1, 2, 2, 4], ffn_scale=2.0).to(device).eval()
        ck = torch.load(ckpt or "pretrained_models/reside6k_32.15.pth", map_location="cpu")
        m.load_state_dict(_extract_sd(ck), strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        def _wd_fwd(x):
            o = m.restoration_network(x)
            return o[-1] if isinstance(o, (tuple, list)) else o
        return nparam, _wd_fwd

    if model_id == "07_2025_ASTv2":
        import yaml
        from basicsr.models.archs.ASTv2_arch import ASTv2

        cfg = yaml.safe_load(open("Dehaze/Options/RealDehazing_ASTv2_syn.yml", "r"))
        nc = dict(cfg["network_g"]); nc.pop("type", None)
        m = ASTv2(**nc).to(device).eval()
        ck = torch.load(ckpt or "Dehaze/preTrained/synHaze_ASTv2.pth", map_location="cpu")
        m.load_state_dict(_extract_sd(ck), strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(x)

    if model_id == "08_2024_DEA-Net":
        from model import Backbone

        m = Backbone().to(device).eval()
        ck = torch.load(ckpt or "../trained_models/OTS/PSNR3659_SSIM9897.pth", map_location="cpu")
        m.load_state_dict(_extract_sd(ck), strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(x)

    if model_id == "09_2024_ConvIR":
        from models.ConvIR import build_net

        m = build_net("base").to(device).eval()
        ck = torch.load(ckpt or "pretrained_models/ots-base.pkl", map_location="cpu")
        m.load_state_dict(_extract_sd(ck), strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6

        def fwd(x):
            out = m(x)
            return out[2] if isinstance(out, (list, tuple)) else out

        return nparam, fwd

    if model_id == "10_2024_CORUN-Colabator":
        from corun_colabator.archs.corun_arch import CORUN

        m = CORUN(depth=4).to(device).eval()
        ck = torch.load(ckpt or "pretrained_weights/CORUN.pth", map_location="cpu")
        m.load_state_dict(_extract_sd(ck), strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6

        def fwd(x):
            out = m(x)
            return out[0] if isinstance(out, (list, tuple)) else out

        return nparam, fwd

    raise ValueError(f"Unknown model_id={model_id!r}")


def _forward_patch(fwd, img_f32: np.ndarray, device: torch.device, pad_mult: int) -> np.ndarray:
    h, w = img_f32.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(img_f32)).permute(2, 0, 1).unsqueeze(0).to(device)
    ph = (pad_mult - h % pad_mult) % pad_mult
    pw = (pad_mult - w % pad_mult) % pad_mult
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    with torch.inference_mode():
        y = fwd(x).float()
    y = y[:, :, :h, :w].clamp(0.0, 1.0)
    return y.squeeze(0).permute(1, 2, 0).cpu().numpy()


def infer_image(fwd, rgb_u8: np.ndarray, device: torch.device, spec: dict) -> np.ndarray:
    arr = rgb_u8[:, :, ::-1] if spec["bgr"] else rgb_u8
    img_f = arr.astype(np.float32) / 255.0
    h, w = img_f.shape[:2]
    pad_mult = int(spec["pad_mult"])
    max_px = int(spec["max_px"])
    ts = int(spec["tile"])
    tp = 64

    if h * w <= max_px:
        try:
            out_f = _forward_patch(fwd, img_f, device, pad_mult)
            out_u8 = np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)
            return out_u8[:, :, ::-1] if spec["bgr"] else out_u8
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

    # Feathered tiled inference
    out = np.zeros((h, w, 3), dtype=np.float32)
    wmap = np.zeros((h, w, 1), dtype=np.float32)
    step = max(64, ts - 2 * tp)
    ys = list(range(0, max(1, h - ts + 1), step))
    if not ys or ys[-1] + ts < h:
        ys.append(max(0, h - ts))
    xs = list(range(0, max(1, w - ts + 1), step))
    if not xs or xs[-1] + ts < w:
        xs.append(max(0, w - ts))
    for y0 in ys:
        y1 = min(h, y0 + ts)
        for x0 in xs:
            x1 = min(w, x0 + ts)
            po = _forward_patch(fwd, img_f[y0:y1, x0:x1], device, pad_mult)
            ph, pw = po.shape[:2]
            wy = np.ones((ph, 1), dtype=np.float32)
            wx = np.ones((1, pw), dtype=np.float32)
            fy = min(tp, ph // 2)
            fx = min(tp, pw // 2)
            if y0 > 0 and fy > 0:
                wy[:fy, 0] = np.linspace(0.05, 1.0, fy)
            if y1 < h and fy > 0:
                wy[-fy:, 0] = np.linspace(1.0, 0.05, fy)
            if x0 > 0 and fx > 0:
                wx[0, :fx] = np.linspace(0.05, 1.0, fx)
            if x1 < w and fx > 0:
                wx[0, -fx:] = np.linspace(1.0, 0.05, fx)
            w2d = (wy * wx)[:, :, None]
            out[y0:y1, x0:x1] += po * w2d
            wmap[y0:y1, x0:x1] += w2d
    out_f = out / np.maximum(wmap, 1e-6)
    out_u8 = np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8)
    return out_u8[:, :, ::-1] if spec["bgr"] else out_u8


def profile_efficiency(model_id: str, arm: str, nparam_m: float, fwd, device: torch.device) -> Dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    x = torch.rand(1, 3, 512, 512, device=device, dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(5):
            _ = fwd(x)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        n_rep = 20
        for _ in range(n_rep):
            _ = fwd(x)
        torch.cuda.synchronize(device)
        lat_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    res = {
        "model_id": model_id,
        "arm": arm,
        "gpu": torch.cuda.get_device_name(device),
        "input_hw": [512, 512],
        "precision": "strict_fp32",
        "params_M": round(float(nparam_m), 3),
        "latency_512_ms": round(float(lat_ms), 2),
        "fps_512": round(float(1000.0 / max(lat_ms, 1e-6)), 2),
        "peak_vram_512_MB": round(float(peak_mb), 1),
    }
    out_p = REPO_ROOT / "benchmark_results" / "efficiency" / f"{arm}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[EFFICIENCY] {arm}: {res}", flush=True)
    return res


def _resolve_ckpt(p: Optional[str]) -> Optional[str]:
    if not p or p.lower() == "none":
        return p
    return str(Path(p).resolve())


def run_single(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = MODEL_SPECS[args.model]
    arm = args.arm or args.model
    ckpt_abs = _resolve_ckpt(args.ckpt)
    ckpt2_abs = _resolve_ckpt(args.ckpt2)

    eff_json = REPO_ROOT / "benchmark_results" / "efficiency" / f"{arm}.json"
    need_eff = bool(args.profile_efficiency) and not (args.skip_existing and eff_json.is_file())

    split_plan = []
    need_infer = False
    for split_id in args.splits:
        _, items = load_split(split_id)
        if args.max_images > 0:
            items = items[: args.max_images]
        out_dir = REPO_ROOT / "outputs" / "benchmark_v2" / "png" / args.track / arm / split_id
        out_dir.mkdir(parents=True, exist_ok=True)
        missing = 0
        for it in items:
            if not (args.skip_existing and (out_dir / f"{it['name']}.png").is_file()):
                missing += 1
        if missing > 0:
            need_infer = True
        split_plan.append((split_id, items, out_dir))

    # Stage 1: Model loading + optional efficiency profiling + all PNG inference
    if need_eff or need_infer:
        nparam_m, fwd = build_model_and_forward(args.model, device, ckpt=ckpt_abs, ckpt2=ckpt2_abs)
        if need_eff:
            profile_efficiency(args.model, arm, nparam_m, fwd, device)
            torch.cuda.empty_cache()
        elif args.profile_efficiency:
            print(f"[EFFICIENCY SKIP] {eff_json} exists.", flush=True)

        if need_infer:
            for split_id, items, out_dir in split_plan:
                t0 = time.time()
                skipped = 0
                for i, it in enumerate(items):
                    dst = out_dir / f"{it['name']}.png"
                    if args.skip_existing and dst.is_file():
                        skipped += 1
                        continue
                    bgr = cv2.imread(it["lq"], cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise RuntimeError(f"Failed to read {it['lq']}")
                    rgb_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    out_rgb = infer_image(fwd, rgb_u8, device, spec)
                    cv2.imwrite(str(dst), cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))
                    if rgb_u8.shape[0] * rgb_u8.shape[1] > 1_200_000:
                        torch.cuda.empty_cache()
                    if (i + 1) % 100 == 0 or (i + 1) == len(items):
                        dt = max(time.time() - t0, 1e-6)
                        print(f"  [INFER {args.track}/{arm} | {split_id}] {i+1}/{len(items)} ({(i+1-skipped)/dt:.2f} img/s, skip={skipped})", flush=True)
                torch.cuda.empty_cache()

        # Release model & CUDA allocator cache completely before spawning eval subprocesses
        del fwd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        os.chdir(REPO_ROOT)
    else:
        print(f"[INFER/EFF SKIP] All PNGs & efficiency cached for {args.track}/{arm}.", flush=True)

    # Stage 2: Decoupled unified evaluation (clean GPU memory)
    if not args.no_eval and args.max_images == 0:
        for split_id, _, out_dir in split_plan:
            eval_json = REPO_ROOT / "benchmark_results" / args.track / f"{arm}__{split_id}.json"
            if args.skip_existing and eval_json.is_file():
                print(f"  [EVAL SKIP] {eval_json} exists.", flush=True)
                continue
            cmd = [
                sys.executable,
                str(THIS_DIR / "eval_unified_png.py"),
                "--pred_dir", str(out_dir),
                "--split", split_id,
                "--arm", arm,
                "--track", args.track,
                "--cpu_workers", str(args.cpu_workers),
            ]
            subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="Unified inference + evaluation runner for DehazeBench v2.")
    ap.add_argument("--model", type=str, default=None, choices=ALL_10_MODELS + ["ALL_ZEROSHOT"])
    ap.add_argument("--arm", type=str, default=None, help="Output arm name (defaults to --model)")
    ap.add_argument("--track", type=str, default="zeroshot", choices=["zeroshot", "retrained", "ours"])
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--ckpt2", type=str, default=None, help="Optional LoRA (BiLaLoRA) or Tde (MDST) checkpoint")
    ap.add_argument("--splits", nargs="+", default=["syn_test_m61", "real_test", "owh_real_test"],
                    choices=["syn_test_m61", "syn_val_m61", "real_test", "real_val", "owh_real_test", "owh_paired_2711"])
    ap.add_argument("--profile_efficiency", action="store_true")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--no_eval", action="store_true")
    ap.add_argument("--max_images", type=int, default=0, help="Debug cap (0 = full split)")
    ap.add_argument("--cpu_workers", type=int, default=4)
    args = ap.parse_args()

    if args.model is None:
        ap.error("--model is required (one of the 10 model IDs or ALL_ZEROSHOT)")

    if args.model == "ALL_ZEROSHOT":
        # Spawn clean subprocess per model to completely isolate repo sys.path / basicsr imports
        for mid in ALL_10_MODELS:
            print(f"\n================ [ALL_ZEROSHOT] {mid} ================", flush=True)
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--model", mid,
                "--track", "zeroshot",
                "--splits", *args.splits,
                "--cpu_workers", str(args.cpu_workers),
            ]
            if args.profile_efficiency:
                cmd.append("--profile_efficiency")
            if args.skip_existing:
                cmd.append("--skip_existing")
            if args.no_eval:
                cmd.append("--no_eval")
            if args.max_images > 0:
                cmd.extend(["--max_images", str(args.max_images)])
            subprocess.run(cmd, check=True)
        # Auto-aggregate tables at the end
        subprocess.run([sys.executable, str(THIS_DIR / "aggregate_tables.py")], check=True)
        return

    run_single(args)


if __name__ == "__main__":
    main()
