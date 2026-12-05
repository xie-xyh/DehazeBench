#!/usr/bin/env python3
"""Single-(model, split) GPU inference worker with OOM-safe smooth tiling,
NaN-safe FP16 fallback, lossless PNG saving, and resume support.

MUST be invoked with the model's repo working directory (`cwd`) and `PYTHONPATH`
as defined in `common.ARMS_BY_ID[model_id]`, so bundled basicsr/utils never clash.
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import ARMS_BY_ID, OUT_ROOT, SPLITS, list_split_items, pred_img_path


def build_model_and_forward(model_id: str, device: torch.device):
    """Instantiate model, load official outdoor/real-world weights, return (params_m, forward_rgb_tensor_fn)."""
    if model_id == "01_2026_BiLaLoRA":
        from torchvision.transforms import Normalize
        from BiLaLoRA_Test import Backbonecs, inject_lora_to_layers

        m = Backbonecs().to(device)
        m.load_state_dict(torch.load("weight/Base.pth", map_location="cpu"), strict=True)
        lc = torch.load("weight/LoRA.pth", map_location="cpu")
        cfg = lc["nas_lora_config"]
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
        nc = dict(cfg["network_g"])
        nc.pop("type", None)
        m = StarIR(**nc).to(device).eval()
        ck = torch.load("Dehazing/pretrained_models/StarIR-RESIDE-6K.pth", map_location="cpu")
        m.load_state_dict(ck["params"] if "params" in ck else ck, strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(x)

    if model_id == "03_2026_MDST-Dehaze":
        from models import DSNet

        enc = DSNet.Encoder().to(device).eval()
        dec = DSNet.Decoder().to(device).eval()
        enc.load_state_dict(torch.load("results/checkpoints/outdoor/Sen.pth", map_location="cpu"), strict=True)
        dec.load_state_dict(torch.load("results/checkpoints/outdoor/Tde.pth", map_location="cpu"), strict=True)
        nparam = (sum(p.numel() for p in enc.parameters()) + sum(p.numel() for p in dec.parameters())) / 1e6

        def fwd(x):
            f, x1, x2 = enc(x)
            return dec(f, x1, x2)

        return nparam, fwd

    if model_id == "04_2025_CoA":
        from torchvision.transforms import Normalize
        from model import Student_x

        m = Student_x().to(device).eval()
        m.load_state_dict(torch.load("model/EMA_model/EMA_r.pth", map_location="cpu"), strict=True)
        norm = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(norm(x))[0]

    if model_id == "05_2025_MB-TaylorFormerV2":
        import yaml
        from basicsr.models.archs.MB_TaylorFormerV2 import MB_TaylorFormer

        cfg = yaml.safe_load(open("Dehazing/Options/MB-TaylorFormerV2-B.yml", "r"))
        nc = dict(cfg["network_g"])
        nc.pop("type", None)
        m = MB_TaylorFormer(**nc).to(device).eval()
        ck = torch.load("Dehazing/pretrained_models/OTS-B.pth", map_location="cpu")
        ret = m.load_state_dict(ck["params"], strict=False)
        assert len(ret.unexpected_keys) == 0 and all(k.endswith(".one_M") for k in ret.missing_keys)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(x)

    if model_id == "06_2025_WDMamba":
        from basicsr.archs.wavemamba_arch import WaveMamba

        m = WaveMamba(in_chn=3, wf=16, n_l_blocks=[1, 2, 2, 4], ffn_scale=2.0).to(device).eval()
        ck = torch.load("pretrained_models/reside6k_32.15.pth", map_location="cpu")
        m.load_state_dict(ck["params"], strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m.restoration_network(x)

    if model_id == "07_2025_ASTv2":
        import yaml
        from basicsr.models.archs.ASTv2_arch import ASTv2

        cfg = yaml.safe_load(open("Dehaze/Options/RealDehazing_ASTv2_syn.yml", "r"))
        nc = dict(cfg["network_g"])
        nc.pop("type", None)
        m = ASTv2(**nc).to(device).eval()
        ck = torch.load("Dehaze/preTrained/synHaze_ASTv2.pth", map_location="cpu")
        m.load_state_dict(ck["params"], strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(x)

    if model_id == "08_2024_DEA-Net":
        from model import Backbone

        m = Backbone().to(device).eval()
        m.load_state_dict(torch.load("../trained_models/OTS/PSNR3659_SSIM9897.pth", map_location="cpu"), strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(x)

    if model_id == "09_2024_ConvIR":
        from models.ConvIR import build_net

        m = build_net("base").to(device).eval()
        ck = torch.load("pretrained_models/ots-base.pkl", map_location="cpu")
        m.load_state_dict(ck["model"], strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(x)[2]

    if model_id == "10_2024_CORUN-Colabator":
        from corun_colabator.archs.corun_arch import CORUN

        m = CORUN(depth=4).to(device).eval()
        ck = torch.load("pretrained_weights/CORUN.pth", map_location="cpu")
        m.load_state_dict(ck["params_ema"], strict=True)
        nparam = sum(p.numel() for p in m.parameters()) / 1e6
        return nparam, lambda x: m(x)[0]

    raise ValueError(f"Unknown model_id: {model_id}")


def _forward_patch(fwd, rgb_f32: np.ndarray, device: torch.device, pad_mult: int, use_fp16: bool):
    """Run forward on one HWC float32 [0,1] RGB patch -> (HWC float32 [0,1] RGB, fell_back_fp32)."""
    h, w = rgb_f32.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(rgb_f32)).permute(2, 0, 1).unsqueeze(0).to(device, non_blocking=True)
    ph = (pad_mult - h % pad_mult) % pad_mult
    pw = (pad_mult - w % pad_mult) % pad_mult
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")

    fell_back = False
    with torch.inference_mode():
        if use_fp16:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y = fwd(x)
            y = y.float()
            if not torch.isfinite(y).all():
                fell_back = True
                torch.cuda.empty_cache()
                y = fwd(x).float()
        else:
            y = fwd(x).float()

    y = y[:, :, :h, :w].clamp(0.0, 1.0)
    return y.squeeze(0).permute(1, 2, 0).cpu().numpy(), fell_back


def infer_rgb_u8(
    fwd,
    rgb_u8: np.ndarray,
    device: torch.device,
    pad_mult: int,
    use_fp16: bool,
    max_pixels_full: int,
    tile_size: int,
    tile_pad: int,
):
    """Infer HWC uint8 RGB -> (out_rgb_u8, used_tile, used_fp32_fallback)."""
    rgb_f = rgb_u8.astype(np.float32) / 255.0
    h, w = rgb_f.shape[:2]
    used_tile = False
    fell_back = False

    if h * w <= max_pixels_full:
        try:
            out_f, fell_back = _forward_patch(fwd, rgb_f, device, pad_mult, use_fp16)
            return np.clip(np.round(out_f * 255.0), 0, 255).astype(np.uint8), False, fell_back
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            used_tile = True
    else:
        used_tile = True

    # Smooth linear-feathered tiled inference for large (>max_pixels_full) frames
    out = np.zeros((h, w, 3), dtype=np.float32)
    weight = np.zeros((h, w, 1), dtype=np.float32)
    ts = tile_size
    tp = tile_pad
    step = ts - 2 * tp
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
            patch = rgb_f[y0:y1, x0:x1]
            po, fb = _forward_patch(fwd, patch, device, pad_mult, use_fp16)
            fell_back = fell_back or fb
            ph_t, pw_t = po.shape[:2]
            wy = np.ones((ph_t, 1, 1), dtype=np.float32)
            wx = np.ones((1, pw_t, 1), dtype=np.float32)
            if y0 > 0:
                wy[:tp, 0, 0] = np.linspace(0.05, 1.0, min(tp, ph_t))
            if y1 < h:
                wy[-tp:, 0, 0] = np.linspace(1.0, 0.05, min(tp, ph_t))
            if x0 > 0:
                wx[0, :tp, 0] = np.linspace(0.05, 1.0, min(tp, pw_t))
            if x1 < w:
                wx[0, -tp:, 0] = np.linspace(1.0, 0.05, min(tp, pw_t))
            w2d = wy * wx
            out[y0:y1, x0:x1] += po * w2d
            weight[y0:y1, x0:x1] += w2d

    out = np.clip(out / np.maximum(weight, 1e-6), 0.0, 1.0)
    torch.cuda.empty_cache()
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8), used_tile, fell_back


def _save_png(args_tuple):
    out_path, rgb_u8 = args_tuple
    tmp_path = str(out_path) + ".tmp.png"
    bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(tmp_path, bgr_u8, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError(f"Failed writing {tmp_path}")
    os.replace(tmp_path, str(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    spec = ARMS_BY_ID[args.model]
    meta_path = out_root / "infer_meta" / f"{args.model}__{args.split}.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    img_dir = out_root / "images" / args.model / args.split
    img_dir.mkdir(parents=True, exist_ok=True)

    items = list_split_items(args.split, limit=(args.limit if args.limit > 0 else None))
    if not args.overwrite and meta_path.is_file():
        prev = json.loads(meta_path.read_text(encoding="utf-8"))
        if prev.get("status") == "DONE" and prev.get("n_total") == len(items):
            # Verify file count matches
            existing = sum(1 for it in items if pred_img_path(args.model, args.split, it["stem"], out_root).is_file())
            if existing == len(items):
                print(f"[SKIP] {args.model} | {args.split} already DONE ({existing}/{len(items)})", flush=True)
                return

    # Precision configuration (STRICT IEEE FP32 for MB-TaylorFormerV2!)
    prec = spec["precision"]
    if prec == "strict_fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        use_fp16 = False
    elif prec == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        use_fp16 = False
    elif prec == "fp16_safe":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        use_fp16 = True
    else:
        raise ValueError(f"Unknown precision mode: {prec}")

    device = torch.device("cuda")
    t_load0 = time.time()
    nparam, fwd = build_model_and_forward(args.model, device)
    t_load = time.time() - t_load0

    # Warmup on first image shape (256x256 synthetic)
    with torch.inference_mode():
        _ = _forward_patch(fwd, np.zeros((256, 256, 3), dtype=np.float32), device, spec["pad_mult"], use_fp16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t_start = time.time()
    latencies_ms = []
    n_done = 0
    n_skipped = 0
    n_tiled = 0
    n_fb = 0
    pending_writes = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as io_pool:
        for idx, it in enumerate(items, 1):
            out_p = pred_img_path(args.model, args.split, it["stem"], out_root)
            if not args.overwrite and out_p.is_file() and out_p.stat().st_size > 100:
                n_skipped += 1
                n_done += 1
                continue

            bgr = cv2.imread(it["lq_path"], cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read {it['lq_path']}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            torch.cuda.synchronize()
            t0 = time.time()
            out_rgb, used_tile, fb = infer_rgb_u8(
                fwd,
                rgb,
                device,
                pad_mult=spec["pad_mult"],
                use_fp16=use_fp16,
                max_pixels_full=spec["max_pixels_full"],
                tile_size=spec["tile_size"],
                tile_pad=spec["tile_pad"],
            )
            torch.cuda.synchronize()
            latencies_ms.append((time.time() - t0) * 1000.0)
            if used_tile:
                n_tiled += 1
            if fb:
                n_fb += 1

            pending_writes.append(io_pool.submit(_save_png, (out_p, out_rgb)))
            if len(pending_writes) >= 16:
                pending_writes.pop(0).result()
            n_done += 1

            if idx % 100 == 0 or idx == len(items):
                elapsed = time.time() - t_start
                ran = len(latencies_ms)
                rate = ran / max(elapsed, 1e-6)
                rem = (len(items) - idx) / max(rate, 1e-6) / 60.0 if ran > 0 else 0.0
                mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
                print(
                    f"[INFER {args.model} | {args.split}] {idx}/{len(items)} "
                    f"(ran={ran}, skip={n_skipped}, tile={n_tiled}, fb32={n_fb}) "
                    f"avg={mean_ms:.1f}ms | {rate:.2f} img/s | ETA {rem:.1f}m",
                    flush=True,
                )

        for fut in pending_writes:
            fut.result()

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    total_elapsed = time.time() - t_start
    meta = {
        "model_id": args.model,
        "split_id": args.split,
        "ckpt_label": spec["ckpt_label"],
        "precision": prec,
        "status": "DONE",
        "n_total": len(items),
        "n_inferred": len(latencies_ms),
        "n_skipped": n_skipped,
        "n_tiled": n_tiled,
        "n_fp32_fallback": n_fb,
        "params_m": round(nparam, 3),
        "load_sec": round(t_load, 2),
        "elapsed_sec": round(total_elapsed, 2),
        "mean_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
        "median_ms": round(float(np.median(latencies_ms)), 2) if latencies_ms else 0.0,
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    tmp_meta = str(meta_path) + ".tmp"
    Path(tmp_meta).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_meta, str(meta_path))
    print(f"[DONE] {args.model} | {args.split} | {meta['mean_ms']}ms/img | VRAM={meta['peak_vram_mb']}MB | {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
