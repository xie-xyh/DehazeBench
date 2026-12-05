#!/usr/bin/env python3
"""Unified end-to-end GPU verification script for all 10 DehazeBench models.

Runs each model in an isolated subprocess with its own PYTHONPATH so bundled
basicsr/utils directories never shadow each other. Loads official pretrained
checkpoints, runs inference on a real non-square SOTS test image (matched to
each checkpoint's indoor/outdoor training split), tests padding/unpadding,
saves outputs, and reports Params, Latency, Peak VRAM, and PSNR/SSIM.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

BASE = Path("/home/xieyuhang/Learn/DehazeBench")
REPOS = BASE / "repos"
OUT_DIR = BASE / "outputs" / "verify_samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = {
    "indoor": (
        BASE / "datasets" / "SOTS-Test" / "valid_indoor" / "input" / "1400_10.png",
        BASE / "datasets" / "SOTS-Test" / "valid_indoor" / "gt" / "1400.png",
    ),
    "outdoor": (
        BASE / "datasets" / "SOTS-Test" / "valid_outdoor" / "input" / "0001_0.8_0.2.jpg",
        BASE / "datasets" / "SOTS-Test" / "valid_outdoor" / "gt" / "0001.png",
    ),
}

COMMON_HEADER = r"""
import json, math, os, time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

SAMPLE_IN = os.environ["DEHAZEBENCH_SAMPLE_IN"]
SAMPLE_GT = os.environ["DEHAZEBENCH_SAMPLE_GT"]
OUT_PATH  = os.environ["DEHAZEBENCH_OUT_PATH"]

def load_rgb_tensor(path):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).cuda()
    return t, img

def pad_to_mult(x, mult):
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w

def eval_and_save(pred_rgb_tensor, gt_rgb_np):
    pred_np = pred_rgb_tensor.clamp(0, 1).squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    cv2.imwrite(OUT_PATH, cv2.cvtColor((pred_np * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
    psnr = float(peak_signal_noise_ratio(gt_rgb_np, pred_np, data_range=1.0))
    ssim = float(structural_similarity(gt_rgb_np, pred_np, channel_axis=2, data_range=1.0))
    return psnr, ssim
"""

MODELS = [
    {
        "id": "01_2026_BiLaLoRA",
        "year": 2026,
        "venue": "CVPR 2026",
        "split": "outdoor",
        "cwd": str(REPOS / "01_2026_BiLaLoRA"),
        "pythonpath": ".",
        "code": COMMON_HEADER + r"""
from torchvision.transforms import Normalize
from BiLaLoRA_Test import Backbonecs, inject_lora_to_layers
device = torch.device("cuda")
m = Backbonecs().to(device)
m.load_state_dict(torch.load("weight/Base.pth", map_location="cpu"), strict=True)
lora_ckpt = torch.load("weight/LoRA.pth", map_location="cpu")
cfg = lora_ckpt["nas_lora_config"]
m, _ = inject_lora_to_layers(m, cfg["selected_layers"], r=cfg["r"], lora_alpha=cfg["lora_alpha"], device=device)
m.load_state_dict(lora_ckpt["lora_state_dict"], strict=False)
m.eval()
nparam = sum(p.numel() for p in m.parameters()) / 1e6
x, _ = load_rgb_tensor(SAMPLE_IN)
_, gt = load_rgb_tensor(SAMPLE_GT)
norm = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
xp, h, w = pad_to_mult(norm(x), 16)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = m(xp)
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    out = m(xp)
    y = (out[0] if isinstance(out, tuple) else out)[:, :, :h, :w]
torch.cuda.synchronize()
dt = (time.time() - t0) * 1000
vram = torch.cuda.max_memory_allocated() / 1024**2
psnr, ssim = eval_and_save(y, gt)
print("RESULT_JSON:" + json.dumps({"params_m": round(nparam, 2), "time_ms": round(dt, 1), "vram_mb": round(vram, 1), "psnr": round(psnr, 2), "ssim": round(ssim, 4), "ckpt": f"Base+LoRA(r={cfg['r']})", "out_shape": list(y.shape)}))
""",
    },
    {
        "id": "02_2026_StarIR",
        "year": 2026,
        "venue": "IEEE TPAMI 2026",
        "split": "indoor",
        "cwd": str(REPOS / "02_2026_StarIR"),
        "pythonpath": ".",
        "code": COMMON_HEADER + r"""
import yaml
from basicsr.models.archs.StarIR_arch import StarIR
cfg = yaml.safe_load(open("Dehazing/Options/ITS.yml"))
nc = dict(cfg["network_g"]); nc.pop("type", None)
m = StarIR(**nc).cuda().eval()
ckpt = torch.load("Dehazing/pretrained_models/StarIR-ITS.pth", map_location="cpu")
m.load_state_dict(ckpt["params"] if "params" in ckpt else ckpt, strict=True)
nparam = sum(p.numel() for p in m.parameters()) / 1e6
x, _ = load_rgb_tensor(SAMPLE_IN)
_, gt = load_rgb_tensor(SAMPLE_GT)
xp, h, w = pad_to_mult(x, 32)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = m(xp)
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    y = m(xp)[:, :, :h, :w]
torch.cuda.synchronize()
dt = (time.time() - t0) * 1000
vram = torch.cuda.max_memory_allocated() / 1024**2
psnr, ssim = eval_and_save(y, gt)
print("RESULT_JSON:" + json.dumps({"params_m": round(nparam, 2), "time_ms": round(dt, 1), "vram_mb": round(vram, 1), "psnr": round(psnr, 2), "ssim": round(ssim, 4), "ckpt": "StarIR-ITS.pth", "out_shape": list(y.shape)}))
""",
    },
    {
        "id": "03_2026_MDST-Dehaze",
        "year": 2026,
        "venue": "PR 2026",
        "split": "outdoor",
        "cwd": str(REPOS / "03_2026_MDST-Dehaze"),
        "pythonpath": ".",
        "code": COMMON_HEADER + r"""
from models import DSNet
enc = DSNet.Encoder().cuda().eval()
dec = DSNet.Decoder().cuda().eval()
enc.load_state_dict(torch.load("results/checkpoints/outdoor/Sen.pth", map_location="cpu"), strict=True)
dec.load_state_dict(torch.load("results/checkpoints/outdoor/Tde.pth", map_location="cpu"), strict=True)
nparam = (sum(p.numel() for p in enc.parameters()) + sum(p.numel() for p in dec.parameters())) / 1e6
x, _ = load_rgb_tensor(SAMPLE_IN)
_, gt = load_rgb_tensor(SAMPLE_GT)
xp, h, w = pad_to_mult(x, 16)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    f, x1, x2 = enc(xp)
    _ = dec(f, x1, x2)
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    f, x1, x2 = enc(xp)
    y = dec(f, x1, x2)[:, :, :h, :w]
torch.cuda.synchronize()
dt = (time.time() - t0) * 1000
vram = torch.cuda.max_memory_allocated() / 1024**2
psnr, ssim = eval_and_save(y, gt)
print("RESULT_JSON:" + json.dumps({"params_m": round(nparam, 2), "time_ms": round(dt, 1), "vram_mb": round(vram, 1), "psnr": round(psnr, 2), "ssim": round(ssim, 4), "ckpt": "outdoor/{Sen,Tde}.pth", "out_shape": list(y.shape)}))
""",
    },
    {
        "id": "04_2025_CoA",
        "year": 2025,
        "venue": "CVPR 2025",
        "split": "outdoor",
        "cwd": str(REPOS / "04_2025_CoA"),
        "pythonpath": ".",
        "code": COMMON_HEADER + r"""
from torchvision.transforms import Normalize
from model import Student_x
m = Student_x().cuda().eval()
m.load_state_dict(torch.load("model/EMA_model/EMA_r.pth", map_location="cpu"), strict=True)
nparam = sum(p.numel() for p in m.parameters()) / 1e6
x, _ = load_rgb_tensor(SAMPLE_IN)
_, gt = load_rgb_tensor(SAMPLE_GT)
norm = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
xp, h, w = pad_to_mult(norm(x), 16)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = m(xp)
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    y = m(xp)[0][:, :, :h, :w]
torch.cuda.synchronize()
dt = (time.time() - t0) * 1000
vram = torch.cuda.max_memory_allocated() / 1024**2
psnr, ssim = eval_and_save(y, gt)
print("RESULT_JSON:" + json.dumps({"params_m": round(nparam, 2), "time_ms": round(dt, 1), "vram_mb": round(vram, 1), "psnr": round(psnr, 2), "ssim": round(ssim, 4), "ckpt": "EMA_r.pth(Student_x)", "out_shape": list(y.shape)}))
""",
    },
    {
        "id": "05_2025_MB-TaylorFormerV2",
        "year": 2025,
        "venue": "IEEE TPAMI 2025",
        "split": "indoor",
        "cwd": str(REPOS / "05_2025_MB-TaylorFormerV2"),
        "pythonpath": ".",
        "code": COMMON_HEADER + r"""
import yaml
from basicsr.models.archs.MB_TaylorFormerV2 import MB_TaylorFormer
cfg = yaml.safe_load(open("Dehazing/Options/MB-TaylorFormerV2-B.yml"))
nc = dict(cfg["network_g"]); nc.pop("type", None)
m = MB_TaylorFormer(**nc).cuda().eval()
ckpt = torch.load("Dehazing/pretrained_models/ITS-B.pth", map_location="cpu")
ret = m.load_state_dict(ckpt["params"], strict=False)
assert len(ret.unexpected_keys) == 0 and all(k.endswith(".one_M") for k in ret.missing_keys)
nparam = sum(p.numel() for p in m.parameters()) / 1e6
x, _ = load_rgb_tensor(SAMPLE_IN)
_, gt = load_rgb_tensor(SAMPLE_GT)
xp, h, w = pad_to_mult(x, 8)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = m(xp)
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    y = m(xp)[:, :, :h, :w]
torch.cuda.synchronize()
dt = (time.time() - t0) * 1000
vram = torch.cuda.max_memory_allocated() / 1024**2
psnr, ssim = eval_and_save(y, gt)
print("RESULT_JSON:" + json.dumps({"params_m": round(nparam, 2), "time_ms": round(dt, 1), "vram_mb": round(vram, 1), "psnr": round(psnr, 2), "ssim": round(ssim, 4), "ckpt": "ITS-B.pth", "out_shape": list(y.shape)}))
""",
    },
    {
        "id": "06_2025_WDMamba",
        "year": 2025,
        "venue": "IEEE TCSVT 2025",
        "split": "indoor",
        "cwd": str(REPOS / "06_2025_WDMamba"),
        "pythonpath": ".",
        "code": COMMON_HEADER + r"""
from basicsr.archs.wavemamba_arch import WaveMamba
m = WaveMamba(in_chn=3, wf=16, n_l_blocks=[1, 2, 2, 4], ffn_scale=2.0).cuda().eval()
ckpt = torch.load("pretrained_models/reside6k_32.15.pth", map_location="cpu")
m.load_state_dict(ckpt["params"], strict=True)
nparam = sum(p.numel() for p in m.parameters()) / 1e6
x, _ = load_rgb_tensor(SAMPLE_IN)
_, gt = load_rgb_tensor(SAMPLE_GT)
xp, h, w = pad_to_mult(x, 8)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = m.restoration_network(xp)
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    y = m.restoration_network(xp)[:, :, :h, :w]
torch.cuda.synchronize()
dt = (time.time() - t0) * 1000
vram = torch.cuda.max_memory_allocated() / 1024**2
psnr, ssim = eval_and_save(y, gt)
print("RESULT_JSON:" + json.dumps({"params_m": round(nparam, 2), "time_ms": round(dt, 1), "vram_mb": round(vram, 1), "psnr": round(psnr, 2), "ssim": round(ssim, 4), "ckpt": "reside6k_32.15.pth", "out_shape": list(y.shape)}))
""",
    },
    {
        "id": "07_2025_ASTv2",
        "year": 2025,
        "venue": "IEEE TPAMI 2025",
        "split": "outdoor",
        "cwd": str(REPOS / "07_2025_ASTv2"),
        "pythonpath": ".",
        "code": COMMON_HEADER + r"""
import yaml
from basicsr.models.archs.ASTv2_arch import ASTv2
cfg = yaml.safe_load(open("Dehaze/Options/RealDehazing_ASTv2_syn.yml"))
nc = dict(cfg["network_g"]); nc.pop("type", None)
m = ASTv2(**nc).cuda().eval()
ckpt = torch.load("Dehaze/preTrained/synHaze_ASTv2.pth", map_location="cpu")
m.load_state_dict(ckpt["params"], strict=True)
nparam = sum(p.numel() for p in m.parameters()) / 1e6
x, _ = load_rgb_tensor(SAMPLE_IN)
_, gt = load_rgb_tensor(SAMPLE_GT)
xp, h, w = pad_to_mult(x, 16)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = m(xp[:, :, :256, :256])
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    y = m(xp)[:, :, :h, :w]
torch.cuda.synchronize()
dt = (time.time() - t0) * 1000
vram = torch.cuda.max_memory_allocated() / 1024**2
psnr, ssim = eval_and_save(y, gt)
print("RESULT_JSON:" + json.dumps({"params_m": round(nparam, 2), "time_ms": round(dt, 1), "vram_mb": round(vram, 1), "psnr": round(psnr, 2), "ssim": round(ssim, 4), "ckpt": "synHaze_ASTv2.pth", "out_shape": list(y.shape)}))
""",
    },
    {
        "id": "08_2024_DEA-Net",
        "year": 2024,
        "venue": "IEEE TIP 2024",
        "split": "indoor",
        "cwd": str(REPOS / "08_2024_DEA-Net" / "code"),
        "pythonpath": ".",
        "code": COMMON_HEADER + r"""
from model import Backbone
m = Backbone().cuda().eval()
ckpt = torch.load("../trained_models/ITS/PSNR4131_SSIM9945.pth", map_location="cpu")
m.load_state_dict(ckpt, strict=True)
nparam = sum(p.numel() for p in m.parameters()) / 1e6
x, _ = load_rgb_tensor(SAMPLE_IN)
_, gt = load_rgb_tensor(SAMPLE_GT)
xp, h, w = pad_to_mult(x, 4)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = m(xp)
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    y = m(xp)[:, :, :h, :w]
torch.cuda.synchronize()
dt = (time.time() - t0) * 1000
vram = torch.cuda.max_memory_allocated() / 1024**2
psnr, ssim = eval_and_save(y, gt)
print("RESULT_JSON:" + json.dumps({"params_m": round(nparam, 2), "time_ms": round(dt, 1), "vram_mb": round(vram, 1), "psnr": round(psnr, 2), "ssim": round(ssim, 4), "ckpt": "ITS/PSNR4131_SSIM9945.pth", "out_shape": list(y.shape)}))
""",
    },
    {
        "id": "09_2024_ConvIR",
        "year": 2024,
        "venue": "IEEE TPAMI 2024",
        "split": "indoor",
        "cwd": str(REPOS / "09_2024_ConvIR" / "Dehazing" / "ITS"),
        "pythonpath": ".",
        "code": COMMON_HEADER + r"""
from models.ConvIR import build_net
m = build_net("base", "ITS").cuda().eval()
ckpt = torch.load("pretrained_models/its-base.pkl", map_location="cpu")
m.load_state_dict(ckpt["model"], strict=True)
nparam = sum(p.numel() for p in m.parameters()) / 1e6
x, _ = load_rgb_tensor(SAMPLE_IN)
_, gt = load_rgb_tensor(SAMPLE_GT)
xp, h, w = pad_to_mult(x, 32)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = m(xp)
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    y = m(xp)[2][:, :, :h, :w]
torch.cuda.synchronize()
dt = (time.time() - t0) * 1000
vram = torch.cuda.max_memory_allocated() / 1024**2
psnr, ssim = eval_and_save(y, gt)
print("RESULT_JSON:" + json.dumps({"params_m": round(nparam, 2), "time_ms": round(dt, 1), "vram_mb": round(vram, 1), "psnr": round(psnr, 2), "ssim": round(ssim, 4), "ckpt": "its-base.pkl", "out_shape": list(y.shape)}))
""",
    },
    {
        "id": "10_2024_CORUN-Colabator",
        "year": 2024,
        "venue": "NeurIPS 2024",
        "split": "outdoor",
        "cwd": str(REPOS / "10_2024_CORUN-Colabator"),
        "pythonpath": ".:basicsr_modified:corun_colabator",
        "code": COMMON_HEADER + r"""
from corun_colabator.archs.corun_arch import CORUN
m = CORUN(depth=4).cuda().eval()
ckpt = torch.load("pretrained_weights/CORUN.pth", map_location="cpu")
m.load_state_dict(ckpt["params_ema"], strict=True)
nparam = sum(p.numel() for p in m.parameters()) / 1e6
bgr = cv2.imread(SAMPLE_IN).astype(np.float32) / 255.0
x = torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0).cuda()
_, gt = load_rgb_tensor(SAMPLE_GT)
xp, h, w = pad_to_mult(x, 16)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    _ = m(xp)
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    y_bgr = m(xp)[0][:, :, :h, :w]
torch.cuda.synchronize()
dt = (time.time() - t0) * 1000
vram = torch.cuda.max_memory_allocated() / 1024**2
y_rgb = y_bgr[:, [2, 1, 0], :, :]
psnr, ssim = eval_and_save(y_rgb, gt)
print("RESULT_JSON:" + json.dumps({"params_m": round(nparam, 2), "time_ms": round(dt, 1), "vram_mb": round(vram, 1), "psnr": round(psnr, 2), "ssim": round(ssim, 4), "ckpt": "CORUN.pth(params_ema)", "out_shape": list(y_rgb.shape)}))
""",
    },
]


def main():
    py = sys.executable
    results = []
    ok = 0
    print(f"Python: {py}")
    print("-" * 116)
    print(f"{'Model':<26} {'Status':<6} {'Split':<8} {'Params':>7} {'Latency':>9} {'VRAM':>9} {'PSNR':>7} {'SSIM':>7}  Checkpoint")
    print("-" * 116)
    for spec in MODELS:
        sample_in, sample_gt = SAMPLES[spec["split"]]
        env = os.environ.copy()
        env["PYTHONPATH"] = spec["pythonpath"]
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
        env["DEHAZEBENCH_SAMPLE_IN"] = str(sample_in)
        env["DEHAZEBENCH_SAMPLE_GT"] = str(sample_gt)
        env["DEHAZEBENCH_OUT_PATH"] = str(OUT_DIR / f"{spec['id']}.png")
        proc = subprocess.run(
            [py, "-c", spec["code"]],
            cwd=spec["cwd"],
            env=env,
            capture_output=True,
            text=True,
        )
        parsed = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                parsed = json.loads(line.split("RESULT_JSON:", 1)[1])
        if proc.returncode == 0 and parsed:
            ok += 1
            print(
                f"{spec['id']:<26} {'PASS':<6} {spec['split']:<8} {parsed['params_m']:>6.2f}M "
                f"{parsed['time_ms']:>7.1f}ms {parsed['vram_mb']:>7.1f}MB "
                f"{parsed['psnr']:>7.2f} {parsed['ssim']:>7.4f}  {parsed['ckpt']}"
            )
            results.append({"id": spec["id"], "split": spec["split"], "status": "PASS", **parsed})
        else:
            err_tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            print(f"{spec['id']:<26} {'FAIL':<6} {spec['split']:<8} " + " | ".join(err_tail))
            results.append({"id": spec["id"], "split": spec["split"], "status": "FAIL", "error": "\n".join(err_tail)})
    print("-" * 116)
    print(f"Summary: {ok}/{len(MODELS)} models passed end-to-end GPU verification.")
    (OUT_DIR / "verify_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    sys.exit(0 if ok == len(MODELS) else 1)


if __name__ == "__main__":
    main()
