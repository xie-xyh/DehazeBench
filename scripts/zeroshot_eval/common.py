#!/usr/bin/env python3
"""Shared configuration, dataset registry, and model registry for DehazeBench zero-shot evaluation."""
import csv
import os
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path("/home/xieyuhang/Learn/DehazeBench")
REPOS_DIR = BASE_DIR / "repos"
DATASETS_DIR = BASE_DIR / "datasets"
BASICSR_DIR = Path("/home/xieyuhang/Learn/BasicSR")
MARITIME_DIR = BASICSR_DIR / "datasets" / "MaritimeHaze"
OUT_ROOT = BASE_DIR / "outputs" / "zeroshot_benchmark"

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

# Canonical 6 target test splits
SPLITS: Dict[str, dict] = {
    "OWH_Mist_test": {
        "label": "OWH Mist (test)",
        "short": "OWH-Mist",
        "domain": "OWH",
        "paired": True,
        "lq_dir": str(DATASETS_DIR / "OWH" / "Mist" / "test" / "hazy"),
        "gt_dir": str(DATASETS_DIR / "OWH" / "Mist" / "test" / "clear"),
        "expected_n": 892,
        "est_1080_eq": 189.2,
    },
    "OWH_Moderate_test": {
        "label": "OWH Moderate (test)",
        "short": "OWH-Mod",
        "domain": "OWH",
        "paired": True,
        "lq_dir": str(DATASETS_DIR / "OWH" / "Moderate" / "test" / "hazy"),
        "gt_dir": str(DATASETS_DIR / "OWH" / "Moderate" / "test" / "clear"),
        "expected_n": 914,
        "est_1080_eq": 191.9,
    },
    "OWH_Dense_test": {
        "label": "OWH Dense (test)",
        "short": "OWH-Dense",
        "domain": "OWH",
        "paired": True,
        "lq_dir": str(DATASETS_DIR / "OWH" / "Dense" / "test" / "hazy"),
        "gt_dir": str(DATASETS_DIR / "OWH" / "Dense" / "test" / "clear"),
        "expected_n": 905,
        "est_1080_eq": 190.8,
    },
    "OWH_real-test": {
        "label": "OWH Real-Test",
        "short": "OWH-Real",
        "domain": "OWH",
        "paired": False,
        "lq_dir": str(DATASETS_DIR / "OWH" / "real-test"),
        "gt_dir": None,
        "expected_n": 500,
        "est_1080_eq": 346.0,
    },
    "MaritimeHaze_test": {
        "label": "MaritimeHaze (test)",
        "short": "MH-Test",
        "domain": "MaritimeHaze",
        "paired": True,
        "lq_dir": str(MARITIME_DIR / "test" / "lq"),
        "gt_dir": str(MARITIME_DIR / "test" / "gt"),
        "manifest": str(MARITIME_DIR / "manifest_paired.csv"),
        "expected_n": 1600,
        "est_1080_eq": 1032.5,
    },
    "MaritimeHaze_real_test": {
        "label": "MaritimeHaze (real_test)",
        "short": "MH-Real",
        "domain": "MaritimeHaze",
        "paired": False,
        "lq_dir": str(MARITIME_DIR / "real_test"),
        "gt_dir": None,
        "manifest": str(MARITIME_DIR / "manifest_real_test.csv"),
        "expected_n": 2000,
        "est_1080_eq": 1684.1,
    },
}

SPLIT_ORDER = [
    "OWH_Mist_test",
    "OWH_Moderate_test",
    "OWH_Dense_test",
    "MaritimeHaze_test",
    "OWH_real-test",
    "MaritimeHaze_real_test",
]

# Canonical 11 arms (00_Hazy_Input + 10 DehazeBench pretrained models)
ARMS: List[dict] = [
    {
        "id": "00_Hazy_Input",
        "short": "Hazy Input",
        "year": 0,
        "venue": "Baseline",
        "category": "Baseline",
        "ckpt_label": "Raw Hazy Input",
        "is_baseline": True,
        "est_s_per_1080": 0.0,
    },
    {
        "id": "01_2026_BiLaLoRA",
        "short": "BiLaLoRA (26)",
        "year": 2026,
        "venue": "CVPR 2026",
        "category": "Real-World",
        "ckpt_label": "Base+LoRA (r=8)",
        "cwd": str(REPOS_DIR / "01_2026_BiLaLoRA"),
        "pythonpath": ".",
        "precision": "strict_fp32",
        "pad_mult": 16,
        "max_pixels_full": 3_500_000,
        "tile_size": 1536,
        "tile_pad": 128,
        "est_s_per_1080": 0.32,
    },
    {
        "id": "02_2026_StarIR",
        "short": "StarIR (26)",
        "year": 2026,
        "venue": "TPAMI 2026",
        "category": "Outdoor-Synth",
        "ckpt_label": "StarIR-RESIDE-6K",
        "cwd": str(REPOS_DIR / "02_2026_StarIR"),
        "pythonpath": ".",
        "precision": "tf32",
        "pad_mult": 32,
        "max_pixels_full": 2_200_000,
        "tile_size": 1024,
        "tile_pad": 64,
        "est_s_per_1080": 1.35,
    },
    {
        "id": "03_2026_MDST-Dehaze",
        "short": "MDST (26)",
        "year": 2026,
        "venue": "PR 2026",
        "category": "Real-World",
        "ckpt_label": "outdoor/{Sen,Tde}",
        "cwd": str(REPOS_DIR / "03_2026_MDST-Dehaze"),
        "pythonpath": ".",
        "precision": "strict_fp32",
        "pad_mult": 16,
        "max_pixels_full": 3_500_000,
        "tile_size": 1536,
        "tile_pad": 128,
        "est_s_per_1080": 0.19,
    },
    {
        "id": "04_2025_CoA",
        "short": "CoA (25)",
        "year": 2025,
        "venue": "CVPR 2025",
        "category": "Real-World",
        "ckpt_label": "EMA_r (Student_x)",
        "cwd": str(REPOS_DIR / "04_2025_CoA"),
        "pythonpath": ".",
        "precision": "strict_fp32",
        "pad_mult": 16,
        "max_pixels_full": 3_500_000,
        "tile_size": 1536,
        "tile_pad": 128,
        "est_s_per_1080": 0.14,
    },
    {
        "id": "05_2025_MB-TaylorFormerV2",
        "short": "MB-TaylorV2 (25)",
        "year": 2025,
        "venue": "TPAMI 2025",
        "category": "Outdoor-Synth",
        "ckpt_label": "OTS-B (strict FP32)",
        "cwd": str(REPOS_DIR / "05_2025_MB-TaylorFormerV2"),
        "pythonpath": ".",
        "precision": "strict_fp32",
        "pad_mult": 8,
        "max_pixels_full": 2_200_000,
        "tile_size": 1024,
        "tile_pad": 64,
        "est_s_per_1080": 5.40,
    },
    {
        "id": "06_2025_WDMamba",
        "short": "WDMamba (25)",
        "year": 2025,
        "venue": "TCSVT 2025",
        "category": "Outdoor-Synth",
        "ckpt_label": "reside6k_32.15",
        "cwd": str(REPOS_DIR / "06_2025_WDMamba"),
        "pythonpath": ".",
        "precision": "strict_fp32",
        "pad_mult": 8,
        "max_pixels_full": 3_500_000,
        "tile_size": 1536,
        "tile_pad": 128,
        "est_s_per_1080": 0.58,
    },
    {
        "id": "07_2025_ASTv2",
        "short": "ASTv2 (25)",
        "year": 2025,
        "venue": "TPAMI 2025",
        "category": "Outdoor-Synth",
        "ckpt_label": "synHaze_ASTv2",
        "cwd": str(REPOS_DIR / "07_2025_ASTv2"),
        "pythonpath": ".",
        "precision": "fp16_safe",
        "pad_mult": 16,
        "max_pixels_full": 2_200_000,
        "tile_size": 1024,
        "tile_pad": 64,
        "est_s_per_1080": 1.30,
    },
    {
        "id": "08_2024_DEA-Net",
        "short": "DEA-Net (24)",
        "year": 2024,
        "venue": "TIP 2024",
        "category": "Outdoor-Synth",
        "ckpt_label": "OTS (PSNR3659)",
        "cwd": str(REPOS_DIR / "08_2024_DEA-Net" / "code"),
        "pythonpath": ".",
        "precision": "strict_fp32",
        "pad_mult": 4,
        "max_pixels_full": 3_500_000,
        "tile_size": 1536,
        "tile_pad": 128,
        "est_s_per_1080": 0.32,
    },
    {
        "id": "09_2024_ConvIR",
        "short": "ConvIR (24)",
        "year": 2024,
        "venue": "TPAMI 2024",
        "category": "Outdoor-Synth",
        "ckpt_label": "ots-base",
        "cwd": str(REPOS_DIR / "09_2024_ConvIR" / "Dehazing" / "OTS"),
        "pythonpath": ".",
        "precision": "strict_fp32",
        "pad_mult": 32,
        "max_pixels_full": 3_500_000,
        "tile_size": 1536,
        "tile_pad": 128,
        "est_s_per_1080": 0.46,
    },
    {
        "id": "10_2024_CORUN-Colabator",
        "short": "CORUN (24)",
        "year": 2024,
        "venue": "NeurIPS 2024",
        "category": "Real-World",
        "ckpt_label": "CORUN (EMA, RGB)",
        "cwd": str(REPOS_DIR / "10_2024_CORUN-Colabator"),
        "pythonpath": ".:basicsr_modified:corun_colabator",
        "precision": "fp16_safe",
        "pad_mult": 16,
        "max_pixels_full": 3_500_000,
        "tile_size": 1536,
        "tile_pad": 128,
        "est_s_per_1080": 1.10,
    },
]

ARMS_BY_ID = {a["id"]: a for a in ARMS}
MODEL_IDS = [a["id"] for a in ARMS if not a.get("is_baseline")]
ALL_ARM_IDS = [a["id"] for a in ARMS]


def _load_maritime_paired_meta() -> Dict[str, dict]:
    meta = {}
    p = MARITIME_DIR / "manifest_paired.csv"
    if not p.is_file():
        return meta
    with open(p, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("split") == "test":
                fname = os.path.basename(r["lq_path"])
                meta[fname] = {
                    "regime": r.get("regime", "unknown"),
                    "source": r.get("source", "unknown"),
                    "tier": r.get("selection_tier", "unknown"),
                }
    return meta


def _load_maritime_real_meta() -> Dict[str, dict]:
    meta = {}
    p = MARITIME_DIR / "manifest_real_test.csv"
    if not p.is_file():
        return meta
    with open(p, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            path_col = r.get("path") or r.get("img_path") or r.get("dest_path") or r.get("filename") or ""
            fname = os.path.basename(path_col) if path_col else r.get("name", "")
            if fname:
                meta[fname] = {"source": r.get("source", fname.split("__")[0] if "__" in fname else "unknown")}
    return meta


def list_split_items(split_id: str, limit: Optional[int] = None) -> List[dict]:
    """Return sorted list of items for a split: {name, stem, lq_path, gt_path, source, regime, tier}."""
    sp = SPLITS[split_id]
    lq_dir = Path(sp["lq_dir"])
    gt_dir = Path(sp["gt_dir"]) if sp["gt_dir"] else None

    fnames = sorted(
        f for f in os.listdir(lq_dir)
        if f.lower().endswith(IMG_EXTS) and not f.startswith(".")
    )

    mh_paired_meta = _load_maritime_paired_meta() if split_id == "MaritimeHaze_test" else {}
    mh_real_meta = _load_maritime_real_meta() if split_id == "MaritimeHaze_real_test" else {}

    gt_by_stem = {}
    if gt_dir is not None:
        for gf in os.listdir(gt_dir):
            if gf.lower().endswith(IMG_EXTS) and not gf.startswith("."):
                gt_by_stem[Path(gf).stem] = str(gt_dir / gf)

    items = []
    for fn in fnames:
        stem = Path(fn).stem
        lq_path = str(lq_dir / fn)
        gt_path = None
        if gt_dir is not None:
            exact = gt_dir / fn
            if exact.is_file():
                gt_path = str(exact)
            elif stem in gt_by_stem:
                gt_path = gt_by_stem[stem]
            else:
                raise FileNotFoundError(f"Missing GT for {lq_path} in {gt_dir}")

        if split_id == "MaritimeHaze_test":
            m = mh_paired_meta.get(fn, {})
            src = m.get("source", fn.split("__")[0] if "__" in fn else "unknown")
            reg = m.get("regime", "unknown")
            tier = m.get("tier", "unknown")
        elif split_id == "MaritimeHaze_real_test":
            m = mh_real_meta.get(fn, {})
            src = m.get("source", fn.split("__")[0] if "__" in fn else "unknown")
            reg = "real"
            tier = "real"
        else:
            src = split_id
            reg = split_id
            tier = split_id

        items.append({
            "name": fn,
            "stem": stem,
            "lq_path": lq_path,
            "gt_path": gt_path,
            "source": src,
            "regime": reg,
            "tier": tier,
        })

    if limit is not None and limit > 0:
        if split_id == "MaritimeHaze_real_test" and limit < len(items):
            # Always include the largest 4912x3264 image in mini-validation to stress-test tiling
            big_idx = next((i for i, it in enumerate(items) if "fog-51" in it["name"]), None)
            picked = items[:limit]
            if big_idx is not None and big_idx >= limit:
                picked[-1] = items[big_idx]
            return picked
        return items[:limit]
    return items


def pred_img_path(arm_id: str, split_id: str, stem: str, out_root: Path = OUT_ROOT) -> Path:
    return out_root / "images" / arm_id / split_id / f"{stem}.png"
