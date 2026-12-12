#!/usr/bin/env python3
"""Canonical zero-leakage dataset split registry for DehazeBench paper benchmark (v2)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO_ROOT / "datasets"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _find_match(root: Path, rel: str) -> Path:
    p = root / rel
    if p.is_file():
        return p
    stem = Path(rel).with_suffix("")
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        cand = root / (str(stem) + ext)
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing file for rel={rel!r} under {root}")


def load_split(split_id: str) -> Tuple[bool, List[Dict]]:
    """Return ``(is_paired, items)`` where each item has keys:
    ``name`` (flat PNG stem), ``rel``, ``lq``, ``gt`` (or None), ``source``, ``regime``, ``is_identity``.
    """
    mhv2 = DATASETS_DIR / "MaritimeHazeV2"
    mrh = DATASETS_DIR / "MaritimeRealHazy"
    owh = DATASETS_DIR / "OWH"

    if split_id in ("syn_test_m61", "syn_val_m61"):
        sub = "test" if split_id == "syn_test_m61" else "val"
        lq_dir = mhv2 / "synthetic" / sub / "lq_m61"
        gt_dir = mhv2 / "synthetic" / sub / "gt"
        meta = mhv2 / "synthetic" / f"meta_info_{sub}.txt"
        params_jl = mhv2 / "manifests" / f"synthetic_{sub}_m61_params.jsonl"
        reg_map: Dict[str, Tuple[str, int]] = {}
        if params_jl.is_file():
            with open(params_jl, "r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    rel_k = rec.get("flat_name", rec.get("rel", rec.get("filename", "")))
                    pinfo = rec.get("params", rec)
                    reg = str(pinfo.get("regime", rec.get("regime", "unknown")))
                    is_id = int(bool(pinfo.get("is_identity", rec.get("is_identity", False))))
                    reg_map[Path(rel_k).stem] = (reg, is_id)
        if meta.is_file():
            rels = [ln.strip() for ln in open(meta, encoding="utf-8") if ln.strip()]
        else:
            rels = sorted(p.name for p in lq_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        items = []
        for rel in rels:
            lq_p = _find_match(lq_dir, rel)
            gt_p = _find_match(gt_dir, rel)
            stem = Path(rel).stem
            reg, is_id = reg_map.get(stem, ("unknown", 0))
            items.append({
                "name": stem,
                "rel": rel,
                "lq": str(lq_p),
                "gt": str(gt_p),
                "source": stem.split("__")[0] if "__" in stem else "mhv2",
                "regime": reg,
                "is_identity": is_id,
            })
        return True, items

    if split_id in ("real_test", "real_val"):
        sub = "test" if split_id == "real_test" else "val"
        root = mrh / sub
        manifest = mrh / "manifests" / f"{sub}.txt"
        if manifest.is_file():
            rels = [ln.strip() for ln in open(manifest, encoding="utf-8") if ln.strip()]
        else:
            rels = []
            for dp, _, fns in os.walk(root, followlinks=True):
                for fn in sorted(fns):
                    if Path(fn).suffix.lower() in IMG_EXTS:
                        rels.append(os.path.relpath(os.path.join(dp, fn), root))
            rels.sort()
        items = []
        for rel in rels:
            lq_p = root / rel
            if not lq_p.is_file():
                raise FileNotFoundError(f"Missing real image: {lq_p}")
            flat = str(Path(rel).with_suffix("")).replace("/", "__")
            src = rel.split("/")[0] if "/" in rel else "real"
            items.append({
                "name": flat,
                "rel": rel,
                "lq": str(lq_p),
                "gt": None,
                "source": src,
                "regime": "real",
                "is_identity": 0,
            })
        return False, items

    if split_id == "owh_real_test":
        root = owh / "real-test"
        files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        items = [{
            "name": p.stem,
            "rel": p.name,
            "lq": str(p),
            "gt": None,
            "source": "owh_real_test",
            "regime": "real",
            "is_identity": 0,
        } for p in files]
        return False, items

    if split_id == "owh_paired_2711":
        items = []
        for reg in ("Mist", "Moderate", "Dense"):
            lq_dir = owh / reg / "test" / "hazy"
            gt_dir = owh / reg / "test" / "clear"
            for p in sorted(lq_dir.iterdir()):
                if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                    continue
                gt_p = _find_match(gt_dir, p.name)
                items.append({
                    "name": f"{reg}__{p.stem}",
                    "rel": f"{reg}/{p.name}",
                    "lq": str(p),
                    "gt": str(gt_p),
                    "source": "owh_paired",
                    "regime": reg,
                    "is_identity": 0,
                })
        return True, items

    raise ValueError(f"Unknown split_id={split_id!r}")
