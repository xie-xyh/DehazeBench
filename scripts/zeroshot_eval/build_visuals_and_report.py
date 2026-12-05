#!/usr/bin/env python3
"""Aggregate all zero-shot benchmark metrics and generate publication-grade
tables, multi-model visual comparison plates, zoom-in artifact audits, and charts.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import ALL_ARM_IDS, ARMS, ARMS_BY_ID, BASICSR_DIR, MODEL_IDS, OUT_ROOT, SPLIT_ORDER, SPLITS, list_split_items, pred_img_path

# Color palette by arm category
CAT_COLORS = {
    "Baseline": "#6c757d",
    "Real-World": "#0d9488",
    "Outdoor-Synth": "#2563eb",
}
CAT_BG_RGB = {
    "Baseline": (75, 85, 99),
    "Real-World": (15, 118, 110),
    "Outdoor-Synth": (29, 78, 216),
    "GT": (180, 83, 9),
}


def _load_font(size: int):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.isfile(cand):
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def _load_font_regular(size: int):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.isfile(cand):
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def load_all_results(out_root: Path):
    metrics = defaultdict(dict)
    infer_meta = defaultdict(dict)
    for aid in ALL_ARM_IDS:
        for sid in SPLIT_ORDER:
            mp = out_root / "metrics_json" / f"{aid}__{sid}.json"
            if mp.is_file():
                metrics[aid][sid] = json.loads(mp.read_text(encoding="utf-8"))
            ip = out_root / "infer_meta" / f"{aid}__{sid}.json"
            if ip.is_file():
                infer_meta[aid][sid] = json.loads(ip.read_text(encoding="utf-8"))
    return metrics, infer_meta


def load_basicsr_reference():
    """Load user's maritime-trained 019b / 015e reference metrics if available."""
    ref = {}
    res_dir = BASICSR_DIR / "research" / "019_maritime_haze"
    p_paired = res_dir / "eval_019b_paired_cross_domain.json"
    p_owh_r = res_dir / "eval_019b_owh_real500_rgb.json"
    p_dg = res_dir / "eval_019b_domain_gap_summary.json"
    if p_paired.is_file():
        d = json.loads(p_paired.read_text(encoding="utf-8"))
        mh = d.get("maritimehaze_test_1600", {})
        for k in ("019b", "015e"):
            if k in mh:
                ref.setdefault(k, {})["MaritimeHaze_test"] = mh[k].get("overall_paired_test", {})
    if p_owh_r.is_file():
        d = json.loads(p_owh_r.read_text(encoding="utf-8"))
        for k in ("019b", "015e"):
            if k in d:
                ref.setdefault(k, {})["OWH_real-test"] = d[k].get("means", {})
    if p_dg.is_file():
        d = json.loads(p_dg.read_text(encoding="utf-8"))
        mhr = d.get("maritimehaze_real_test_2000_rgb", d.get("maritimehaze_real_2000", {}))
        for k in ("019b", "015e"):
            if k in mhr:
                ref.setdefault(k, {})["MaritimeHaze_real_test"] = mhr[k].get("means", {})
    return ref


def _mval(metrics, aid, sid, key, default=float("nan")):
    d = metrics.get(aid, {}).get(sid, {}).get("overall", {}).get("means", {})
    return d.get(key, default)


def _fmt(v, nd=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.{nd}f}"


def write_tables(metrics, infer_meta, ref, out_root: Path):
    tdir = out_root / "summary" / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    # 1. Paired FR summary
    paired_splits = ["OWH_Mist_test", "OWH_Moderate_test", "OWH_Dense_test", "MaritimeHaze_test"]
    owh_paired = ["OWH_Mist_test", "OWH_Moderate_test", "OWH_Dense_test"]

    rows_fr = []
    for aid in ALL_ARM_IDS:
        arm = ARMS_BY_ID[aid]
        r = {"Arm": aid, "Model": arm["short"], "Category": arm["category"], "Checkpoint": arm["ckpt_label"]}
        for sid in paired_splits:
            tag = SPLITS[sid]["short"]
            r[f"{tag}_PSNR"] = _mval(metrics, aid, sid, "psnr")
            r[f"{tag}_SSIM"] = _mval(metrics, aid, sid, "ssim")
            r[f"{tag}_LPIPS"] = _mval(metrics, aid, sid, "lpips")
            r[f"{tag}_dE00"] = _mval(metrics, aid, sid, "ciede2000")
        # OWH 3-split macro average
        for mk, suf in [("psnr", "PSNR"), ("ssim", "SSIM"), ("lpips", "LPIPS"), ("ciede2000", "dE00")]:
            vals = [_mval(metrics, aid, s, mk) for s in owh_paired]
            vals = [v for v in vals if math.isfinite(v)]
            r[f"OWH-Macro_{suf}"] = float(np.mean(vals)) if vals else float("nan")
        rows_fr.append(r)

    _save_csv(tdir / "01_paired_fr_summary.csv", rows_fr)

    md_lines = [
        "# Paired Test Full-Reference (FR) Benchmark (Zero-Shot Pretrained)",
        "",
        "| Model | Cat. | Ckpt | OWH-Mist PSNR/SSIM/LPIPS/ΔE | OWH-Mod PSNR/SSIM/LPIPS/ΔE | OWH-Dense PSNR/SSIM/LPIPS/ΔE | **OWH-Macro** PSNR/SSIM/LPIPS/ΔE | **MH-Test (1600)** PSNR/SSIM/LPIPS/ΔE |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows_fr:
        def quad(p):
            return f"{_fmt(r[p+'_PSNR'],2)} / {_fmt(r[p+'_SSIM'],4)} / {_fmt(r[p+'_LPIPS'],4)} / {_fmt(r[p+'_dE00'],2)}"
        md_lines.append(
            f"| {r['Model']} | {r['Category']} | `{r['Checkpoint']}` | {quad('OWH-Mist')} | {quad('OWH-Mod')} | {quad('OWH-Dense')} | **{quad('OWH-Macro')}** | **{quad('MH-Test')}** |"
        )
    if "019b" in ref and "MaritimeHaze_test" in ref["019b"]:
        rmh = ref["019b"]["MaritimeHaze_test"]
        md_lines.append(
            f"| *Ref: 019b MaritimeSFNetV2 (Trained)* | *In-Domain* | `019b` | — | — | — | — | *{_fmt(rmh.get('psnr'),2)} / {_fmt(rmh.get('ssim'),4)} / — / —* |"
        )
    (tdir / "01_paired_fr_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 2. Paired NR summary (FADE, NIQE, BRISQUE, MUSIQ, MANIQA, CLIPIQA across 4 paired splits)
    rows_pnr = []
    for aid in ALL_ARM_IDS:
        arm = ARMS_BY_ID[aid]
        r = {"Arm": aid, "Model": arm["short"], "Category": arm["category"]}
        for sid in paired_splits:
            tag = SPLITS[sid]["short"]
            for mk in ("fade", "niqe", "brisque", "musiq", "maniqa", "clipiqa"):
                r[f"{tag}_{mk}"] = _mval(metrics, aid, sid, mk)
        rows_pnr.append(r)
    _save_csv(tdir / "02_paired_nr_summary.csv", rows_pnr)

    md_pnr = [
        "# Paired Test No-Reference (NR) Benchmark (All 6 NR-IQA Metrics)",
        "",
    ]
    for sid in paired_splits:
        tag = SPLITS[sid]["label"]
        md_pnr += [
            f"## {tag}",
            "",
            "| Model | Cat. | FADE ↓ | NIQE ↓ | BRISQUE ↓ | MUSIQ ↑ | MANIQA ↑ | CLIP-IQA ↑ | dL1 | DCP-Drop ↑ | Sky Δ(B-R) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for aid in ALL_ARM_IDS:
            arm = ARMS_BY_ID[aid]
            md_pnr.append(
                f"| {arm['short']} | {arm['category']} "
                f"| {_fmt(_mval(metrics,aid,sid,'fade'),3)} "
                f"| {_fmt(_mval(metrics,aid,sid,'niqe'),3)} "
                f"| {_fmt(_mval(metrics,aid,sid,'brisque'),2)} "
                f"| {_fmt(_mval(metrics,aid,sid,'musiq'),2)} "
                f"| {_fmt(_mval(metrics,aid,sid,'maniqa'),4)} "
                f"| {_fmt(_mval(metrics,aid,sid,'clipiqa'),4)} "
                f"| {_fmt(_mval(metrics,aid,sid,'dL1_vs_hazy'),4)} "
                f"| {_fmt(_mval(metrics,aid,sid,'dcp_drop'),4)} "
                f"| {_fmt(_mval(metrics,aid,sid,'sky_b_minus_r_delta'),4)} |"
            )
        md_pnr.append("")
    (tdir / "02_paired_nr_summary.md").write_text("\n".join(md_pnr) + "\n", encoding="utf-8")

    # 3. Real-test NR + Physical summary
    real_splits = ["OWH_real-test", "MaritimeHaze_real_test"]
    rows_real = []
    for aid in ALL_ARM_IDS:
        arm = ARMS_BY_ID[aid]
        r = {"Arm": aid, "Model": arm["short"], "Category": arm["category"], "Checkpoint": arm["ckpt_label"]}
        for sid in real_splits:
            tag = SPLITS[sid]["short"]
            for mk in (
                "fade", "niqe", "brisque", "musiq", "maniqa", "clipiqa",
                "dL1_vs_hazy", "dcp_drop", "dY_mean", "sky_b_minus_r_delta",
                "dark_clip_pct", "bright_clip_pct", "smooth_hf",
            ):
                r[f"{tag}_{mk}"] = _mval(metrics, aid, sid, mk)
        rows_real.append(r)
    _save_csv(tdir / "03_real_nr_summary.csv", rows_real)

    md_real = ["# Real-World Unpaired Test No-Reference & Physical Diagnostics", ""]
    for sid in real_splits:
        md_real += [
            f"## {SPLITS[sid]['label']} (N={SPLITS[sid]['expected_n']})",
            "",
            "| Model | Cat. | FADE ↓ | NIQE ↓ | BRISQUE ↓ | MUSIQ ↑ | MANIQA ↑ | CLIP-IQA ↑ | dL1 | DCP-Drop | dY | Sky Δ(B-R) | Dark% | SmoothHF |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for aid in ALL_ARM_IDS:
            arm = ARMS_BY_ID[aid]
            md_real.append(
                f"| {arm['short']} | {arm['category']} "
                f"| {_fmt(_mval(metrics,aid,sid,'fade'),3)} "
                f"| {_fmt(_mval(metrics,aid,sid,'niqe'),3)} "
                f"| {_fmt(_mval(metrics,aid,sid,'brisque'),2)} "
                f"| {_fmt(_mval(metrics,aid,sid,'musiq'),2)} "
                f"| {_fmt(_mval(metrics,aid,sid,'maniqa'),4)} "
                f"| {_fmt(_mval(metrics,aid,sid,'clipiqa'),4)} "
                f"| {_fmt(_mval(metrics,aid,sid,'dL1_vs_hazy'),4)} "
                f"| {_fmt(_mval(metrics,aid,sid,'dcp_drop'),4)} "
                f"| {_fmt(_mval(metrics,aid,sid,'dY_mean'),4)} "
                f"| {_fmt(_mval(metrics,aid,sid,'sky_b_minus_r_delta'),4)} "
                f"| {_fmt(_mval(metrics,aid,sid,'dark_clip_pct'),2)} "
                f"| {_fmt(_mval(metrics,aid,sid,'smooth_hf'),2)} |"
            )
        for rk, rlabel in [("015e", "Ref: 015e (OWH-Trained)"), ("019b", "Ref: 019b (MH-Trained)")]:
            if rk in ref and sid in ref[rk]:
                rm = ref[rk][sid]
                md_real.append(
                    f"| *{rlabel}* | *In-Domain* "
                    f"| *{_fmt(rm.get('fade'),3)}* | *{_fmt(rm.get('niqe'),3)}* | *{_fmt(rm.get('brisque'),2)}* "
                    f"| *{_fmt(rm.get('musiq'),2)}* | *{_fmt(rm.get('maniqa'),4)}* | *{_fmt(rm.get('clipiqa'),4)}* "
                    f"| *{_fmt(rm.get('dL1_vs_hazy'),4)}* | *{_fmt(rm.get('dcp_drop'),4)}* | *{_fmt(rm.get('dY_mean'),4)}* "
                    f"| *{_fmt(rm.get('sky_b_minus_r_delta'),4)}* | *{_fmt(rm.get('dark_clip_pct'),2)}* | *{_fmt(rm.get('smooth_hf'),2)}* |"
                )
        md_real.append("")
    (tdir / "03_real_nr_summary.md").write_text("\n".join(md_real) + "\n", encoding="utf-8")

    # 4. MaritimeHaze per-regime breakdown
    regimes = ["near_clear_guard", "light_mist", "moderate_seafog", "dense_seafog"]
    rows_reg = []
    md_reg = [
        "# MaritimeHaze Paired Test Per-Regime Breakdown (N=1,600)",
        "",
        "| Model | Cat. | near_clear (46) PSNR/SSIM | light_mist (415) PSNR/SSIM | moderate (777) PSNR/SSIM | dense_seafog (362) PSNR/SSIM | Overall PSNR/SSIM |",
        "| --- | --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for aid in ALL_ARM_IDS:
        arm = ARMS_BY_ID[aid]
        pr = metrics.get(aid, {}).get("MaritimeHaze_test", {}).get("per_regime", {})
        row = {"Arm": aid, "Model": arm["short"], "Category": arm["category"]}
        parts = []
        for reg in regimes:
            rm = pr.get(reg, {}).get("means", {})
            p, s = rm.get("psnr", float("nan")), rm.get("ssim", float("nan"))
            row[f"{reg}_psnr"] = p
            row[f"{reg}_ssim"] = s
            parts.append(f"{_fmt(p,2)} / {_fmt(s,4)}")
        op = _mval(metrics, aid, "MaritimeHaze_test", "psnr")
        os_ = _mval(metrics, aid, "MaritimeHaze_test", "ssim")
        row["overall_psnr"] = op
        row["overall_ssim"] = os_
        rows_reg.append(row)
        md_reg.append(f"| {arm['short']} | {arm['category']} | " + " | ".join(parts) + f" | **{_fmt(op,2)} / {_fmt(os_,4)}** |")
    _save_csv(tdir / "04_maritimehaze_per_regime.csv", rows_reg)
    (tdir / "04_maritimehaze_per_regime.md").write_text("\n".join(md_reg) + "\n", encoding="utf-8")

    # 5. Efficiency profile
    rows_eff = []
    md_eff = [
        "# Runtime, VRAM, and Parameter Efficiency Profile (RTX 3090 24GB)",
        "",
        "| Model | Year/Venue | Precision | Params (M) | OWH-Mod ms/img | MH-Test ms/img | MH-Real ms/img | Peak VRAM (MB) | Tiled Imgs (all 6 splits) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mid in MODEL_IDS:
        arm = ARMS_BY_ID[mid]
        im_all = infer_meta.get(mid, {})
        params = next((v.get("params_m", float("nan")) for v in im_all.values() if "params_m" in v), float("nan"))
        peak_v = max((v.get("peak_vram_mb", 0.0) for v in im_all.values()), default=0.0)
        tot_tile = sum(v.get("n_tiled", 0) for v in im_all.values())
        ms_owh = im_all.get("OWH_Moderate_test", {}).get("mean_ms", float("nan"))
        ms_mht = im_all.get("MaritimeHaze_test", {}).get("mean_ms", float("nan"))
        ms_mhr = im_all.get("MaritimeHaze_real_test", {}).get("mean_ms", float("nan"))
        rows_eff.append({
            "Model": arm["short"], "Venue": arm["venue"], "Precision": arm["precision"],
            "Params_M": params, "OWH_Mod_ms": ms_owh, "MH_Test_ms": ms_mht,
            "MH_Real_ms": ms_mhr, "Peak_VRAM_MB": peak_v, "Tiled_Imgs": tot_tile,
        })
        md_eff.append(
            f"| {arm['short']} | {arm['venue']} | `{arm['precision']}` | {_fmt(params,2)} "
            f"| {_fmt(ms_owh,1)} | {_fmt(ms_mht,1)} | {_fmt(ms_mhr,1)} | {_fmt(peak_v,0)} | {tot_tile} |"
        )
    _save_csv(tdir / "05_efficiency_profile.csv", rows_eff)
    (tdir / "05_efficiency_profile.md").write_text("\n".join(md_eff) + "\n", encoding="utf-8")

    # Master merged JSON
    master = {
        "arms": ARMS,
        "splits": SPLITS,
        "metrics": dict(metrics),
        "infer_meta": dict(infer_meta),
        "basicsr_reference": ref,
    }
    (out_root / "summary" / "benchmark_summary.json").write_text(
        json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[TABLES] Saved 5 tables + benchmark_summary.json under {out_root / 'summary'}", flush=True)


def _save_csv(path: Path, rows: list):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) and math.isfinite(v) else v) for k, v in r.items()})


def _load_per_image_csvs(out_root: Path, split_id: str):
    """Return dict[arm_id][stem] = row_dict with floats parsed."""
    data = {}
    for aid in ALL_ARM_IDS:
        cp = out_root / "metrics_csv" / f"{aid}__{split_id}.csv"
        if not cp.is_file():
            continue
        by_stem = {}
        with open(cp, "r", encoding="utf-8") as fp:
            for r in csv.DictReader(fp):
                parsed = {}
                for k, v in r.items():
                    if k in ("name", "stem", "source", "regime", "tier"):
                        parsed[k] = v
                    else:
                        try:
                            parsed[k] = float(v)
                        except Exception:
                            parsed[k] = float("nan")
                by_stem[r["stem"]] = parsed
        data[aid] = by_stem
    return data


def _select_representative_stems(per_img: dict, split_id: str, n_pick: int):
    """Select diverse, informative scenes for visual comparison plates."""
    base = per_img.get("00_Hazy_Input", {})
    if not base:
        return []
    stems = sorted(base.keys())
    if len(stems) <= n_pick:
        return [(s, "sample") for s in stems]

    paired = SPLITS[split_id]["paired"]
    chosen = []
    used = set()

    def _add(st, tag):
        if st and st not in used:
            chosen.append((st, tag))
            used.add(st)

    if paired:
        # Compute cross-model stats per stem
        stats = []
        for s in stems:
            psnrs = [per_img[m][s]["psnr"] for m in MODEL_IDS if m in per_img and s in per_img[m] and math.isfinite(per_img[m][s].get("psnr", float("nan")))]
            rw_psnr = [per_img[m][s]["psnr"] for m in MODEL_IDS if ARMS_BY_ID[m]["category"] == "Real-World" and m in per_img and s in per_img[m]]
            sy_psnr = [per_img[m][s]["psnr"] for m in MODEL_IDS if ARMS_BY_ID[m]["category"] == "Outdoor-Synth" and m in per_img and s in per_img[m]]
            skys = [abs(per_img[m][s].get("sky_b_minus_r_delta", 0.0)) for m in MODEL_IDS if m in per_img and s in per_img[m]]
            if not psnrs:
                continue
            stats.append({
                "stem": s,
                "hazy_psnr": base[s].get("psnr", 0.0),
                "hazy_fade": base[s].get("fade", 0.0),
                "mean_psnr": float(np.mean(psnrs)),
                "std_psnr": float(np.std(psnrs)),
                "rw_minus_sy": (float(np.mean(rw_psnr)) - float(np.mean(sy_psnr))) if (rw_psnr and sy_psnr) else 0.0,
                "max_sky_cast": float(np.max(skys)) if skys else 0.0,
                "regime": base[s].get("regime", ""),
                "source": base[s].get("source", ""),
            })

        if split_id == "MaritimeHaze_test":
            # Ensure coverage of regimes + diverse maritime sources
            for reg_name in ("dense_seafog", "moderate_seafog", "light_mist"):
                sub = [x for x in stats if x["regime"] == reg_name]
                if sub:
                    sub.sort(key=lambda x: -x["std_psnr"])
                    _add(sub[0]["stem"], f"{reg_name}_high_spread")
                    sub_med = sorted(sub, key=lambda x: abs(x["mean_psnr"] - np.median([y["mean_psnr"] for y in sub])))
                    _add(sub_med[0]["stem"], f"{reg_name}_median")
            # Add Real-World advantage vs Synth advantage
            stats.sort(key=lambda x: -x["rw_minus_sy"])
            _add(stats[0]["stem"], "realworld_wins")
            stats.sort(key=lambda x: x["rw_minus_sy"])
            _add(stats[0]["stem"], "synth_wins")
        else:
            stats.sort(key=lambda x: x["hazy_psnr"])
            _add(stats[0]["stem"], "heaviest_fog")
            stats.sort(key=lambda x: -x["std_psnr"])
            _add(stats[0]["stem"], "highest_model_spread")
            stats.sort(key=lambda x: -x["rw_minus_sy"])
            _add(stats[0]["stem"], "realworld_wins")
            stats.sort(key=lambda x: x["rw_minus_sy"])
            _add(stats[0]["stem"], "synth_wins")
            stats.sort(key=lambda x: -x["max_sky_cast"])
            _add(stats[0]["stem"], "sky_color_cast_stress")
            med_p = float(np.median([x["mean_psnr"] for x in stats]))
            stats.sort(key=lambda x: abs(x["mean_psnr"] - med_p))
            _add(stats[0]["stem"], "median_scene")
    else:
        # Unpaired real-world splits
        stats = []
        for s in stems:
            fades = [per_img[m][s].get("fade", float("nan")) for m in MODEL_IDS if m in per_img and s in per_img[m]]
            fades = [v for v in fades if math.isfinite(v)]
            dl1s = [per_img[m][s].get("dL1_vs_hazy", 0.0) for m in MODEL_IDS if m in per_img and s in per_img[m]]
            skys = [abs(per_img[m][s].get("sky_b_minus_r_delta", 0.0)) for m in MODEL_IDS if m in per_img and s in per_img[m]]
            stats.append({
                "stem": s,
                "hazy_fade": base[s].get("fade", 0.0),
                "fade_std": float(np.std(fades)) if fades else 0.0,
                "dl1_std": float(np.std(dl1s)) if dl1s else 0.0,
                "max_sky_cast": float(np.max(skys)) if skys else 0.0,
                "source": base[s].get("source", ""),
            })
        # High fog, median fog, high model spread, sky cast, plus diverse sources
        by_fade = sorted(stats, key=lambda x: -x["hazy_fade"])
        _add(by_fade[min(2, len(by_fade) - 1)]["stem"], "heavy_real_fog")
        _add(by_fade[len(by_fade) // 4]["stem"], "dense_moderate_fog")
        _add(by_fade[len(by_fade) // 2]["stem"], "median_real_fog")
        by_sp = sorted(stats, key=lambda x: -x["fade_std"])
        _add(by_sp[0]["stem"], "max_fade_divergence")
        by_sky = sorted(stats, key=lambda x: -x["max_sky_cast"])
        _add(by_sky[0]["stem"], "sky_cast_stress")
        # Pick distinct sources if available (MaritimeHaze_real_test has 10 sources)
        sources = sorted({x["source"] for x in stats if x["source"]})
        for src in sources:
            if len(chosen) >= n_pick:
                break
            sub = [x for x in stats if x["source"] == src and x["stem"] not in used]
            if sub:
                sub.sort(key=lambda x: -x["hazy_fade"])
                _add(sub[len(sub) // 3]["stem"], f"src_{src}")

    # Fill remainder evenly if still short
    idx_step = max(1, len(stems) // max(1, n_pick))
    for i in range(0, len(stems), idx_step):
        if len(chosen) >= n_pick:
            break
        _add(stems[i], f"sample_{i}")
    return chosen[:n_pick]


def _fit_tile(rgb_u8: np.ndarray, tw: int, th: int) -> np.ndarray:
    """Letterbox-fit or aspect-preserving resize to (tw, th)."""
    h, w = rgb_u8.shape[:2]
    sc = min(tw / float(w), th / float(h))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    resized = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    canvas = np.full((th, tw, 3), 24, dtype=np.uint8)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def render_comparison_plate(
    split_id: str,
    item: dict,
    tag: str,
    per_img: dict,
    out_root: Path,
    save_path: Path,
):
    """Render a crisp 3x4 grid: [Hazy Input, 10 Models, GT / Summary Card]."""
    paired = SPLITS[split_id]["paired"]
    tw, th = 480, 320
    hdr_h = 46
    pad = 10
    top_banner_h = 54
    cols, rows = 4, 3

    W = cols * tw + (cols + 1) * pad
    H = top_banner_h + rows * (th + hdr_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (18, 22, 29))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(22)
    f_hdr = _load_font(15)
    f_sub = _load_font_regular(13)
    f_card = _load_font_regular(13)

    stem = item["stem"]
    title = f"DehazeBench Zero-Shot | {SPLITS[split_id]['label']} | {item['name']}  [{tag}]"
    if item.get("regime") and item["regime"] != split_id:
        title += f"  (regime={item['regime']}, src={item['source']})"
    draw.rectangle([0, 0, W, top_banner_h], fill=(15, 23, 42))
    draw.text((16, 14), title, fill=(241, 245, 249), font=f_title)

    # Order of 12 tiles: Hazy + 10 models + (GT or Metric Ranking Card)
    tiles = [("00_Hazy_Input", "Hazy Input", "Baseline", item["lq_path"])]
    for mid in MODEL_IDS:
        arm = ARMS_BY_ID[mid]
        p = str(pred_img_path(mid, split_id, stem, out_root))
        tiles.append((mid, f"{arm['short']} [{arm['ckpt_label']}]", arm["category"], p))
    if paired:
        tiles.append(("__GT__", "Ground Truth (Clear)", "GT", item["gt_path"]))
    else:
        tiles.append(("__CARD__", "Scene NR-IQA Ranking", "GT", None))

    for idx, (aid, label, cat, img_p) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tw + pad)
        y0 = top_banner_h + pad + r * (th + hdr_h + pad)

        # Header bar
        bg = CAT_BG_RGB.get(cat, (55, 65, 81))
        draw.rectangle([x0, y0, x0 + tw, y0 + hdr_h], fill=bg)
        draw.text((x0 + 8, y0 + 5), label[:52], fill=(255, 255, 255), font=f_hdr)

        # Sub-line metrics
        rec = per_img.get(aid, {}).get(stem, {}) if aid in per_img else {}
        if aid == "__GT__":
            sub = "Reference Clear Image"
        elif aid == "__CARD__":
            sub = "Best / Worst Across 10 Pretrained Models"
        elif paired and rec:
            sub = (
                f"PSNR {_fmt(rec.get('psnr'),2)} | SSIM {_fmt(rec.get('ssim'),3)} | "
                f"LPIPS {_fmt(rec.get('lpips'),3)} | dE {_fmt(rec.get('ciede2000'),1)} | FADE {_fmt(rec.get('fade'),2)}"
            )
        elif rec:
            sub = (
                f"FADE {_fmt(rec.get('fade'),2)} | NIQE {_fmt(rec.get('niqe'),2)} | "
                f"MUSIQ {_fmt(rec.get('musiq'),1)} | MANIQA {_fmt(rec.get('maniqa'),3)} | CLIP {_fmt(rec.get('clipiqa'),3)}"
            )
        else:
            sub = ""
        draw.text((x0 + 8, y0 + 25), sub, fill=(226, 232, 240), font=f_sub)

        if aid == "__CARD__":
            draw.rectangle([x0, y0 + hdr_h, x0 + tw, y0 + hdr_h + th], fill=(30, 41, 59))
            # Rank models on this image by FADE and MUSIQ
            yy = y0 + hdr_h + 12
            draw.text((x0 + 12, yy), "Per-Image Quick Audit:", fill=(250, 204, 21), font=f_hdr)
            yy += 26
            scored = []
            for mid in MODEL_IDS:
                mr = per_img.get(mid, {}).get(stem, {})
                if mr:
                    scored.append((mid, mr))
            by_fade = sorted(scored, key=lambda x: x[1].get("fade", 999.0))
            by_mus = sorted(scored, key=lambda x: -x[1].get("musiq", -999.0))
            by_niqe = sorted(scored, key=lambda x: x[1].get("niqe", 999.0))
            lines = [
                f"Hazy FADE={_fmt(per_img.get('00_Hazy_Input',{}).get(stem,{}).get('fade'),2)}, "
                f"NIQE={_fmt(per_img.get('00_Hazy_Input',{}).get(stem,{}).get('niqe'),2)}, "
                f"MUSIQ={_fmt(per_img.get('00_Hazy_Input',{}).get(stem,{}).get('musiq'),1)}",
                "",
                "Lowest FADE (Strongest Dehaze):",
                *[f"  {i+1}. {ARMS_BY_ID[m]['short']:<18} FADE={_fmt(r.get('fade'),2)} dL1={_fmt(r.get('dL1_vs_hazy'),3)}" for i, (m, r) in enumerate(by_fade[:3])],
                "",
                "Highest MUSIQ (Best Perceived Quality):",
                *[f"  {i+1}. {ARMS_BY_ID[m]['short']:<18} MUSIQ={_fmt(r.get('musiq'),1)} NIQE={_fmt(r.get('niqe'),2)}" for i, (m, r) in enumerate(by_mus[:3])],
                "",
                "Lowest NIQE (Fewest Artifacts):",
                *[f"  {i+1}. {ARMS_BY_ID[m]['short']:<18} NIQE={_fmt(r.get('niqe'),2)} SkyΔ={_fmt(r.get('sky_b_minus_r_delta'),3)}" for i, (m, r) in enumerate(by_niqe[:2])],
            ]
            for ln in lines:
                draw.text((x0 + 12, yy), ln, fill=(226, 232, 240), font=f_card)
                yy += 18
        else:
            bgr = cv2.imread(img_p, cv2.IMREAD_COLOR) if img_p and os.path.isfile(img_p) else None
            if bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                tile_np = _fit_tile(rgb, tw, th)
                canvas.paste(Image.fromarray(tile_np), (x0, y0 + hdr_h))
            else:
                draw.rectangle([x0, y0 + hdr_h, x0 + tw, y0 + hdr_h + th], fill=(50, 20, 20))
                draw.text((x0 + 20, y0 + hdr_h + th // 2), "MISSING IMAGE", fill=(255, 100, 100), font=f_hdr)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(save_path), quality=95)


def render_zoom_audit_plate(split_id: str, item: dict, per_img: dict, out_root: Path, save_path: Path):
    """Render center/high-gradient detail 2.5x zoom strip comparing Hazy + 10 models (+ GT)."""
    bgr_lq = cv2.imread(item["lq_path"], cv2.IMREAD_COLOR)
    if bgr_lq is None:
        return
    h, w = bgr_lq.shape[:2]
    # Find patch with strong edge structure (likely ship/coast/horizon) using Sobel energy
    gray = cv2.cvtColor(bgr_lq, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    cw, ch = max(160, min(w // 3, 360)), max(120, min(h // 3, 240))
    # Search middle vertical band (avoid pure sky border)
    best_score, bx, by = -1.0, (w - cw) // 2, (h - ch) // 2
    for y in range(int(h * 0.2), max(int(h * 0.2) + 1, h - ch - int(h * 0.1)), max(16, ch // 4)):
        for x in range(int(w * 0.1), max(int(w * 0.1) + 1, w - cw - int(w * 0.1)), max(16, cw // 4)):
            sc = float(mag[y:y + ch, x:x + cw].mean())
            if sc > best_score:
                best_score, bx, by = sc, x, y

    paired = SPLITS[split_id]["paired"]
    tw, th = 360, 240
    hdr_h = 36
    pad = 8
    cols = 6
    rows = 2
    W = cols * tw + (cols + 1) * pad
    H = 48 + rows * (th + hdr_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (18, 22, 29))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_hdr = _load_font(14)

    draw.rectangle([0, 0, W, 48], fill=(15, 23, 42))
    draw.text(
        (14, 12),
        f"Detail Zoom Audit ({cw}x{ch} @ ({bx},{by})) | {SPLITS[split_id]['label']} | {item['name']}",
        fill=(241, 245, 249),
        font=f_title,
    )

    stem = item["stem"]
    entries = [("00_Hazy_Input", "Hazy Input", "Baseline", item["lq_path"])]
    for mid in MODEL_IDS:
        arm = ARMS_BY_ID[mid]
        entries.append((mid, arm["short"], arm["category"], str(pred_img_path(mid, split_id, stem, out_root))))
    if paired:
        entries.append(("__GT__", "Ground Truth", "GT", item["gt_path"]))
    else:
        # Full-frame with red ROI box as 12th tile
        entries.append(("__ROI__", "Full Frame + ROI Box", "GT", item["lq_path"]))

    for idx, (aid, lbl, cat, p) in enumerate(entries):
        r, c = idx // cols, idx % cols
        x0 = pad + c * (tw + pad)
        y0 = 48 + pad + r * (th + hdr_h + pad)
        draw.rectangle([x0, y0, x0 + tw, y0 + hdr_h], fill=CAT_BG_RGB.get(cat, (55, 65, 81)))
        draw.text((x0 + 8, y0 + 9), lbl, fill=(255, 255, 255), font=f_hdr)
        bgr = cv2.imread(p, cv2.IMREAD_COLOR) if p and os.path.isfile(p) else None
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if aid == "__ROI__":
                vis = rgb.copy()
                cv2.rectangle(vis, (bx, by), (bx + cw, by + ch), (239, 68, 68), max(3, w // 250))
                tile = _fit_tile(vis, tw, th)
            else:
                crop = rgb[by:by + ch, bx:bx + cw]
                tile = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_CUBIC)
            canvas.paste(Image.fromarray(tile), (x0, y0 + hdr_h))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(save_path), quality=95)


def build_all_plates(out_root: Path):
    plates_root = out_root / "visuals" / "plates"
    plates_root.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for sid in SPLIT_ORDER:
        items_by_stem = {it["stem"]: it for it in list_split_items(sid)}
        per_img = _load_per_image_csvs(out_root, sid)
        n_pick = 6 if SPLITS[sid]["paired"] else 8
        picks = _select_representative_stems(per_img, sid, n_pick)
        saved = []
        for idx, (st, tag) in enumerate(picks, 1):
            it = items_by_stem.get(st)
            if not it:
                continue
            sp = plates_root / sid / f"{idx:02d}_{tag}__{st}.png"
            render_comparison_plate(sid, it, tag, per_img, out_root, sp)
            saved.append(str(sp))
            if idx <= 2:
                zp = plates_root / sid / f"{idx:02d}_zoom_{tag}__{st}.png"
                render_zoom_audit_plate(sid, it, per_img, out_root, zp)
        manifest[sid] = saved
        print(f"[PLATES] {sid}: generated {len(saved)} full plates + {min(2, len(saved))} zoom audits", flush=True)
    (plates_root / "plates_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build_charts(metrics, infer_meta, ref, out_root: Path):
    cdir = out_root / "visuals" / "charts"
    cdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    })

    arm_labels = [ARMS_BY_ID[a]["short"] for a in ALL_ARM_IDS]
    arm_colors = [CAT_COLORS[ARMS_BY_ID[a]["category"]] for a in ALL_ARM_IDS]
    x = np.arange(len(ALL_ARM_IDS))

    # Chart 1: Paired FR overview (2x2: PSNR, SSIM, LPIPS, CIEDE2000)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    paired_defs = [
        ("OWH_Mist_test", "OWH-Mist", "#60a5fa"),
        ("OWH_Moderate_test", "OWH-Mod", "#2563eb"),
        ("OWH_Dense_test", "OWH-Dense", "#1e3a8a"),
        ("MaritimeHaze_test", "MH-Test(1600)", "#0d9488"),
    ]
    w = 0.20
    for ax, (mk, title, better) in zip(
        axes.flat,
        [
            ("psnr", "PSNR (dB) ↑", "high"),
            ("ssim", "SSIM ↑", "high"),
            ("lpips", "LPIPS (VGG) ↓", "low"),
            ("ciede2000", "CIEDE2000 (ΔE00) ↓", "low"),
        ],
    ):
        for i, (sid, slbl, col) in enumerate(paired_defs):
            vals = [_mval(metrics, a, sid, mk) for a in ALL_ARM_IDS]
            ax.bar(x + (i - 1.5) * w, vals, width=w, label=slbl, color=col, alpha=0.9)
        if mk in ("psnr", "ssim") and "019b" in ref and "MaritimeHaze_test" in ref["019b"]:
            rv = ref["019b"]["MaritimeHaze_test"].get(mk)
            if rv:
                rlbl = f"019b MH-Trained Ref ({rv:.2f})" if mk == "psnr" else f"019b MH-Trained Ref ({rv:.4f})"
                ax.axhline(rv, color="#dc2626", ls="--", lw=1.4, label=rlbl)
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(arm_labels, rotation=30, ha="right", fontsize=8)
        ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("DehazeBench Zero-Shot Full-Reference (FR) Performance on OWH & MaritimeHaze Paired Tests", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(cdir / "01_paired_fr_overview.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Real-world NR-IQA overview (2x3: FADE, NIQE, BRISQUE, MUSIQ, MANIQA, CLIPIQA)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    w2 = 0.36
    for ax, (mk, title) in zip(
        axes.flat,
        [
            ("fade", "FADE (Fog Density) ↓"),
            ("niqe", "NIQE (Naturalness) ↓"),
            ("brisque", "BRISQUE (Distortion) ↓"),
            ("musiq", "MUSIQ (Multi-Scale) ↑"),
            ("maniqa", "MANIQA (Perceptual) ↑"),
            ("clipiqa", "CLIP-IQA (Semantic) ↑"),
        ],
    ):
        v_owh = [_mval(metrics, a, "OWH_real-test", mk) for a in ALL_ARM_IDS]
        v_mh = [_mval(metrics, a, "MaritimeHaze_real_test", mk) for a in ALL_ARM_IDS]
        ax.bar(x - w2 / 2, v_owh, width=w2, label="OWH real-test (500)", color="#f59e0b", alpha=0.9)
        ax.bar(x + w2 / 2, v_mh, width=w2, label="MH real_test (2000)", color="#0d9488", alpha=0.9)
        if math.isfinite(v_owh[0]):
            ax.axhline(v_owh[0], color="#b45309", ls=":", lw=1.1, alpha=0.8)
        if math.isfinite(v_mh[0]):
            ax.axhline(v_mh[0], color="#115e59", ls=":", lw=1.1, alpha=0.8)
        if "019b" in ref and "MaritimeHaze_real_test" in ref["019b"]:
            rv = ref["019b"]["MaritimeHaze_real_test"].get(mk)
            if rv is not None and math.isfinite(rv):
                ax.axhline(rv, color="#dc2626", ls="--", lw=1.3, label=f"019b MH-Real Ref ({rv:.3f})")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(arm_labels, rotation=32, ha="right", fontsize=8)
        ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("DehazeBench Zero-Shot No-Reference (NR-IQA) Performance on Real Maritime Fog (OWH & MaritimeHaze)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(cdir / "02_real_nr_overview.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Haze density degradation curves (OWH Mist->Mod->Dense & MH 4 regimes)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    owh_s = ["OWH_Mist_test", "OWH_Moderate_test", "OWH_Dense_test"]
    owh_x = [0, 1, 2]
    cmap = plt.cm.tab10(np.linspace(0, 1, len(MODEL_IDS)))
    # Hazy baseline dashed
    axes[0].plot(owh_x, [_mval(metrics, "00_Hazy_Input", s, "psnr") for s in owh_s], "k--o", lw=2.0, label="Hazy Input")
    for idx_m, mid in enumerate(MODEL_IDS):
        ls = "-" if ARMS_BY_ID[mid]["category"] == "Real-World" else "-."
        mk_sym = "s" if ARMS_BY_ID[mid]["category"] == "Real-World" else "^"
        axes[0].plot(owh_x, [_mval(metrics, mid, s, "psnr") for s in owh_s], ls=ls, marker=mk_sym, color=cmap[idx_m], lw=1.8, label=ARMS_BY_ID[mid]["short"])
    axes[0].set_xticks(owh_x)
    axes[0].set_xticklabels(["OWH Mist (892)", "OWH Moderate (914)", "OWH Dense (905)"])
    axes[0].set_ylabel("PSNR (dB) ↑")
    axes[0].set_title("OWH Haze Density Degradation Curve", fontweight="bold")
    axes[0].legend(fontsize=7.5, ncol=2, loc="best")

    regs = ["near_clear_guard", "light_mist", "moderate_seafog", "dense_seafog"]
    rx = [0, 1, 2, 3]
    def _reg_psnr(aid):
        pr = metrics.get(aid, {}).get("MaritimeHaze_test", {}).get("per_regime", {})
        return [pr.get(r, {}).get("means", {}).get("psnr", float("nan")) for r in regs]
    axes[1].plot(rx, _reg_psnr("00_Hazy_Input"), "k--o", lw=2.0, label="Hazy Input")
    for idx_m, mid in enumerate(MODEL_IDS):
        ls = "-" if ARMS_BY_ID[mid]["category"] == "Real-World" else "-."
        mk_sym = "s" if ARMS_BY_ID[mid]["category"] == "Real-World" else "^"
        axes[1].plot(rx, _reg_psnr(mid), ls=ls, marker=mk_sym, color=cmap[idx_m], lw=1.8, label=ARMS_BY_ID[mid]["short"])
    axes[1].set_xticks(rx)
    axes[1].set_xticklabels(["near_clear (46)", "light_mist (415)", "moderate (777)", "dense (362)"])
    axes[1].set_ylabel("PSNR (dB) ↑")
    axes[1].set_title("MaritimeHaze Fog Regime Degradation Curve", fontweight="bold")
    axes[1].legend(fontsize=7.5, ncol=2, loc="best")
    fig.suptitle("Sensitivity to Fog Density: Real-World (solid) vs Outdoor-Synthetic (dash-dot) Pretrained Models", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(cdir / "03_fog_density_degradation.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 4: Trade-offs & Artifact Diagnostics (2x2 scatter)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    # 4a: MH-Real FADE vs NIQE
    for aid in ALL_ARM_IDS:
        arm = ARMS_BY_ID[aid]
        f_v = _mval(metrics, aid, "MaritimeHaze_real_test", "fade")
        n_v = _mval(metrics, aid, "MaritimeHaze_real_test", "niqe")
        if math.isfinite(f_v) and math.isfinite(n_v):
            axes[0, 0].scatter(f_v, n_v, s=90, color=CAT_COLORS[arm["category"]], edgecolor="black", zorder=3)
            axes[0, 0].annotate(arm["short"], (f_v, n_v), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    axes[0, 0].set_xlabel("FADE ↓ (Lower = Stronger Dehazing)")
    axes[0, 0].set_ylabel("NIQE ↓ (Lower = Fewer Artifacts)")
    axes[0, 0].set_title("MaritimeHaze Real-Test: Dehazing vs Naturalness Frontier (Bottom-Left Best)", fontweight="bold")

    # 4b: MH-Real DCP-Drop vs Sky Color Cast
    for aid in MODEL_IDS:
        arm = ARMS_BY_ID[aid]
        dcp = _mval(metrics, aid, "MaritimeHaze_real_test", "dcp_drop")
        sky = _mval(metrics, aid, "MaritimeHaze_real_test", "sky_b_minus_r_delta")
        if math.isfinite(dcp) and math.isfinite(sky):
            axes[0, 1].scatter(dcp, sky, s=90, color=CAT_COLORS[arm["category"]], edgecolor="black", zorder=3)
            axes[0, 1].annotate(arm["short"], (dcp, sky), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    axes[0, 1].axhline(0, color="gray", ls="--", lw=1)
    axes[0, 1].axvline(0, color="gray", ls="--", lw=1)
    axes[0, 1].set_xlabel("Dark Channel Drop (dcp_drop ↑ = More Veil Removed)")
    axes[0, 1].set_ylabel("Sky Δ(B-R) (0 = Neutral, >0 Blue Cast, <0 Amber Cast)")
    axes[0, 1].set_title("MaritimeHaze Real-Test: Veil Removal vs Sky Chromatic Shift", fontweight="bold")

    # 4c: MH-Test PSNR vs MH-Real MUSIQ (Synthetic-to-Real transfer gap)
    for aid in ALL_ARM_IDS:
        arm = ARMS_BY_ID[aid]
        p_v = _mval(metrics, aid, "MaritimeHaze_test", "psnr")
        m_v = _mval(metrics, aid, "MaritimeHaze_real_test", "musiq")
        if math.isfinite(p_v) and math.isfinite(m_v):
            axes[1, 0].scatter(p_v, m_v, s=90, color=CAT_COLORS[arm["category"]], edgecolor="black", zorder=3)
            axes[1, 0].annotate(arm["short"], (p_v, m_v), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    axes[1, 0].set_xlabel("MaritimeHaze Paired Test PSNR (dB) ↑")
    axes[1, 0].set_ylabel("MaritimeHaze Real-Test MUSIQ ↑")
    axes[1, 0].set_title("Paired Fidelity vs Real-World Perceptual Quality", fontweight="bold")

    # 4d: Efficiency Pareto: MH-Test Latency (ms) vs OWH-Macro PSNR
    for mid in MODEL_IDS:
        arm = ARMS_BY_ID[mid]
        ms = infer_meta.get(mid, {}).get("MaritimeHaze_test", {}).get("mean_ms", float("nan"))
        owh_p = np.nanmean([_mval(metrics, mid, s, "psnr") for s in owh_s])
        params = infer_meta.get(mid, {}).get("MaritimeHaze_test", {}).get("params_m", 5.0)
        if math.isfinite(ms) and math.isfinite(owh_p):
            axes[1, 1].scatter(ms, owh_p, s=max(40, params * 16), color=CAT_COLORS[arm["category"]], edgecolor="black", alpha=0.85, zorder=3)
            axes[1, 1].annotate(f"{arm['short']} ({params:.1f}M)", (ms, owh_p), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_xlabel("MaritimeHaze-Test Mean Inference Latency (ms/img, log scale) ↓")
    axes[1, 1].set_ylabel("OWH 3-Split Macro PSNR (dB) ↑")
    axes[1, 1].set_title("Accuracy vs Latency Pareto (Bubble Size = Params)", fontweight="bold")

    fig.suptitle("DehazeBench Zero-Shot Analytical Diagnostics (Teal=Real-World, Blue=Outdoor-Synth, Gray=Baseline)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(cdir / "04_tradeoff_and_artifacts.png", bbox_inches="tight")
    plt.close(fig)

    # Chart 5: Normalized All-Metric Heatmap across 11 arms
    cols_spec = [
        ("OWH-Mist\nPSNR↑", lambda a: _mval(metrics, a, "OWH_Mist_test", "psnr"), True),
        ("OWH-Mod\nPSNR↑", lambda a: _mval(metrics, a, "OWH_Moderate_test", "psnr"), True),
        ("OWH-Dense\nPSNR↑", lambda a: _mval(metrics, a, "OWH_Dense_test", "psnr"), True),
        ("MH-Test\nPSNR↑", lambda a: _mval(metrics, a, "MaritimeHaze_test", "psnr"), True),
        ("MH-Test\nSSIM↑", lambda a: _mval(metrics, a, "MaritimeHaze_test", "ssim"), True),
        ("MH-Test\nLPIPS↓", lambda a: _mval(metrics, a, "MaritimeHaze_test", "lpips"), False),
        ("MH-Test\nΔE00↓", lambda a: _mval(metrics, a, "MaritimeHaze_test", "ciede2000"), False),
        ("OWH-Real\nFADE↓", lambda a: _mval(metrics, a, "OWH_real-test", "fade"), False),
        ("OWH-Real\nNIQE↓", lambda a: _mval(metrics, a, "OWH_real-test", "niqe"), False),
        ("OWH-Real\nMUSIQ↑", lambda a: _mval(metrics, a, "OWH_real-test", "musiq"), True),
        ("OWH-Real\nMANIQA↑", lambda a: _mval(metrics, a, "OWH_real-test", "maniqa"), True),
        ("MH-Real\nFADE↓", lambda a: _mval(metrics, a, "MaritimeHaze_real_test", "fade"), False),
        ("MH-Real\nNIQE↓", lambda a: _mval(metrics, a, "MaritimeHaze_real_test", "niqe"), False),
        ("MH-Real\nBRISQ↓", lambda a: _mval(metrics, a, "MaritimeHaze_real_test", "brisque"), False),
        ("MH-Real\nMUSIQ↑", lambda a: _mval(metrics, a, "MaritimeHaze_real_test", "musiq"), True),
        ("MH-Real\nMANIQA↑", lambda a: _mval(metrics, a, "MaritimeHaze_real_test", "maniqa"), True),
        ("MH-Real\nCLIP↑", lambda a: _mval(metrics, a, "MaritimeHaze_real_test", "clipiqa"), True),
    ]
    raw_mat = np.zeros((len(ALL_ARM_IDS), len(cols_spec)), dtype=np.float64)
    norm_mat = np.zeros_like(raw_mat)
    for j, (_, fn, higher_better) in enumerate(cols_spec):
        col_v = np.array([fn(a) for a in ALL_ARM_IDS], dtype=np.float64)
        raw_mat[:, j] = col_v
        fin = col_v[np.isfinite(col_v)]
        if len(fin) > 1 and (fin.max() - fin.min()) > 1e-12:
            lo, hi = fin.min(), fin.max()
            norm_mat[:, j] = (col_v - lo) / (hi - lo) if higher_better else (hi - col_v) / (hi - lo)
        else:
            norm_mat[:, j] = 0.5

    fig, ax = plt.subplots(figsize=(18, 7.5))
    im = ax.imshow(norm_mat, cmap="RdYlGn", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(ALL_ARM_IDS)))
    ax.set_yticklabels([f"{ARMS_BY_ID[a]['short']} [{ARMS_BY_ID[a]['category'][:4]}]" for a in ALL_ARM_IDS], fontsize=9)
    ax.set_xticks(range(len(cols_spec)))
    ax.set_xticklabels([c[0] for c in cols_spec], fontsize=8)
    for i in range(raw_mat.shape[0]):
        for j in range(raw_mat.shape[1]):
            v = raw_mat[i, j]
            txt = "—" if not math.isfinite(v) else (f"{v:.3f}" if abs(v) < 1.0 else f"{v:.2f}")
            tcol = "white" if (norm_mat[i, j] < 0.22 or norm_mat[i, j] > 0.88) else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.2, color=tcol, fontweight="bold" if norm_mat[i, j] > 0.85 else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("Column-Normalized Score (Green = Better, Red = Worse)")
    ax.set_title("DehazeBench Zero-Shot Comprehensive Matrix (All 11 Arms × FR & NR Metrics Across 6 Splits)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(cdir / "05_full_metric_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[CHARTS] Saved 5 summary charts under {cdir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    args = ap.parse_args()
    out_root = Path(args.out_root)
    metrics, infer_meta = load_all_results(out_root)
    ref = load_basicsr_reference()
    write_tables(metrics, infer_meta, ref, out_root)
    build_all_plates(out_root)
    build_charts(metrics, infer_meta, ref, out_root)
    print("[VISUALS & REPORT COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
