#!/usr/bin/env python3
"""Aggregate extended modern NR-IQA + Distribution Realism (FID/KID/FID-DINOv2) JSONs into EXTENDED_TABLES.md."""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = REPO_ROOT / "benchmark_results" / "extended_nr"
REF_DIR = REPO_ROOT / "benchmark_results" / "reference"
OUT_MD = REPO_ROOT / "benchmark_results" / "EXTENDED_TABLES.md"


def _load_all() -> Dict[tuple, dict]:
    db = {}
    for p in sorted(EXT_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        db[(d["track"], d["arm"], d["split"])] = d["means"]
    return db


def _load_trad(track: str, arm: str, split: str) -> dict:
    if track == "reference":
        p = REF_DIR / f"{arm}__{split}.json"
    else:
        p = REPO_ROOT / "benchmark_results" / track / f"{arm}__{split}.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8")).get("means", {})
    return {}


def _fmt(v: Optional[float], fmt: str) -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
        if fv != fv:
            return "—"
        return fmt.format(fv)
    except Exception:
        return "—"


def _build_section(title: str, split: str, entries: List[tuple], db: Dict[tuple, dict], include_owh_fid: bool = False) -> List[str]:
    lines = [f"### {title}", ""]
    cols = [
        ("FID(M)↓", "fid_mhv2", "{:.2f}"),
        ("KID(M)↓", "kid_mhv2", "{:.2f}"),
        ("FID-DINO(M)↓", "fid_dinov2_mhv2", "{:.1f}"),
        ("KID-DINO(M)↓", "kid_dinov2_mhv2", "{:.2f}"),
    ]
    if include_owh_fid:
        cols += [
            ("FID(O)↓", "fid_owh", "{:.2f}"),
            ("FID-DINO(O)↓", "fid_dinov2_owh", "{:.1f}"),
        ]
    cols += [
        ("LIQE↑", "liqe", "{:.3f}"),
        ("TOPIQ↑", "topiq_nr", "{:.4f}"),
        ("CLIP+↑", "clipiqa+", "{:.4f}"),
        ("QCLIP+↑", "qualiclip+", "{:.4f}"),
        ("ARNIQA↑", "arniqa", "{:.4f}"),
        ("Hyper↑", "hyperiqa", "{:.4f}"),
        ("TReS↑", "tres", "{:.2f}"),
    ]

    hdr = "| Track | Model | " + " | ".join(c[0] for c in cols) + " |"
    sep = "|---|---|" + "|".join("---:" for _ in cols) + "|"
    lines.extend([hdr, sep])

    for track, arm, sp in entries:
        m = db.get((track, arm, sp), {})
        if not m:
            continue
        vals = [_fmt(m.get(k), f) for _, k, f in cols]
        lines.append(f"| `{track}` | **{arm}** | " + " | ".join(vals) + " |")
    lines.append("")
    return lines


def main():
    db = _load_all()
    lines = [
        "# DehazeBench v2 Extended Modern NR-IQA & Distribution Realism Tables",
        "",
        "All metrics are 100% third-party and unused in training (`pyiqa 0.1.16`, `>3MP -> 2.5MP`, Clean-FID).",
        "- `(M)` = Distribution distance vs unseen `MaritimeHazeV2/synthetic/test/gt` (N=583 real clear maritime scenes).",
        "- `(O)` = Distribution distance vs `OWH/Mixed/test/clear` (N=2,711 clear OWH scenes).",
        "- `KID` = unbiased polynomial MMD × 1000 (safe for small N=133).",
        "",
    ]

    # Reference Anchors (Traditional + Modern)
    lines.append("## Reference Anchors: Real Hazy Inputs vs Unseen Real Clear Maritime GT")
    lines.append("")
    lines.append("| Anchor | Split (N) | FADE↓ | NIQE↓ | BRISQ↓ (@640) | MUSIQ↑ | MANIQA↑ | LIQE↑ | TOPIQ↑ | CLIP+↑ | QCLIP+↑ | ARNIQA↑ | Hyper↑ | TReS↑ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, sp, label in [
        ("Real_Hazy_Input", "real_test", "`real_test` (133)"),
        ("Real_Hazy_Input", "owh_real_test", "`owh_real_test` (500)"),
        ("Real_Clear_GT_MHv2", "clear_gt_mhv2", "`clear_gt_mhv2` (583)"),
    ]:
        t = _load_trad("reference", arm, sp)
        e = db.get(("reference", arm, sp), {})
        b_str = "{} ({})".format(_fmt(t.get("brisque"), "{:.2f}"), _fmt(t.get("brisque_640w"), "{:.2f}")) if t else "—"
        row = [
            f"**{arm}**", label,
            _fmt(t.get("fade"), "{:.3f}"), _fmt(t.get("niqe"), "{:.3f}"), b_str,
            _fmt(t.get("musiq"), "{:.2f}"), _fmt(t.get("maniqa"), "{:.4f}"),
            _fmt(e.get("liqe"), "{:.3f}"), _fmt(e.get("topiq_nr"), "{:.4f}"),
            _fmt(e.get("clipiqa+"), "{:.4f}"), _fmt(e.get("qualiclip+"), "{:.4f}"),
            _fmt(e.get("arniqa"), "{:.4f}"), _fmt(e.get("hyperiqa"), "{:.4f}"), _fmt(e.get("tres"), "{:.2f}"),
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # Discover sorted arms
    zs_arms = sorted({arm for (tr, arm, _) in db if tr == "zeroshot"})
    rt_arms = sorted({arm for (tr, arm, _) in db if tr == "retrained"})
    ours_arms = ["Ours_Base", "Ours_LoRA"]

    for split_id, sp_title, inc_owh in [
        ("real_test", "MaritimeRealHazy/test (N=133)", False),
        ("owh_real_test", "OWH/real-test (N=500)", True),
    ]:
        lines.append(f"## Track A (Zero-Shot 10/10) + Ours — {sp_title}")
        lines.append("")
        ent_a = [("reference", "Real_Hazy_Input", split_id)] + [("zeroshot", a, split_id) for a in zs_arms] + [("ours", a, split_id) for a in ours_arms] + [("reference", "Real_Clear_GT_MHv2", "clear_gt_mhv2")]
        lines.extend(_build_section(f"Track A — {sp_title}", split_id, ent_a, db, include_owh_fid=inc_owh))

        lines.append(f"## Track B (Fair Retrained 7/7) + Ours — {sp_title}")
        lines.append("")
        ent_b = [("reference", "Real_Hazy_Input", split_id)] + [("retrained", a, split_id) for a in rt_arms] + [("ours", a, split_id) for a in ours_arms] + [("reference", "Real_Clear_GT_MHv2", "clear_gt_mhv2")]
        lines.extend(_build_section(f"Track B — {sp_title}", split_id, ent_b, db, include_owh_fid=inc_owh))

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVED] {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
