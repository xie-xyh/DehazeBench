#!/usr/bin/env python3
"""Master 2-GPU orchestrator for DehazeBench zero-shot maritime evaluation.

Stages:
  - infer  : LPT-scheduled 2-GPU parallel inference across all 10 models x 6 splits (60 jobs)
             with isolated per-repo subprocesses & PYTHONPATH.
  - metrics: 2-GPU x N-workers-per-GPU persistent metric evaluation across all 11 arms x 6 splits (66 jobs).
  - visuals: Builds high-res multi-model visual comparison plates, summary charts, CSV/MD tables & JSON.
  - all    : Runs infer -> metrics -> visuals sequentially.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from queue import Empty, Queue

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import ALL_ARM_IDS, ARMS_BY_ID, MODEL_IDS, OUT_ROOT, SPLIT_ORDER, SPLITS


def run_infer_stage(gpus: list, out_root: Path, limit: int, overwrite: bool, models_filter: list, splits_filter: list):
    """Run all (model, split) inference jobs in Longest-Processing-Time-first order across GPUs."""
    jobs = []
    for mid in models_filter:
        arm = ARMS_BY_ID[mid]
        for sid in splits_filter:
            sp = SPLITS[sid]
            est_sec = arm["est_s_per_1080"] * sp["est_1080_eq"]
            jobs.append((est_sec, mid, sid))

    # LPT order: longest jobs first so multi-GPU finish times align tightly
    jobs.sort(key=lambda x: -x[0])

    q = Queue()
    for est_sec, mid, sid in jobs:
        q.put((est_sec, mid, sid))

    failures = []
    fail_lock = threading.Lock()
    log_dir = out_root / "logs" / "infer"
    log_dir.mkdir(parents=True, exist_ok=True)
    worker_script = str(SCRIPT_DIR / "infer_worker.py")
    py = sys.executable

    def gpu_loop(gpu_id: int):
        while True:
            try:
                est_sec, mid, sid = q.get_nowait()
            except Empty:
                break
            arm = ARMS_BY_ID[mid]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["PYTHONPATH"] = arm["pythonpath"]
            env["PYTHONUNBUFFERED"] = "1"

            cmd = [
                py,
                worker_script,
                "--model", mid,
                "--split", sid,
                "--out-root", str(out_root),
            ]
            if limit > 0:
                cmd += ["--limit", str(limit)]
            if overwrite:
                cmd += ["--overwrite"]

            log_path = log_dir / f"{mid}__{sid}.log"
            t0 = time.time()
            print(
                f"[STAGE-A GPU{gpu_id}] START {mid} | {sid} (est {est_sec/60:.1f}m)",
                flush=True,
            )
            with open(log_path, "w", encoding="utf-8") as lf:
                proc = subprocess.run(
                    cmd,
                    cwd=arm["cwd"],
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                )
            dt = time.time() - t0
            if proc.returncode == 0:
                print(
                    f"[STAGE-A GPU{gpu_id}] OK    {mid} | {sid} ({dt/60:.1f}m) | q_rem={q.qsize()}",
                    flush=True,
                )
            else:
                tail = ""
                try:
                    tail = " | ".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-5:])
                except Exception:
                    pass
                print(f"[STAGE-A GPU{gpu_id}] FAIL  {mid} | {sid} (rc={proc.returncode}): {tail}", flush=True)
                with fail_lock:
                    failures.append((mid, sid, proc.returncode, tail))
            q.task_done()

    t_all = time.time()
    threads = [threading.Thread(target=gpu_loop, args=(g,), daemon=True) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print(
        f"[STAGE-A COMPLETE] {len(jobs) - len(failures)}/{len(jobs)} succeeded in {(time.time() - t_all)/60:.1f}m",
        flush=True,
    )
    if failures:
        print("[STAGE-A FAILURES]", json.dumps(failures, indent=2), flush=True)
        sys.exit(1)


def run_metrics_stage(
    gpus: list,
    workers_per_gpu: int,
    cpu_per_worker: int,
    out_root: Path,
    limit: int,
    overwrite: bool,
    arms_filter: list,
    splits_filter: list,
):
    """Run all (arm, split) metric evaluations across `len(gpus) * workers_per_gpu` persistent GPU workers."""
    # Sort longest splits first (MaritimeHaze_real_test, MaritimeHaze_test, OWH_Moderate, ...)
    jobs = []
    for sid in splits_filter:
        sp = SPLITS[sid]
        for aid in arms_filter:
            jobs.append((sp["expected_n"] * (1.2 if sp["paired"] else 1.0), aid, sid))
    jobs.sort(key=lambda x: -x[0])

    log_dir = out_root / "logs" / "metrics"
    log_dir.mkdir(parents=True, exist_ok=True)
    queue_file = log_dir / "metrics_queue.txt"
    queue_file.write_text("\n".join(f"{aid},{sid}" for _, aid, sid in jobs) + "\n", encoding="utf-8")

    eval_script = str(SCRIPT_DIR / "eval_metrics.py")
    py = sys.executable
    procs = []
    t_all = time.time()

    total_workers = len(gpus) * workers_per_gpu
    print(
        f"[STAGE-B START] {len(jobs)} jobs across {total_workers} workers "
        f"(gpus={gpus}, w/gpu={workers_per_gpu}, cpu/w={cpu_per_worker})",
        flush=True,
    )

    for g in gpus:
        for wi in range(workers_per_gpu):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            env["HF_HUB_OFFLINE"] = "1"
            env["HF_ENDPOINT"] = "https://hf-mirror.com"
            env["PYTHONUNBUFFERED"] = "1"
            cmd = [
                py,
                eval_script,
                "--queue-file", str(queue_file),
                "--out-root", str(out_root),
                "--cpu-workers", str(cpu_per_worker),
            ]
            if limit > 0:
                cmd += ["--limit", str(limit)]
            if overwrite:
                cmd += ["--overwrite"]
            lp = log_dir / f"worker_gpu{g}_w{wi}.log"
            lf = open(lp, "w", encoding="utf-8")
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            procs.append((g, wi, p, lf, lp))

    failed = []
    for g, wi, p, lf, lp in procs:
        rc = p.wait()
        lf.close()
        if rc != 0:
            tail = " | ".join(lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-8:])
            print(f"[STAGE-B WORKER gpu{g}_w{wi}] FAIL rc={rc}: {tail}", flush=True)
            failed.append((g, wi, rc))
        else:
            print(f"[STAGE-B WORKER gpu{g}_w{wi}] OK", flush=True)

    print(f"[STAGE-B COMPLETE] Elapsed {(time.time() - t_all)/60:.1f}m | failed_workers={len(failed)}", flush=True)
    if failed:
        sys.exit(1)


def run_visuals_stage(out_root: Path):
    vis_script = SCRIPT_DIR / "build_visuals_and_report.py"
    if not vis_script.is_file():
        print(f"[STAGE-C] {vis_script} not found yet, skipping.", flush=True)
        return
    t0 = time.time()
    print("[STAGE-C START] Building summary tables, visual comparison plates, and charts...", flush=True)
    subprocess.run([sys.executable, str(vis_script), "--out-root", str(out_root)], check=True)
    print(f"[STAGE-C COMPLETE] Elapsed {(time.time() - t0):.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["infer", "metrics", "visuals", "all"], default="all")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--metrics-workers-per-gpu", type=int, default=2)
    ap.add_argument("--cpu-per-worker", type=int, default=6)
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--models", default="", help="Optional comma-separated model/arm IDs")
    ap.add_argument("--splits", default="", help="Optional comma-separated split IDs")
    args = ap.parse_args()

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    splits_filter = [s.strip() for s in args.splits.split(",") if s.strip()] if args.splits else list(SPLIT_ORDER)
    if args.models:
        req = [m.strip() for m in args.models.split(",") if m.strip()]
        models_filter = [m for m in req if m != "00_Hazy_Input"]
        arms_filter = req
    else:
        models_filter = list(MODEL_IDS)
        arms_filter = list(ALL_ARM_IDS)

    t0 = time.time()
    if args.stage in ("infer", "all"):
        run_infer_stage(gpus, out_root, args.limit, args.overwrite, models_filter, splits_filter)
    if args.stage in ("metrics", "all"):
        run_metrics_stage(
            gpus,
            args.metrics_workers_per_gpu,
            args.cpu_per_worker,
            out_root,
            args.limit,
            args.overwrite,
            arms_filter,
            splits_filter,
        )
    if args.stage in ("visuals", "all"):
        run_visuals_stage(out_root)

    print(f"[ALL DONE] Total wall-clock elapsed: {(time.time() - t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
