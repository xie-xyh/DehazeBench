#!/usr/bin/env python3
"""Zero-token local Mac Colab GPU watcher, job queue, and idle-session reaper for DehazeBench.

Designed to run standalone on macOS (invoked manually or via launchd every 10 minutes),
with ZERO dependency on `d533`, `hust`, or LLM API tokens.

Safety guarantees:
  1. Single-instance `fcntl.flock` lock prevents concurrent double-allocation.
  2. Idle / completed session reaping runs FIRST on every tick — even while paused.
  3. Only probes GPUs explicitly listed in each job's `gpu_priority` (default: A100 -> H100).
     Never allocates T4, L4, or CPU during production watching.
  4. Never opens a duplicate GPU session when a managed or target-tier GPU is already BUSY.
  5. Lid-close-safe launch: runs `colab_train_runner.py` synchronously inside Colab's IPython
     kernel so Colab's activity-based liveness keeps training alive if Mac closes its lid.
     Local detached wrapper ONLY stops the VM if `rc == 0` or the remote kernel is `IDLE`
     (never kills live training on transient Wi-Fi/sleep websocket drops).
  6. Crash-loop circuit breaker: if a job exits as IDLE within `short_run_sec` (default 300s)
     3 times in a row without `DONE.json`, auto-creates `PAUSE` and alerts via macOS banner.
  7. Never prints or writes secret contents (`rclone.conf`, `~/.swanlab/.netrc`).
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
STATE_DIR = Path(os.environ.get("DEHAZE_COLAB_HOME", str(Path.home() / ".config" / "dehaze-colab")))
QUEUE_FILE = STATE_DIR / "queue.json"
STATE_FILE = STATE_DIR / "state.json"
PAUSE_FILE = STATE_DIR / "PAUSE"
LOCK_FILE = STATE_DIR / "watcher.lock"
LOG_DIR = STATE_DIR / "logs"
PLIST_LABEL = "com.dehazebench.colab.watcher"
PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{PLIST_LABEL}.plist"

RCLONE_CONF = Path(os.environ.get("RCLONE_LOCAL_CONF", str(Path.home() / ".config" / "rclone" / "rclone.conf")))
SWANLAB_NETRC = Path(os.environ.get("SWANLAB_NETRC_LOCAL", str(Path.home() / ".swanlab" / ".netrc")))
NOTIFY_FILE = Path(os.environ.get("DEHAZE_NOTIFY_CONF", str(STATE_DIR / "notify.json")))
RCLONE_REMOTE = os.environ.get("RCLONE_REMOTE", "gdrive_b:DehazeBench")
SWANLAB_PROJECT_URL = os.environ.get("SWANLAB_PROJECT_URL", "https://swanlab.cn/@xieyh/dehaze")

REAP_GRACE_SEC = 300        # Ignore IDLE within first 5 min right after launch (env + dataset + resume)
MAX_CONSEC_IDLE_TICKS = 2   # Require 2 consecutive IDLE ticks with stale local log before stopping
LOCAL_LOG_ACTIVE_SEC = 240  # If local wrapper is alive and wrote output within 4 min, never treat as IDLE
DONE_CHECK_INTERVAL_SEC = 900  # Throttle routine DONE.json polling to every 15m while BUSY/pending
SHORT_RUN_FAIL_SEC = 480    # Sessions dying <8 min count toward crash-loop breaker
MAX_CONSEC_SHORT_FAILS = 3


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def now_ts() -> float:
    return time.time()


def find_bin(name: str, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        p = Path(c).expanduser()
        if p.is_file() and os.access(str(p), os.X_OK):
            return str(p)
    return shutil.which(name)


def get_colab_bin() -> str:
    b = find_bin("colab", [os.environ.get("COLAB_BIN", ""), "~/.local/bin/colab", "/opt/homebrew/bin/colab", "/usr/local/bin/colab"])
    if not b:
        raise RuntimeError("Could not find `colab` CLI. Install via `uv tool install google-colab-cli`.")
    return b


def get_rclone_bin() -> Optional[str]:
    return find_bin("rclone", [os.environ.get("RCLONE_BIN", ""), "/opt/homebrew/bin/rclone", "/usr/local/bin/rclone", "~/.local/bin/rclone"])


def load_bark_cfg() -> Optional[Dict[str, Any]]:
    if not NOTIFY_FILE.is_file():
        return None
    try:
        data = json.loads(NOTIFY_FILE.read_text(encoding="utf-8"))
        b = data.get("bark") if isinstance(data, dict) else None
        if isinstance(b, dict) and b.get("enabled", True) and str(b.get("url", "")).strip():
            return b
    except Exception:
        pass
    return None


def send_bark(
    title: str,
    message: str,
    url: str = "",
    level: str = "active",
    sound: str = "",
    group: str = "",
) -> Tuple[bool, str]:
    """Push notification via Bark JSON POST API (never logs secret endpoint URL)."""
    b = load_bark_cfg()
    if not b:
        return False, "not configured"
    endpoint = str(b["url"]).strip().rstrip("/") + "/"
    payload: Dict[str, Any] = {
        "title": title,
        "body": message,
        "group": group or str(b.get("group", "DehazeBench")),
        "level": level,
        "isArchive": int(b.get("is_archive", 1)),
    }
    snd = sound or str(b.get("default_sound", "shake")).strip()
    if snd:
        payload["sound"] = snd
    icon = str(b.get("icon", "")).strip()
    if icon:
        payload["icon"] = icon
    if url:
        payload["url"] = url
    last_info = "unknown"
    for delay_s in (0, 3, 8):
        if delay_s > 0:
            time.sleep(delay_s)
        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                if 200 <= resp.status < 300:
                    return True, f"HTTP {resp.status}"
                last_info = f"HTTP {resp.status}"
                if 400 <= resp.status < 500:
                    return False, last_info
        except Exception as e:
            last_info = type(e).__name__
    return False, last_info


def notify_macos(
    title: str,
    message: str,
    url: str = "",
    level: str = "active",
    sound: str = "",
) -> None:
    """Send both local macOS desktop banner and configured phone push (Bark)."""
    osa = find_bin("osascript", ["/usr/bin/osascript"])
    if osa:
        safe_t = title.replace("\\", "\\\\").replace('"', '\\"')
        safe_m = message.replace("\\", "\\\\").replace('"', '\\"')
        try:
            subprocess.run(
                [osa, "-e", f'display notification "{safe_m}" with title "{safe_t}"'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except Exception:
            pass
    ok, info = send_bark(title, message, url=url, level=level, sound=sound)
    if not ok and info != "not configured":
        log_line(f"[notify] Bark push warning ({info}); desktop notification unaffected.")


def log_line(msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_DIR / "daemon.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def default_queue() -> Dict[str, Any]:
    return {
        "version": 1,
        "repo_dir": str(REPO_ROOT),
        "rclone_remote": RCLONE_REMOTE,
        "jobs": [
            {
                "id": "02_2026_StarIR_MHv2_M6online",
                "model": "02_2026_StarIR",
                "run_name": "02_2026_StarIR_MHv2_M6online",
                "session_name": "dehaze-starir",
                "gpu_priority": ["A100", "H100"],
                "high_mem": False,
                "enabled": True,
                "auto_resume": True,
                "status": "pending",
                "extra_args": [
                    "--arch-preset", "small",
                    "--stage", "all",
                    "--total-iters", "60000",
                    "--crop-size", "512",
                    "--auto-vram-batch",
                    "--lr", "1e-3",
                    "--end-lr", "1e-7",
                    "--warmup-iters", "500",
                    "--weight-decay", "1e-3",
                    "--w-l1", "1.0",
                    "--w-fft", "0.1",
                    "--grad-clip", "0.01",
                    "--ema-decay", "0.999",
                    "--amp-dtype", "bf16",
                    "--log-freq", "100",
                    "--val-freq", "2500",
                    "--save-freq", "1000",
                    "--sync-interval", "300",
                    "--resume", "auto",
                    "--push-code",
                    "--cleanup-resume",
                    "--swanlab",
                    "--swanlab-project", "dehaze",
                    "--swanlab-name", "02_2026_StarIR_MHv2_M6online",
                    "--swanlab-mode", "online",
                    "--swanlab-description",
                    "StarIR-small (3.55M, OTS preset) on MaritimeHazeV2 M6_maritime_wide_online (1.0*L1+0.1*FFT, AdamW lr=1e-3, crop=512, eff_bs=16, 60k iters, Colab A100/H100)",
                ],
            }
        ],
    }


def ensure_initialized() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not QUEUE_FILE.is_file():
        atomic_write_json(QUEUE_FILE, default_queue())
    q = load_json(QUEUE_FILE, default_queue())
    st = load_json(
        STATE_FILE,
        {
            "attempt_count": 0,
            "last_checked": None,
            "last_usage": None,
            "last_probe": {},
            "managed_sessions": {},
            "consec_short_fails": {},
            "consec_auth_fails": 0,
            "consec_idle_ticks": {},
            "reap_rclone_err_cnt": {},
            "last_done_check_ts": {},
            "last_reclaim": None,
        },
    )
    st.setdefault("managed_sessions", {})
    st.setdefault("consec_short_fails", {})
    st.setdefault("consec_auth_fails", 0)
    st.setdefault("consec_idle_ticks", {})
    st.setdefault("reap_rclone_err_cnt", {})
    st.setdefault("last_done_check_ts", {})
    st.setdefault("last_reclaim", None)
    return q, st


def build_subprocess_env() -> Dict[str, str]:
    """Ensure launchd subprocesses (especially Go-based `rclone`) inherit macOS system proxy."""
    env = os.environ.copy()
    if not (env.get("HTTPS_PROXY") or env.get("https_proxy") or env.get("HTTP_PROXY") or env.get("http_proxy")):
        try:
            proxies = urllib.request.getproxies()
        except Exception:
            proxies = {}
        http_p = proxies.get("http") or proxies.get("https")
        https_p = proxies.get("https") or proxies.get("http")
        if http_p:
            env["HTTP_PROXY"] = http_p
            env["http_proxy"] = http_p
        if https_p:
            env["HTTPS_PROXY"] = https_p
            env["https_proxy"] = https_p
        if (http_p or https_p) and not (env.get("NO_PROXY") or env.get("no_proxy")):
            no_p = "localhost,127.0.0.1,::1,*.local,192.168.0.0/16,10.0.0.0/8,172.16.0.0/12"
            env["NO_PROXY"] = no_p
            env["no_proxy"] = no_p
    return env


def run_cmd(cmd: List[str], timeout: int = 300) -> Tuple[int, str]:
    try:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            env=build_subprocess_env(),
        )
        return p.returncode, p.stdout.strip()
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        return 124, f"TIMEOUT({timeout}s): {out[-200:]}"


def parse_colab_sessions(output: str) -> List[Dict[str, str]]:
    """Parse output of `colab sessions` into list of {name, endpoint, hardware, raw}."""
    sessions: List[Dict[str, str]] = []
    pat = re.compile(r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s*([^|]+)")
    for raw_ln in output.splitlines():
        ln = raw_ln.strip()
        m = pat.match(ln)
        if m:
            sessions.append({
                "name": m.group(1).strip(),
                "endpoint": m.group(2).strip(),
                "hardware": m.group(3).strip().upper(),
                "raw": ln,
            })
    return sessions


def get_live_sessions(colab_bin: str) -> Tuple[bool, List[Dict[str, str]], str]:
    rc, out = run_cmd([colab_bin, "sessions"], timeout=45)
    if rc != 0:
        return False, [], out
    return True, parse_colab_sessions(out), out


def get_session_kernel_state(colab_bin: str, session_name: str) -> Tuple[str, str]:
    """Return ('BUSY'|'IDLE'|'MISSING'|'UNKNOWN', raw_output)."""
    rc, out = run_cmd([colab_bin, "status", "-s", session_name], timeout=30)
    if rc != 0:
        if "not found" in out.lower() or "no session" in out.lower():
            return "MISSING", out
        return "UNKNOWN", out
    m = re.search(r"Status:\s*(BUSY|IDLE)", out, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper(), out
    return "UNKNOWN", out


def get_usage_summary(colab_bin: str) -> str:
    rc, out = run_cmd([colab_bin, "usage"], timeout=30)
    if rc != 0:
        return "unavailable"
    return " | ".join(ln.strip() for ln in out.splitlines() if ln.strip())


def run_cmd_split(cmd: List[str], timeout: int = 30) -> Tuple[int, str, str]:
    """Run subprocess keeping stdout and stderr separate (avoids rclone NOTICE pollution)."""
    try:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            env=build_subprocess_env(),
        )
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"TIMEOUT({timeout}s)"


def get_watch_interval_sec() -> int:
    """Read StartInterval from installed launchd plist (default 120s if unreadable)."""
    if PLIST_PATH.is_file():
        try:
            txt = PLIST_PATH.read_text(encoding="utf-8")
            m = re.search(r"<key>StartInterval</key>\s*<integer>(\d+)</integer>", txt)
            if m:
                return int(m.group(1))
        except Exception:
            pass
    return 120


def format_interval_cn(interval_sec: int) -> str:
    if interval_sec >= 60 and interval_sec % 60 == 0:
        return f"每 {interval_sec // 60} 分钟"
    if interval_sec >= 60:
        return f"每 {interval_sec / 60:.1f} 分钟"
    return f"每 {interval_sec} 秒"


def format_duration_cn(sec: float) -> str:
    mins = max(0.0, sec / 60.0)
    if mins >= 60.0:
        return f"{mins:.0f} 分钟（{mins / 60.0:.2f}h）"
    return f"{mins:.1f} 分钟"


def extract_extra_arg(job: Optional[Dict[str, Any]], flags: Tuple[str, ...], default: str = "") -> str:
    if not job:
        return default
    extra = job.get("extra_args") or []
    for i, tok in enumerate(extra):
        s = str(tok)
        for fl in flags:
            if s == fl and i + 1 < len(extra):
                return str(extra[i + 1]).strip()
            if s.startswith(fl + "="):
                return s.split("=", 1)[1].strip()
    return default


def extract_job_total_iters(job: Optional[Dict[str, Any]]) -> int:
    raw = extract_extra_arg(job, ("--total-iters", "--total_iters", "--stage1-iters", "--stage1_iters"), "0")
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return 0


def extract_job_save_freq(job: Optional[Dict[str, Any]]) -> int:
    raw = extract_extra_arg(job, ("--save-freq", "--save_freq"), "1000")
    try:
        return max(1, int(float(raw)))
    except (TypeError, ValueError):
        return 1000


def extract_job_swanlab_project(job: Optional[Dict[str, Any]]) -> str:
    return extract_extra_arg(job, ("--swanlab-project", "--swanlab_project"), "dehaze") or "dehaze"


def build_swanlab_url(project: str, run_id: str = "") -> str:
    base = SWANLAB_PROJECT_URL.rstrip("/")
    if project and "/" in base:
        prefix = base.rsplit("/", 1)[0]
        base = f"{prefix}/{project}"
    if run_id:
        return f"{base}/runs/{run_id}/chart"
    return base


def is_offline_error(text: str) -> bool:
    t = text.lower()
    return any(
        k in t
        for k in (
            "timeout(",
            "timed out",
            "connectionerror",
            "connection was lost",
            "connection reset",
            "name resolution",
            "nodename nor servname",
            "temporary failure in name resolution",
            "failed to establish a new connection",
            "network is unreachable",
            "max retries exceeded",
            "urlerror",
            "eof occurred in violation of protocol",
            "remotedisconnected",
        )
    )


def _parse_iso_ts(raw: str) -> Optional[float]:
    s = (raw or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    # Python 3.9 fromisoformat only accepts up to 6 fractional digits
    s = re.sub(r"(\.\d{6})\d+", r"\1", s)
    try:
        dt = datetime.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def local_log_confirms_done(local_log: str) -> bool:
    """Fallback completion check from local runner log if Drive B is temporarily unreachable."""
    if not local_log:
        return False
    p = Path(local_log)
    if not p.is_file():
        return False
    try:
        size = p.stat().st_size
        with p.open("rb") as f:
            if size > 16384:
                f.seek(size - 16384)
            tail = f.read().decode("utf-8", errors="ignore")
    except OSError:
        return False
    if "[runner] Clean completion verified (DONE.json present)" in tail:
        return True
    return ("ALL DONE in " in tail) and ("colab exec exited rc=0" in tail)


def remote_done_exists(
    remote_base: str,
    run_name: str,
    min_mtime_ts: Optional[float] = None,
) -> Optional[bool]:
    """Return True if DONE.json exists on Drive B, False if confirmed absent, None if rclone/network unavailable.

    When `min_mtime_ts` is supplied (e.g., while a session is still BUSY), only returns True if
    DONE.json's ModTime is >= `min_mtime_ts` so a stale DONE.json cannot kill an active rerun.
    """
    rclone_bin = get_rclone_bin()
    if not rclone_bin or not RCLONE_CONF.is_file():
        return None
    if min_mtime_ts is not None:
        rc, out, err = run_cmd_split(
            [
                rclone_bin,
                "lsjson",
                f"{remote_base}/output/{run_name}",
                "--max-depth",
                "1",
                "--files-only",
                "--include",
                "DONE.json",
                "--config",
                str(RCLONE_CONF),
                "--retries",
                "3",
                "--low-level-retries",
                "8",
                "--log-level",
                "ERROR",
            ],
            timeout=45,
        )
        if rc == 0:
            try:
                items = json.loads(out or "[]")
            except json.JSONDecodeError:
                return None
            for it in items:
                if isinstance(it, dict) and it.get("Name") == "DONE.json":
                    mt = _parse_iso_ts(str(it.get("ModTime", "")))
                    return True if mt is None else (mt >= min_mtime_ts)
            return False
        err_l = (err + "\n" + out).lower()
        if rc == 3 or "directory not found" in err_l or "object not found" in err_l:
            return False
        return None

    rc, out, err = run_cmd_split(
        [
            rclone_bin,
            "lsf",
            f"{remote_base}/output/{run_name}",
            "--max-depth",
            "1",
            "--files-only",
            "--config",
            str(RCLONE_CONF),
            "--retries",
            "3",
            "--low-level-retries",
            "8",
            "--log-level",
            "ERROR",
        ],
        timeout=45,
    )
    if rc == 0:
        files = {ln.strip() for ln in out.splitlines() if ln.strip()}
        return "DONE.json" in files
    err_l = (err + "\n" + out).lower()
    if rc == 3 or "directory not found" in err_l or "object not found" in err_l:
        return False
    return None


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def is_local_log_active(local_log: str, local_pid: int = 0, max_age_sec: int = LOCAL_LOG_ACTIVE_SEC) -> Tuple[bool, float]:
    """Return (True, age_sec) when detached wrapper is alive and recently streamed output to local_log."""
    if not local_log:
        return False, float("inf")
    lp = Path(local_log)
    if not lp.is_file():
        return False, float("inf")
    try:
        age = max(0.0, time.time() - lp.stat().st_mtime)
    except OSError:
        return False, float("inf")
    if local_pid > 0 and not is_pid_alive(int(local_pid)):
        return False, age
    return (age < max_age_sec), age


def parse_local_log_progress(run_name: str, local_log: str = "", save_freq: int = 1000) -> Dict[str, Any]:
    """Parse latest ckpt/loss/val/swanlab progress from local runner log(s) as an offline/throttle fallback."""
    out: Dict[str, Any] = {
        "ckpt_step": 0,
        "loss_step": 0,
        "val_step": 0,
        "best_psnr": "",
        "best_ssim": "",
        "swanlab_id": "",
        "mtime": 0.0,
    }
    candidates: List[Path] = []
    if local_log:
        p = Path(local_log)
        if p.is_file():
            candidates.append(p)
    if LOG_DIR.is_dir():
        matched = sorted(LOG_DIR.glob(f"{run_name}_*.log"), key=lambda x: x.stat().st_mtime, reverse=True)
        for p in matched[:3]:
            if p not in candidates:
                candidates.append(p)
    for lp in candidates:
        try:
            st_stat = lp.stat()
            if st_stat.st_size <= 0:
                continue
            txt = lp.read_text(encoding="utf-8", errors="ignore")[-262144:]
        except OSError:
            continue
        ckpt_hits = [int(m) for m in re.findall(r"Saved rolling resume checkpoint @ step\s+(\d+)", txt)]
        val_matches = re.findall(
            r"\[Train\]\[VAL\]\s+step\s+(\d+).*?ema:\s*([\d.]+)\s*dB\s*/\s*([\d.]+).*?best:\s*([\d.]+)\s*dB",
            txt,
        )
        val_hits = [int(m[0]) for m in val_matches]
        loss_hits = [int(m) for m in re.findall(r"\[Train\]\s+step\s+(\d+)/\d+", txt)]
        rid_hits = re.findall(r"swanlab_run_id=([A-Za-z0-9_-]{6,32})", txt)
        if not rid_hits:
            rid_hits = re.findall(r"\[SwanLab\]\s+Initialized.*?id=([A-Za-z0-9_-]{6,32})", txt)

        cur_ckpt = max(ckpt_hits + val_hits) if (ckpt_hits or val_hits) else 0
        cur_loss = max(loss_hits) if loss_hits else 0
        if cur_ckpt <= 0 and cur_loss > 0 and save_freq > 0:
            cur_ckpt = (cur_loss // save_freq) * save_freq
        if cur_ckpt > out["ckpt_step"] or cur_loss > out["loss_step"]:
            out["ckpt_step"] = max(out["ckpt_step"], cur_ckpt)
            out["loss_step"] = max(out["loss_step"], cur_loss)
            out["mtime"] = max(out["mtime"], st_stat.st_mtime)
        if val_matches:
            last_v = val_matches[-1]
            vstep = int(last_v[0])
            if vstep >= out["val_step"]:
                out["val_step"] = vstep
                out["best_psnr"] = f"{float(last_v[3]):.4f}"
                out["best_ssim"] = f"{float(last_v[2]):.4f}"
                out["mtime"] = max(out["mtime"], st_stat.st_mtime)
        if rid_hits and not out["swanlab_id"]:
            out["swanlab_id"] = rid_hits[-1]
    return out


def remote_progress_summary(
    remote_base: str,
    run_name: str,
    total_iters: int = 0,
    swanlab_project: str = "dehaze",
    save_freq: int = 1000,
    fallback_swanlab_id: str = "",
    local_log: str = "",
) -> Dict[str, Any]:
    """Fetch structured resume progress from Drive B using minimal rclone calls (2 calls max).

    When rclone's shared Google Drive client_id temporarily throttles QPM, marks `fresh=False`
    and cross-checks both local runner log(s) and cached metadata (explicitly tagging the source
    so stale cache values are never presented as live Drive B progress). DONE.json is strictly fresh.
    """
    info: Dict[str, Any] = {
        "done": None,
        "fresh": False,
        "source": "none",
        "cache_mtime": "",
        "has_resume": False,
        "resume_files": [],
        "ckpt_step": 0,
        "loss_step": 0,
        "loss_val": "",
        "val_step": 0,
        "best_psnr": "",
        "best_ssim": "",
        "swanlab_id": fallback_swanlab_id.strip(),
        "swanlab_url": build_swanlab_url(swanlab_project, fallback_swanlab_id.strip()),
        "total_iters": total_iters,
        "is_resume": False,
    }
    rclone_bin = get_rclone_bin()
    if not rclone_bin or not RCLONE_CONF.is_file():
        return info

    cache_dir = STATE_DIR / "meta_cache" / run_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Never trust a stale cached DONE.json across runs
    (cache_dir / "DONE.json").unlink(missing_ok=True)

    base_args = [
        "--config", str(RCLONE_CONF),
        "--retries", "3",
        "--low-level-retries", "10",
        "--log-level", "ERROR",
    ]
    # Call 1: single copy of tiny metadata files (total <200 KB) — avoids 4-5 separate root-ID lookups
    rc_cp, out_cp, err_cp = run_cmd_split(
        [
            rclone_bin, "copy",
            f"{remote_base}/output/{run_name}",
            str(cache_dir),
            "--max-depth", "2",
            "--max-size", "4M",
            "--include", "/DONE.json",
            "--include", "/swanlab_run_id.txt",
            "--include", "/train.log",
            "--include", "/train/loss.csv",
            "--include", "/train/val.csv",
            "--include", "/stage1_base/loss_stage1.csv",
            "--include", "/stage1_base/val_stage1.csv",
            "--transfers", "4",
        ] + base_args,
        timeout=90,
    )
    err_cp_l = (err_cp + "\n" + out_cp).lower()
    dir_missing = (rc_cp == 3) or ("directory not found" in err_cp_l) or ("object not found" in err_cp_l)
    if rc_cp == 0:
        info["done"] = (cache_dir / "DONE.json").is_file()
        info["fresh"] = True
        info["source"] = "drive"
    elif dir_missing:
        info["done"] = False
        info["fresh"] = True
        info["source"] = "drive"

    # Call 2: single fast lsf of resume/ for .pth existence (skip if output dir missing or already DONE)
    if not dir_missing and info["done"] is not True:
        rc_ls, out_ls, _ = run_cmd_split(
            [rclone_bin, "lsf", f"{remote_base}/output/{run_name}/resume", "--files-only"] + base_args,
            timeout=45,
        )
        if rc_ls == 0:
            res_files = sorted(f"resume/{ln.strip()}" for ln in out_ls.splitlines() if ln.strip().endswith(".pth"))
            info["resume_files"] = res_files
            info["has_resume"] = bool(res_files)

    newest_cache_ts = 0.0
    for rel_m in ("train.log", "train/loss.csv", "train/val.csv", "stage1_base/loss_stage1.csv"):
        mp = cache_dir / rel_m
        if mp.is_file():
            try:
                newest_cache_ts = max(newest_cache_ts, mp.stat().st_mtime)
            except OSError:
                pass
    if newest_cache_ts > 0:
        info["cache_mtime"] = datetime.datetime.fromtimestamp(newest_cache_ts).strftime("%m-%d %H:%M")

    rid_p = cache_dir / "swanlab_run_id.txt"
    if rid_p.is_file():
        rid_lines = [ln.strip() for ln in rid_p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if rid_lines:
            info["swanlab_id"] = rid_lines[-1]

    for rel in ("train/loss.csv", "stage1_base/loss_stage1.csv"):
        lp = cache_dir / rel
        if lp.is_file() and lp.stat().st_size > 0:
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.startswith("step,")]
            if lines:
                cols = lines[-1].split(",")
                try:
                    info["loss_step"] = int(float(cols[0]))
                except (TypeError, ValueError):
                    pass
                if len(cols) > 1:
                    info["loss_val"] = cols[1].strip()
            break

    for rel in ("train/val.csv", "stage1_base/val_stage1.csv"):
        vp = cache_dir / rel
        if vp.is_file() and vp.stat().st_size > 0:
            vlines = [ln.strip() for ln in vp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if len(vlines) >= 2:
                hdr = [h.strip() for h in vlines[0].split(",")]
                vals = [v.strip() for v in vlines[-1].split(",")]
                row = dict(zip(hdr, vals))
                try:
                    info["val_step"] = int(float(row.get("step", "0")))
                except (TypeError, ValueError):
                    pass
                bp = row.get("best_psnr") or row.get("psnr_ema") or row.get("psnr_raw") or ""
                bs = row.get("best_ssim") or row.get("ssim_ema") or row.get("ssim_raw") or ""
                try:
                    if bp:
                        info["best_psnr"] = f"{float(bp):.4f}"
                except ValueError:
                    info["best_psnr"] = bp
                try:
                    if bs:
                        info["best_ssim"] = f"{float(bs):.4f}"
                except ValueError:
                    info["best_ssim"] = bs
            break

    tlog = cache_dir / "train.log"
    if tlog.is_file() and tlog.stat().st_size > 0:
        data_txt = tlog.read_text(encoding="utf-8", errors="ignore")[-65536:]
        ckpt_hits = [int(m) for m in re.findall(r"Saved rolling resume checkpoint @ step\s+(\d+)", data_txt)]
        val_hits = [int(m) for m in re.findall(r"\[Train\]\[VAL\]\s+step\s+(\d+)", data_txt)]
        all_hits = ckpt_hits + val_hits
        if all_hits:
            info["ckpt_step"] = max(all_hits)

    if info["has_resume"] and info["ckpt_step"] <= 0:
        floor_save = (info["loss_step"] // save_freq) * save_freq if (info["loss_step"] > 0 and save_freq > 0) else 0
        info["ckpt_step"] = max(floor_save, info["val_step"])
    elif not info["has_resume"] and info["ckpt_step"] > 0 and not info["fresh"]:
        info["has_resume"] = True

    if not info["fresh"]:
        if info["ckpt_step"] > 0 or info["loss_step"] > 0 or info["swanlab_id"]:
            info["source"] = "cache"
        lp_info = parse_local_log_progress(run_name, local_log=local_log, save_freq=save_freq)
        if lp_info["ckpt_step"] > info["ckpt_step"] or lp_info["loss_step"] > info["loss_step"]:
            info["ckpt_step"] = max(info["ckpt_step"], lp_info["ckpt_step"])
            info["loss_step"] = max(info["loss_step"], lp_info["loss_step"])
            info["has_resume"] = info["has_resume"] or (info["ckpt_step"] > 0)
            info["source"] = "local_log"
            if lp_info["mtime"] > 0:
                info["cache_mtime"] = datetime.datetime.fromtimestamp(lp_info["mtime"]).strftime("%m-%d %H:%M")
        if lp_info["val_step"] > info["val_step"] and lp_info["best_psnr"]:
            info["val_step"] = lp_info["val_step"]
            info["best_psnr"] = lp_info["best_psnr"]
            info["best_ssim"] = lp_info["best_ssim"]
        if lp_info["swanlab_id"] and not info["swanlab_id"]:
            info["swanlab_id"] = lp_info["swanlab_id"]

    info["swanlab_url"] = build_swanlab_url(swanlab_project, info["swanlab_id"])
    info["is_resume"] = bool(info["has_resume"] or info["loss_step"] > 0 or info["swanlab_id"])
    return info


def format_progress_cn(prog: Dict[str, Any]) -> str:
    """Format compact single-line Chinese progress string from remote_progress_summary()."""
    if prog.get("done") is True:
        parts = ["DONE.json 已验证"]
        if prog.get("best_psnr"):
            ps = f"best {prog['best_psnr']} dB"
            if prog.get("best_ssim"):
                ps += f" / {prog['best_ssim']}"
            parts.append(ps)
        if prog.get("swanlab_id"):
            parts.append(f"SwanLab {prog['swanlab_id']}")
        return " | ".join(parts)

    total = int(prog.get("total_iters") or 0)
    tot_s = f" / {total}" if total > 0 else ""
    ckpt_s = int(prog.get("ckpt_step") or 0)
    loss_s = int(prog.get("loss_step") or 0)
    parts: List[str] = []
    if ckpt_s > 0:
        pct = f" ({100.0 * ckpt_s / total:.1f}%)" if total > 0 else ""
        extra_log = f"，日志至 {loss_s}" if loss_s > ckpt_s else ""
        parts.append(f"已存 ckpt step {ckpt_s}{tot_s}{pct}{extra_log}")
    elif loss_s > 0:
        lv = f" (loss={prog['loss_val']})" if prog.get("loss_val") else ""
        parts.append(f"step {loss_s}{tot_s}{lv}")
    elif prog.get("has_resume"):
        parts.append("存在 resume 权重")
    else:
        parts.append("尚未产生训练步数")

    if prog.get("best_psnr"):
        vs = f" @ {prog['val_step']}" if prog.get("val_step") else ""
        ss = f" / {prog['best_ssim']}" if prog.get("best_ssim") else ""
        parts.append(f"best {prog['best_psnr']} dB{ss}{vs}")
    if prog.get("swanlab_id"):
        parts.append(f"SwanLab: {prog['swanlab_id']}")
    src = prog.get("source", "drive")
    if prog.get("fresh") is False and src in ("cache", "local_log"):
        mt = prog.get("cache_mtime", "")
        mt_s = f" {mt}" if mt else ""
        tag = f"Drive暂限流/参考本地日志{mt_s}，实际以SwanLab为准" if src == "local_log" else f"Drive暂限流/旧缓存{mt_s}，实际以SwanLab为准"
        parts.append(f"[{tag}]")
    return " | ".join(parts)


def remote_latest_step(remote_base: str, run_name: str, job: Optional[Dict[str, Any]] = None) -> str:
    """Best-effort fetch of latest checkpoint/logged step & best PSNR from Drive B."""
    prog = remote_progress_summary(
        remote_base,
        run_name,
        total_iters=extract_job_total_iters(job),
        swanlab_project=extract_job_swanlab_project(job),
        save_freq=extract_job_save_freq(job),
    )
    if prog["done"] is None and not prog["is_resume"]:
        return "n/a"
    if prog["done"] is True:
        return format_progress_cn(prog)
    if not prog["is_resume"]:
        return "not started"
    return format_progress_cn(prog)


def launch_job_on_session(
    colab_bin: str,
    repo_dir: Path,
    job: Dict[str, Any],
    gpu_label: str,
) -> Dict[str, Any]:
    """Upload secrets/runner and spawn a detached, lid-close-safe kernel execution."""
    session = job["session_name"]
    model = job["model"]
    run_name = job["run_name"]
    extra_args = list(job.get("extra_args", []))

    if not RCLONE_CONF.is_file():
        raise RuntimeError(f"Missing rclone config: {RCLONE_CONF}")

    rc, out = run_cmd([colab_bin, "upload", "-s", session, str(RCLONE_CONF), "/tmp/rclone_b.conf"], timeout=60)
    if rc != 0:
        raise RuntimeError(f"Failed uploading rclone.conf: {out}")

    if SWANLAB_NETRC.is_file() and SWANLAB_NETRC.stat().st_size > 0:
        rc_sw, out_sw = run_cmd([colab_bin, "upload", "-s", session, str(SWANLAB_NETRC), "/tmp/swanlab_netrc"], timeout=60)
        if rc_sw != 0:
            log_line(f"WARNING: Failed uploading SwanLab .netrc (will fallback to offline if needed): {out_sw}")

    if NOTIFY_FILE.is_file() and NOTIFY_FILE.stat().st_size > 0:
        rc_nf, _ = run_cmd([colab_bin, "upload", "-s", session, str(NOTIFY_FILE), "/tmp/notify_b.json"], timeout=60)
        if rc_nf != 0:
            log_line("WARNING: Failed uploading notify.json for Colab-side completion push (Mac-side push still active).")

    staged_runner = STATE_DIR / "bin" / "colab_train_runner.py"
    runner_local = staged_runner if staged_runner.is_file() else (repo_dir / "colab" / "colab_train_runner.py")
    if runner_local.is_file():
        rc_r, out_r = run_cmd([colab_bin, "upload", "-s", session, str(runner_local), "/content/colab_train_runner.py"], timeout=60)
        if rc_r != 0:
            log_line(f"WARNING: Failed uploading colab_train_runner.py (remote git clone fallback): {out_r}")

    _, url_out = run_cmd([colab_bin, "url", "-s", session], timeout=20)
    colab_url = url_out.splitlines()[-1].strip() if url_out.strip() else ""

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log = LOG_DIR / f"{run_name}_{gpu_label}_{ts}.log"
    wrapper_sh = LOG_DIR / f"_exec_{run_name}_{ts}.sh"
    wrapper_code = f"""#!/usr/bin/env bash
set -euo pipefail
COLAB_BIN={shlex.quote(colab_bin)}
SESSION={shlex.quote(session)}
MODEL_ID={shlex.quote(model)}
RUN_NAME={shlex.quote(run_name)}
EXTRA_ARGS_JSON={shlex.quote(json.dumps(extra_args))}

cleanup() {{
  local rc=$?
  echo ""
  echo "[wrapper $(date '+%Y-%m-%d %H:%M:%S')] colab exec exited rc=${{rc}}"
  if [[ "${{rc}}" == "0" ]]; then
    echo "[wrapper] Clean exit (rc=0); stopping session '${{SESSION}}'..."
    "${{COLAB_BIN}}" stop -s "${{SESSION}}" || true
  else
    st="$("${{COLAB_BIN}}" status -s "${{SESSION}}" </dev/null 2>&1 || true)"
    echo "[wrapper] Remote status check: ${{st}}"
    if echo "${{st}}" | grep -qiE "Status:[[:space:]]*BUSY"; then
      echo "[wrapper] Remote kernel still BUSY (Mac slept or transient websocket drop); keeping '${{SESSION}}' alive!"
    elif echo "${{st}}" | grep -qiE "Status:[[:space:]]*IDLE"; then
      echo "[wrapper] Remote kernel explicitly IDLE after exit (rc=${{rc}}); stopping '${{SESSION}}' to save CU..."
      "${{COLAB_BIN}}" stop -s "${{SESSION}}" </dev/null || true
    else
      echo "[wrapper] Remote status indeterminate/offline/gone (will NOT call colab stop); launchd reaper will reconcile once online."
    fi
  fi
  exit "${{rc}}"
}}
trap cleanup EXIT

echo "[wrapper $(date '+%Y-%m-%d %H:%M:%S')] Submitting ${{MODEL_ID}} / ${{RUN_NAME}} to ${{SESSION}} ({gpu_label})..."
"${{COLAB_BIN}}" exec -s "${{SESSION}}" --timeout 0 \\
  --env "MODEL_ID=${{MODEL_ID}}" \\
  --env "RUN_NAME=${{RUN_NAME}}" \\
  --env "EXTRA_ARGS_JSON=${{EXTRA_ARGS_JSON}}" << 'PYEOF'
import json, os, subprocess, sys
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONUNBUFFERED"] = "1"
os.chmod("/tmp/rclone_b.conf", 0o600)
if Path("/tmp/swanlab_netrc").is_file():
    os.chmod("/tmp/swanlab_netrc", 0o600)
if Path("/tmp/notify_b.json").is_file():
    os.chmod("/tmp/notify_b.json", 0o600)

runner = Path("/content/colab_train_runner.py")
if not runner.is_file():
    repo = Path("/content/DehazeBench")
    if not (repo / ".git").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/xie-xyh/DehazeBench.git", str(repo)], check=True)
    runner = repo / "colab" / "colab_train_runner.py"

model_id = os.environ["MODEL_ID"]
run_name = os.environ["RUN_NAME"]
extra = json.loads(os.environ.get("EXTRA_ARGS_JSON", "[]"))
cmd = [sys.executable, "-u", str(runner), "--model", model_id, "--run-name", run_name] + extra
remote_log = Path(f"/content/{{run_name}}_runner.log")
rc = 1
try:
    with open(remote_log, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            lf.flush()
        rc = p.wait()
finally:
    Path("/tmp/swanlab_netrc").unlink(missing_ok=True)
    Path("/tmp/notify_b.json").unlink(missing_ok=True)
    if rc == 0:
        Path("/tmp/rclone_b.conf").unlink(missing_ok=True)
        try:
            from google.colab import runtime
            print("[colab] Clean completion; calling runtime.unassign()...", flush=True)
            runtime.unassign()
        except Exception:
            pass
sys.exit(rc)
PYEOF
"""
    wrapper_sh.write_text(wrapper_code, encoding="utf-8")
    os.chmod(wrapper_sh, 0o700)

    with open(run_log, "wb") as lf, open("/dev/null", "rb") as dn:
        proc = subprocess.Popen(
            ["/bin/bash", str(wrapper_sh)],
            stdin=dn,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=build_subprocess_env(),
        )

    # Confirm the remote Jupyter kernel actually became BUSY (survives lid close!)
    kstate = "UNKNOWN"
    for _ in range(5):
        time.sleep(3)
        kstate, _ = get_session_kernel_state(colab_bin, session)
        if kstate == "BUSY":
            break

    return {
        "session_name": session,
        "gpu": gpu_label,
        "job_id": job["id"],
        "model": model,
        "run_name": run_name,
        "launched_at": now_iso(),
        "launched_ts": now_ts(),
        "local_pid": proc.pid,
        "local_log": str(run_log),
        "remote_log": f"/content/{run_name}_runner.log",
        "colab_url": colab_url,
        "initial_kernel_state": kstate,
    }


def cmd_tick(args: argparse.Namespace) -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    lock_fh = open(LOCK_FILE, "w", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log_line("[tick] Another watcher tick is already running (lock held); skipping.")
        return 0

    try:
        lock_fh.write(f"{os.getpid()} {now_iso()}\n")
        lock_fh.flush()
        return _run_tick_locked(dry_run=args.dry_run)
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_fh.close()


def _run_tick_locked(dry_run: bool = False) -> int:
    q, st = ensure_initialized()
    remote_base = q.get("rclone_remote", RCLONE_REMOTE)
    repo_dir = Path(q.get("repo_dir", str(REPO_ROOT)))
    colab_bin = get_colab_bin()

    ok, live_sessions, raw_sess = get_live_sessions(colab_bin)
    if not ok:
        msg = f"colab sessions failed: {raw_sess[:180]}"
        log_line(f"[tick] ERROR: {msg}")
        offline_hint = is_offline_error(raw_sess)
        oauth_prompt = "to authorize colab-cli" in raw_sess.lower()
        explicit_auth = any(code in raw_sess for code in ("401", "403", "Unauthorized", "Forbidden"))
        if (explicit_auth or oauth_prompt) and not offline_hint:
            st["consec_auth_fails"] = int(st.get("consec_auth_fails", 0)) + 1
            if not dry_run:
                atomic_write_json(STATE_FILE, st)
            if st["consec_auth_fails"] == 2:
                notify_macos(
                    "Colab 认证可能失效",
                    "连续 2 次探测返回认证异常，请在 Mac 上检查 `colab whoami`。",
                    level="timeSensitive",
                    sound="shake",
                )
        return 1

    st["consec_auth_fails"] = 0
    usage = get_usage_summary(colab_bin)
    st["last_checked"] = now_iso()
    st["last_usage"] = usage
    interval_cn = format_interval_cn(get_watch_interval_sec())

    live_by_name = {s["name"]: s for s in live_sessions}
    jobs_by_id = {j["id"]: j for j in q.get("jobs", [])}
    managed = st.get("managed_sessions", {})
    reap_err_cnt = st.setdefault("reap_rclone_err_cnt", {})
    consec_idle = st.setdefault("consec_idle_ticks", {})
    last_done_ts = st.setdefault("last_done_check_ts", {})

    # 1. REAP managed sessions (runs EVEN when PAUSE is active to guarantee zero idle CU burn!)
    for sname in list(managed.keys()):
        info = managed[sname]
        jid = info.get("job_id", "")
        job_obj = jobs_by_id.get(jid)
        rname = info.get("run_name", jid)
        gpu_tag = info.get("gpu", "GPU")
        launched_ts = float(info.get("launched_ts", 0.0))
        age_sec = max(0.0, now_ts() - launched_ts)
        age_cn = format_duration_cn(age_sec)
        auto_resume = bool(job_obj.get("auto_resume", True)) if job_obj else True
        sw_proj = extract_job_swanlab_project(job_obj)
        total_iters = extract_job_total_iters(job_obj)
        save_freq = extract_job_save_freq(job_obj)
        fallback_rid = str(info.get("swanlab_id", "")).strip()
        local_log_path = str(info.get("local_log", "")).strip()
        local_pid = int(info.get("local_pid", 0) or 0)

        if sname not in live_by_name:
            consec_idle.pop(sname, None)
            done = remote_done_exists(remote_base, rname)
            if done is not None:
                last_done_ts[rname] = now_ts()
            # Session already ended on server (completed + unassign, Colab reclaim/preemption, 12h timeout, or user stopped)
            local_done = False
            drive_check_failed = False
            if done is None:
                ecnt = int(reap_err_cnt.get(sname, 0)) + 1
                reap_err_cnt[sname] = ecnt
                if ecnt <= 2:
                    log_line(
                        f"[reap] Session '{sname}' gone after {age_sec/60:.1f}m, but Drive B check unavailable "
                        f"({ecnt}/2); deferring classification to next tick."
                    )
                    continue
                if local_log_confirms_done(local_log_path):
                    local_done = True
                    log_line(
                        f"[reap] Session '{sname}' gone after {age_sec/60:.1f}m and Drive B check failed {ecnt}x, "
                        f"but local runner log confirmed DONE.json & rc=0 -> marking completed!"
                    )
                else:
                    drive_check_failed = True
                    log_line(
                        f"[reap] Session '{sname}' gone after {age_sec/60:.1f}m and Drive B check failed {ecnt}x; "
                        f"auto-PAUSING to prevent blind duplicate A100 allocation!"
                    )
            reap_err_cnt.pop(sname, None)

            prog = remote_progress_summary(
                remote_base,
                rname,
                total_iters=total_iters,
                swanlab_project=sw_proj,
                save_freq=save_freq,
                fallback_swanlab_id=fallback_rid,
                local_log=local_log_path,
            )
            sw_url = prog["swanlab_url"]
            rid = prog["swanlab_id"]
            prog_cn = format_progress_cn(prog)

            if done is True or prog["done"] is True or local_done:
                log_line(f"[reap] Managed session '{sname}' ended and DONE.json verified -> marking '{rname}' completed! ({prog_cn})")
                if job_obj is not None:
                    job_obj["status"] = "completed"
                    job_obj["completed_at"] = now_iso()
                st["consec_short_fails"].pop(jid, None)
                notify_macos(
                    "Colab 训练全部完成",
                    f"任务：{rname}（{gpu_tag}，本次运行 {age_cn}）\n结果：{prog_cn}\n已验证 DONE.json 并释放 GPU，停止监控该任务。",
                    url=sw_url,
                    level="timeSensitive",
                    sound="shake",
                )
            elif drive_check_failed:
                if not dry_run:
                    PAUSE_FILE.write_text(
                        f"Auto-paused at {now_iso()}: Drive B rclone check failed 3x while reaping '{rname}' (preventing blind duplicate run).\n",
                        encoding="utf-8",
                    )
                    notify_macos(
                        "Drive B 校验失败，已自动暂停防重跑",
                        f"任务：{rname} 会话已结束，但连续 3 次无法访问 Drive B 确认 DONE.json。\n进度：{prog_cn}\n已自动 PAUSE 防止浪费算力，请检查代理/rclone 后处理。",
                        url=sw_url,
                        level="timeSensitive",
                        sound="shake",
                    )
            else:
                log_line(f"[reap] Managed session '{sname}' reclaimed/gone after {age_sec/60:.1f}m (NO DONE.json). Progress: {prog_cn}")
                st["last_reclaim"] = {
                    "at": now_iso(),
                    "session": sname,
                    "gpu": gpu_tag,
                    "run_name": rname,
                    "runtime_min": round(age_sec / 60.0, 1),
                    "reason": "reclaimed_or_gone",
                    "ckpt_step": prog["ckpt_step"],
                    "loss_step": prog["loss_step"],
                    "best_psnr": prog["best_psnr"],
                    "swanlab_id": rid,
                }
                auto_paused = False
                cnt = 0
                if age_sec < SHORT_RUN_FAIL_SEC:
                    cnt = int(st["consec_short_fails"].get(jid, 0)) + 1
                    st["consec_short_fails"][jid] = cnt
                    if cnt >= MAX_CONSEC_SHORT_FAILS and not dry_run:
                        auto_paused = True
                        PAUSE_FILE.write_text(f"Auto-paused at {now_iso()}: {rname} exited <{SHORT_RUN_FAIL_SEC}s {cnt}x.\n")
                        log_line(f"[safety] Auto-PAUSED after {cnt} consecutive short failures on '{rname}'!")
                else:
                    st["consec_short_fails"][jid] = 0

                if job_obj is not None and job_obj.get("status") == "running":
                    job_obj["status"] = "pending" if auto_resume else "stopped"

                if not dry_run:
                    sw_hint = f"SwanLab 接续 {rid}，不新建 run" if rid else "SwanLab 自动接续"
                    gpus_txt = "/".join(job_obj.get("gpu_priority", ["A100"])) if job_obj else gpu_tag
                    if auto_paused:
                        notify_macos(
                            "Colab GPU 连续异常，已自动暂停",
                            f"任务：{rname} 连续 {cnt} 次运行不足 {SHORT_RUN_FAIL_SEC//60} 分钟即退出。\n进度：{prog_cn}\n请检查 daemon/runner 日志后执行 dcolab resume。",
                            url=sw_url,
                            level="timeSensitive",
                            sound="shake",
                        )
                    elif PAUSE_FILE.is_file():
                        notify_macos(
                            f"Colab {gpu_tag} 已被回收（未完成）",
                            f"任务：{rname}（运行 {age_cn}）\n进度：{prog_cn}\n当前监控处于暂停状态（无 DONE.json，未标记完成）。",
                            url=sw_url,
                            level="timeSensitive",
                            sound="shake",
                        )
                    elif auto_resume:
                        notify_macos(
                            f"Colab {gpu_tag} 已被回收（未完成）",
                            f"任务：{rname}（本次运行 {age_cn}）\n进度：{prog_cn}\n已自动恢复{interval_cn}监控 {gpus_txt}，抢到后将自动续训（{sw_hint}）。",
                            url=sw_url,
                            level="timeSensitive",
                            sound="shake",
                        )
                    else:
                        notify_macos(
                            f"Colab {gpu_tag} 已被回收（未完成）",
                            f"任务：{rname}（本次运行 {age_cn}）\n进度：{prog_cn}\n未开启 auto_resume，已标记 stopped（无 DONE.json）。",
                            url=sw_url,
                            level="timeSensitive",
                            sound="shake",
                        )
            if not dry_run:
                managed.pop(sname, None)
            continue

        reap_err_cnt.pop(sname, None)
        # Session is still alive on Colab server
        kstate, _ = get_session_kernel_state(colab_bin, sname)
        prev_done_t = float(last_done_ts.get(rname, 0.0) or 0.0)
        need_done_check = (kstate == "IDLE") or ((now_ts() - prev_done_t) >= DONE_CHECK_INTERVAL_SEC)
        done = False
        if need_done_check:
            # While BUSY, require DONE.json to be written after this session launched so stale DONE.json won't kill an active rerun
            min_mt = (launched_ts - 60.0) if (kstate == "BUSY" and launched_ts > 0) else None
            done = remote_done_exists(remote_base, rname, min_mtime_ts=min_mt)
            if done is not None:
                last_done_ts[rname] = now_ts()
        if done is True:
            consec_idle.pop(sname, None)
            log_line(f"[reap] DONE.json detected for '{rname}' while '{sname}' ({kstate}) is still alive -> stopping GPU!")
            if not dry_run:
                prog = remote_progress_summary(
                    remote_base,
                    rname,
                    total_iters=total_iters,
                    swanlab_project=sw_proj,
                    save_freq=save_freq,
                    fallback_swanlab_id=fallback_rid,
                    local_log=local_log_path,
                )
                run_cmd([colab_bin, "stop", "-s", sname], timeout=45)
                managed.pop(sname, None)
                live_by_name.pop(sname, None)
                if job_obj is not None:
                    job_obj["status"] = "completed"
                    job_obj["completed_at"] = now_iso()
                st["consec_short_fails"].pop(jid, None)
                notify_macos(
                    "Colab 训练全部完成",
                    f"任务：{rname}（{gpu_tag}，运行 {age_cn}）\n结果：{format_progress_cn(prog)}\n已验证 DONE.json 并主动停止会话 '{sname}' 释放 GPU。",
                    url=prog["swanlab_url"],
                    level="timeSensitive",
                    sound="shake",
                )
        elif kstate == "IDLE" and age_sec >= REAP_GRACE_SEC:
            log_active, log_age = is_local_log_active(local_log_path, local_pid)
            if log_active:
                consec_idle.pop(sname, None)
                log_line(
                    f"[reap] Session '{sname}' reported IDLE after {age_sec/60:.1f}m, "
                    f"but local wrapper (pid={local_pid}) wrote output {log_age:.0f}s ago -> keeping live training!"
                )
                continue
            icnt = int(consec_idle.get(sname, 0)) + 1
            consec_idle[sname] = icnt
            if icnt < MAX_CONSEC_IDLE_TICKS:
                log_line(
                    f"[reap] Session '{sname}' reported IDLE ({icnt}/{MAX_CONSEC_IDLE_TICKS}, "
                    f"log_age={log_age:.0f}s) after {age_sec/60:.1f}m; waiting for consecutive confirmation."
                )
                continue
            consec_idle.pop(sname, None)
            log_line(f"[reap] Managed session '{sname}' confirmed IDLE ({icnt}x, log_age={log_age:.0f}s) after {age_sec/60:.1f}m (no DONE.json) -> stopping to prevent idle CU burn!")
            if not dry_run:
                run_cmd([colab_bin, "stop", "-s", sname], timeout=45)
                managed.pop(sname, None)
                live_by_name.pop(sname, None)
                prog = remote_progress_summary(
                    remote_base,
                    rname,
                    total_iters=total_iters,
                    swanlab_project=sw_proj,
                    save_freq=save_freq,
                    fallback_swanlab_id=fallback_rid,
                    local_log=local_log_path,
                )
                prog_cn = format_progress_cn(prog)
                rid = prog["swanlab_id"]
                st["last_reclaim"] = {
                    "at": now_iso(),
                    "session": sname,
                    "gpu": gpu_tag,
                    "run_name": rname,
                    "runtime_min": round(age_sec / 60.0, 1),
                    "reason": "idle_without_done",
                    "ckpt_step": prog["ckpt_step"],
                    "loss_step": prog["loss_step"],
                    "best_psnr": prog["best_psnr"],
                    "swanlab_id": rid,
                }
                auto_paused = False
                cnt = 0
                if age_sec < SHORT_RUN_FAIL_SEC:
                    cnt = int(st["consec_short_fails"].get(jid, 0)) + 1
                    st["consec_short_fails"][jid] = cnt
                    if cnt >= MAX_CONSEC_SHORT_FAILS:
                        auto_paused = True
                        PAUSE_FILE.write_text(f"Auto-paused at {now_iso()}: {rname} went IDLE <{SHORT_RUN_FAIL_SEC}s {cnt}x.\n")
                        log_line(f"[safety] Auto-PAUSED after {cnt} consecutive short failures on '{rname}'!")
                else:
                    st["consec_short_fails"][jid] = 0
                if job_obj is not None:
                    job_obj["status"] = "pending" if auto_resume else "stopped"
                sw_hint = f"SwanLab 接续 {rid}，不新建 run" if rid else "SwanLab 自动接续"
                gpus_txt = "/".join(job_obj.get("gpu_priority", ["A100"])) if job_obj else gpu_tag
                if auto_paused:
                    notify_macos(
                        "Colab 训练连续异常，已停机并暂停",
                        f"已释放空闲会话 '{sname}'（{rname} 连续 {cnt} 次快速变为空闲）。\n进度：{prog_cn}\n请检查日志后执行 dcolab resume。",
                        url=prog["swanlab_url"],
                        level="timeSensitive",
                        sound="shake",
                    )
                else:
                    next_note = (
                        f"已自动恢复{interval_cn}监控 {gpus_txt} 准备续训（{sw_hint}）。"
                        if (auto_resume and not PAUSE_FILE.is_file())
                        else "未自动续训（已暂停或 auto_resume=false）。"
                    )
                    notify_macos(
                        f"Colab {gpu_tag} 训练中断/空闲（已停机止损）",
                        f"任务：{rname}（运行 {age_cn}，无 DONE.json）\n进度：{prog_cn}\n已释放会话 '{sname}'；{next_note}",
                        url=prog["swanlab_url"],
                        level="timeSensitive",
                        sound="shake",
                    )

        else:
            consec_idle.pop(sname, None)

    # 2. ACTIVE GUARD: do not open duplicate GPU if any managed session or high-tier GPU is active
    if managed:
        for sname, info in managed.items():
            age_h = (now_ts() - float(info.get("launched_ts", now_ts()))) / 3600.0
            log_line(f"[tick] ACTIVE '{sname}' ({info.get('gpu')}) running '{info.get('run_name')}' for {age_h:.2f}h | {usage}")
        if not dry_run:
            atomic_write_json(QUEUE_FILE, q)
            atomic_write_json(STATE_FILE, st)
        return 0

    for s in live_by_name.values():
        if s["hardware"] in ("A100", "H100", "G4"):
            log_line(f"[tick] Unmanaged high-tier session already active: {s['raw']} -> skipping probe to avoid duplicate CU burn.")
            if not dry_run:
                atomic_write_json(QUEUE_FILE, q)
                atomic_write_json(STATE_FILE, st)
            return 0

    # 3. PAUSE GUARD
    if PAUSE_FILE.is_file():
        reason = PAUSE_FILE.read_text(encoding="utf-8").strip() or "manual pause"
        log_line(f"[tick] PAUSED ({reason}). Reap check done; skipping probe. | {usage}")
        if not dry_run:
            atomic_write_json(QUEUE_FILE, q)
            atomic_write_json(STATE_FILE, st)
        return 0

    # 4. SELECT NEXT PENDING JOB (auto-skipping any with DONE.json on Drive B)
    next_job: Optional[Dict[str, Any]] = None
    for j in q.get("jobs", []):
        if not j.get("enabled", True):
            continue
        if j.get("status") in ("completed", "stopped"):
            continue
        prev_p_t = float(last_done_ts.get(j["run_name"], 0.0) or 0.0)
        if (now_ts() - prev_p_t) >= DONE_CHECK_INTERVAL_SEC:
            done_q = remote_done_exists(remote_base, j["run_name"])
            if done_q is not None:
                last_done_ts[j["run_name"]] = now_ts()
            if done_q is True:
                log_line(f"[queue] '{j['run_name']}' already has DONE.json on Drive B -> marking completed.")
                j["status"] = "completed"
                j["completed_at"] = now_iso()
                continue
            if done_q is None:
                log_line(
                    f"[queue] Deferring probe for '{j['run_name']}': Drive B DONE.json check failed "
                    f"(refusing to risk duplicate A100 allocation)."
                )
                continue
        next_job = j
        break

    if next_job is None:
        log_line(f"[tick] Queue empty (all enabled jobs completed). Nothing to probe. | {usage}")
        if not dry_run:
            atomic_write_json(QUEUE_FILE, q)
            atomic_write_json(STATE_FILE, st)
        return 0

    gpu_priority = [str(g).upper() for g in next_job.get("gpu_priority", ["A100", "H100"])]
    session_name = next_job.get("session_name") or f"dehaze-{next_job['model'][:8].lower()}"
    next_job["session_name"] = session_name

    if dry_run:
        log_line(
            f"[dry-run] Would probe {gpu_priority} for job '{next_job['run_name']}' "
            f"(model={next_job['model']}, session={session_name}) | "
            f"rclone_conf={'OK' if RCLONE_CONF.is_file() else 'MISSING'} | "
            f"swanlab_netrc={'OK' if SWANLAB_NETRC.is_file() else 'MISSING'} | {usage}"
        )
        return 0

    # 5. STRICT GPU PROBE (only gpu_priority, 1 call per GPU since colab new retries internally ~195s)
    st["attempt_count"] = int(st.get("attempt_count", 0)) + 1
    attempt = st["attempt_count"]
    probe_results: Dict[str, str] = {}
    allocated_gpu: Optional[str] = None
    t0 = now_ts()

    for gpu in gpu_priority:
        cmd = [colab_bin, "new", "-s", session_name, "--gpu", gpu]
        if next_job.get("high_mem", False):
            cmd.append("--high-mem")
        log_line(f"[probe #{attempt}] Trying {gpu} (session='{session_name}', job='{next_job['run_name']}')...")
        rc, out = run_cmd(cmd, timeout=260)
        if rc == 0:
            allocated_gpu = gpu
            probe_results[gpu] = "acquired"
            log_line(f"[probe #{attempt}] SUCCESS! Allocated {gpu} for '{session_name}'!")
            break
        short = " ".join(out.splitlines()[-2:])[:160]
        probe_results[gpu] = f"failed(rc={rc}): {short}"
        if any(code in out for code in ("401", "403", "Unauthorized", "Forbidden")):
            notify_macos("Colab 认证失败", f"探测 {gpu} 时认证失败，请检查 `colab whoami`。", level="timeSensitive", sound="shake")
            break

    st["last_probe"] = {
        "attempt": attempt,
        "at": now_iso(),
        "duration_sec": round(now_ts() - t0, 1),
        "job": next_job["run_name"],
        "results": probe_results,
        "allocated": allocated_gpu,
    }

    if allocated_gpu is None:
        log_line(f"[probe #{attempt}] Unavailable ({probe_results}) in {now_ts()-t0:.0f}s | {usage}")
        atomic_write_json(QUEUE_FILE, q)
        atomic_write_json(STATE_FILE, st)
        return 0

    # 6. LAUNCH LID-CLOSE-SAFE TRAINING
    try:
        launch_info = launch_job_on_session(colab_bin, repo_dir, next_job, allocated_gpu)
        total_iters = extract_job_total_iters(next_job)
        sw_proj = extract_job_swanlab_project(next_job)
        save_freq = extract_job_save_freq(next_job)
        prog = remote_progress_summary(
            remote_base,
            next_job["run_name"],
            total_iters=total_iters,
            swanlab_project=sw_proj,
            save_freq=save_freq,
        )
        launch_info["is_resume"] = prog["is_resume"]
        launch_info["resume_from_step"] = int(prog["ckpt_step"] or prog["loss_step"] or 0)
        launch_info["swanlab_id"] = prog["swanlab_id"]
        managed[session_name] = launch_info
        next_job["status"] = "running"
        next_job["last_launched_at"] = launch_info["launched_at"]
        next_job["last_gpu"] = allocated_gpu
        atomic_write_json(QUEUE_FILE, q)
        atomic_write_json(STATE_FILE, st)
        mode_tag = "AUTO-RESUME" if prog["is_resume"] else "FRESH-START"
        prog_cn = format_progress_cn(prog)
        log_line(
            f"[launch] Started '{next_job['run_name']}' [{mode_tag}] on {allocated_gpu} "
            f"(kernel={launch_info['initial_kernel_state']}, pid={launch_info['local_pid']}, "
            f"progress='{prog_cn}', log={launch_info['local_log']}, url={launch_info['colab_url']})"
        )
        if prog["is_resume"]:
            rid = prog["swanlab_id"]
            sw_line = f"SwanLab：接续 {rid}（不新建 run）" if rid else "SwanLab：自动接续已有记录"
            notify_macos(
                f"已抢到 Colab {allocated_gpu}，启动自动续训",
                f"任务：{next_job['run_name']}（第 #{attempt} 次探测命中）\n"
                f"续训起点：{prog_cn}\n"
                f"{sw_line}\n"
                f"内核：{launch_info['initial_kernel_state']}（可放心合盖 Mac，点击直达 SwanLab）",
                url=prog["swanlab_url"],
                level="timeSensitive",
                sound="shake",
            )
        else:
            tot_line = f"目标：0 / {total_iters} 步\n" if total_iters > 0 else ""
            notify_macos(
                f"已抢到 Colab {allocated_gpu}，开始训练",
                f"任务：{next_job['run_name']}（第 #{attempt} 次探测命中）\n"
                f"{tot_line}"
                f"内核：{launch_info['initial_kernel_state']}（可放心合盖 Mac，点击看 SwanLab）",
                url=prog["swanlab_url"],
                level="timeSensitive",
                sound="shake",
            )
        return 0
    except Exception as e:
        log_line(f"[launch] ERROR launching '{next_job['run_name']}' on {allocated_gpu}: {e} -> stopping session to prevent idle burn!")
        run_cmd([colab_bin, "stop", "-s", session_name], timeout=45)
        notify_macos("Colab 启动失败（已停机）", f"已释放 {allocated_gpu} '{session_name}': {str(e)[:80]}", level="timeSensitive", sound="shake")
        atomic_write_json(QUEUE_FILE, q)
        atomic_write_json(STATE_FILE, st)
        return 1


def cmd_status(args: argparse.Namespace) -> int:
    q, st = ensure_initialized()
    remote_base = q.get("rclone_remote", RCLONE_REMOTE)
    colab_bin = get_colab_bin()

    # launchd status
    rc_ld, out_ld = run_cmd(["launchctl", "list", PLIST_LABEL], timeout=10)
    daemon_state = "RUNNING (loaded in launchd)" if rc_ld == 0 else "STOPPED (not loaded)"
    if not PLIST_PATH.is_file():
        daemon_state = "NOT INSTALLED"

    paused = PAUSE_FILE.is_file()
    pause_msg = PAUSE_FILE.read_text(encoding="utf-8").strip() if paused else "no"

    print("=== DehazeBench Local Colab Pipeline Status ===")
    print(f"Daemon     : {daemon_state} ({PLIST_LABEL})")
    print(f"Paused     : {'YES - ' + pause_msg if paused else 'NO (active)'}")
    bark_ok = load_bark_cfg() is not None
    print(
        f"Auth files : rclone={'OK' if RCLONE_CONF.is_file() else 'MISSING'} | "
        f"swanlab={'OK' if SWANLAB_NETRC.is_file() else 'MISSING'} | "
        f"notify={'OK(bark)' if bark_ok else 'macos-only'}"
    )
    print(f"Usage      : {get_usage_summary(colab_bin)}")

    ok, live, raw_s = get_live_sessions(colab_bin)
    print(f"Sessions   : {len(live)} live" if ok else f"Sessions   : ERROR ({raw_s[:100]})")
    for s in live:
        kstate, _ = get_session_kernel_state(colab_bin, s["name"]) if s["name"] != "?" else ("ORPHAN", "")
        tag = " [managed]" if s["name"] in st.get("managed_sessions", {}) else ""
        print(f"  - {s['raw']} | Kernel={kstate}{tag}")

    lp = st.get("last_probe") or {}
    if lp:
        print(f"Last Probe : #{lp.get('attempt')} @ {lp.get('at')} ({lp.get('duration_sec')}s) -> allocated={lp.get('allocated')} | {lp.get('results')}")
    elif st.get("last_checked"):
        print(f"Last Check : {st.get('last_checked')}")

    lr = st.get("last_reclaim") or {}
    if lr:
        print(
            f"LastEvent  : {lr.get('reason')} @ {lr.get('at')} | {lr.get('run_name')} "
            f"({lr.get('gpu')}, {lr.get('runtime_min')}m, ckpt={lr.get('ckpt_step')}, "
            f"best={lr.get('best_psnr') or 'n/a'} dB, swanlab={lr.get('swanlab_id') or 'n/a'})"
        )

    print(f"\nQueue ({QUEUE_FILE}):")
    for i, j in enumerate(q.get("jobs", []), 1):
        en = "on" if j.get("enabled", True) else "off"
        gpus = ">".join(j.get("gpu_priority", ["A100", "H100"]))
        prog = remote_latest_step(remote_base, j["run_name"], job=j) if not args.fast else "(skipped --fast)"
        print(f"  {i}. [{j.get('status','pending'):9s}] ({en:3s}) {j['run_name']} | model={j['model']} | gpus={gpus} | drive={prog}")
    return 0


def cmd_enqueue(args: argparse.Namespace) -> int:
    q, _ = ensure_initialized()
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]

    # Build clean defaults if user didn't pass core flags
    has_flag = lambda fl: any(x == fl for x in extra)
    if not has_flag("--total-iters") and not has_flag("--stage1-iters"):
        extra += ["--total-iters", str(args.iters)]
    if not has_flag("--crop-size"):
        extra += ["--crop-size", str(args.crop_size)]
    if not has_flag("--batch-size") and not has_flag("--auto-vram-batch"):
        extra += ["--auto-vram-batch"]
    if not has_flag("--amp-dtype"):
        extra += ["--amp-dtype", args.amp_dtype]
    if not has_flag("--resume"):
        extra += ["--resume", "auto"]
    if not has_flag("--sync-interval"):
        extra += ["--sync-interval", "300"]
    if not has_flag("--cleanup-resume") and not has_flag("--no-cleanup-resume"):
        extra += ["--cleanup-resume"]
    if not has_flag("--push-code") and not has_flag("--no-push-code"):
        extra += ["--push-code"]
    if args.swanlab and not has_flag("--swanlab") and not has_flag("--no-swanlab"):
        extra += ["--swanlab", "--swanlab-project", args.swanlab_project, "--swanlab-name", args.run_name, "--swanlab-mode", "online"]

    gpus = [g.strip().upper() for g in args.gpus.split(",") if g.strip()]
    bad = [g for g in gpus if g not in ("A100", "H100", "G4", "L4", "T4")]
    if bad:
        raise ValueError(f"Unsupported GPU(s): {bad}")

    sess = args.session or ("dehaze-" + re.sub(r"[^a-z0-9]+", "-", args.model.lower()).strip("-")[:18])
    entry = {
        "id": args.run_name,
        "model": args.model,
        "run_name": args.run_name,
        "session_name": sess,
        "gpu_priority": gpus,
        "high_mem": bool(args.high_mem),
        "enabled": True,
        "auto_resume": not args.no_auto_resume,
        "status": "pending",
        "extra_args": extra,
    }
    jobs = q.setdefault("jobs", [])
    replaced = False
    for i, old in enumerate(jobs):
        if old.get("id") == entry["id"] or old.get("run_name") == entry["run_name"]:
            jobs[i] = entry
            replaced = True
            break
    if not replaced:
        jobs.append(entry)
    atomic_write_json(QUEUE_FILE, q)
    print(f"[queue] {'Updated' if replaced else 'Added'} job '{args.run_name}' (model={args.model}, gpus={gpus}, session={sess}).")
    return 0


def cmd_queue_list(_args: argparse.Namespace) -> int:
    q, _ = ensure_initialized()
    print(json.dumps(q, indent=2, ensure_ascii=False))
    return 0


def write_launchd_plist(interval_sec: int) -> None:
    PLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    bin_dir = STATE_DIR / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    # Stage copies atomically outside ~/Desktop so macOS launchd is never blocked by Desktop TCC restrictions
    src_daemon = Path(__file__).resolve()
    dst_daemon = bin_dir / "a100_daemon.py"
    if src_daemon != dst_daemon.resolve():
        tmp_d = bin_dir / ".a100_daemon.py.tmp"
        shutil.copy2(src_daemon, tmp_d)
        os.chmod(tmp_d, 0o755)
        os.replace(tmp_d, dst_daemon)
    src_runner = src_daemon.parent / "colab_train_runner.py"
    dst_runner = bin_dir / "colab_train_runner.py"
    if src_runner.is_file() and src_runner != dst_runner.resolve():
        tmp_r = bin_dir / ".colab_train_runner.py.tmp"
        shutil.copy2(src_runner, tmp_r)
        os.chmod(tmp_r, 0o755)
        os.replace(tmp_r, dst_runner)
    py = sys.executable
    script = str(dst_daemon)
    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{PLIST_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>{py}</string>
    <string>-u</string>
    <string>{script}</string>
    <string>tick</string>
  </array>
  <key>StartInterval</key>
  <integer>{int(interval_sec)}</integer>
  <key>RunAtLoad</key>
  <true/>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>{Path.home()}/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>PYTHONUNBUFFERED</key>
    <string>1</string>
  </dict>
  <key>StandardOutPath</key>
  <string>{LOG_DIR}/launchd_stdout.log</string>
  <key>StandardErrorPath</key>
  <string>{LOG_DIR}/launchd_stderr.log</string>
</dict>
</plist>
"""
    PLIST_PATH.write_text(plist, encoding="utf-8")


def cmd_watch(args: argparse.Namespace) -> int:
    ensure_initialized()
    uid = os.getuid()
    domain = f"gui/{uid}"
    act = args.action
    if act == "install":
        write_launchd_plist(args.interval)
        print(f"[watch] Installed LaunchAgent plist -> {PLIST_PATH} (interval={args.interval}s, not started yet).")
        print("[watch] Start with: ./colab/dcolab watch start")
        return 0
    if act == "start":
        write_launchd_plist(args.interval)
        subprocess.run(["launchctl", "bootout", f"{domain}/{PLIST_LABEL}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        rc, out = run_cmd(["launchctl", "bootstrap", domain, str(PLIST_PATH)], timeout=15)
        if rc != 0:
            # Fallback for older macOS launchctl
            rc, out = run_cmd(["launchctl", "load", "-w", str(PLIST_PATH)], timeout=15)
        if rc != 0:
            print(f"[watch] ERROR starting LaunchAgent: {out}", file=sys.stderr)
            return rc
        print(f"[watch] Started {PLIST_LABEL} (every {args.interval}s, zero LLM tokens). Log: {LOG_DIR}/daemon.log")
        return 0
    if act == "stop":
        subprocess.run(["launchctl", "bootout", f"{domain}/{PLIST_LABEL}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        subprocess.run(["launchctl", "unload", str(PLIST_PATH)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        print(f"[watch] Stopped {PLIST_LABEL}.")
        return 0
    if act == "logs":
        lf = LOG_DIR / "daemon.log"
        if not lf.is_file():
            print(f"[watch] No log yet at {lf}")
            return 0
        lines = lf.read_text(encoding="utf-8").splitlines()
        print("\n".join(lines[-args.lines:]))
        return 0
    return 1


def cmd_pause(args: argparse.Namespace) -> int:
    ensure_initialized()
    reason = args.reason or f"Paused manually at {now_iso()}"
    PAUSE_FILE.write_text(reason + "\n", encoding="utf-8")
    print(f"[pause] Probing PAUSED ({reason}). Idle-session reaping stays active.")
    return 0


def cmd_resume(_args: argparse.Namespace) -> int:
    q, st = ensure_initialized()
    PAUSE_FILE.unlink(missing_ok=True)
    st["consec_short_fails"] = {}
    atomic_write_json(STATE_FILE, st)
    print("[resume] Probing RESUMED (crash-loop counters reset).")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    q, st = ensure_initialized()
    colab_bin = get_colab_bin()
    if not args.no_pause:
        PAUSE_FILE.write_text(f"Manual stop at {now_iso()} (run `./colab/dcolab resume` to resume polling).\n", encoding="utf-8")
    if args.session:
        rc, out = run_cmd([colab_bin, "stop", "-s", args.session], timeout=45)
        print(out)
        st["managed_sessions"].pop(args.session, None)
    else:
        rc, out = run_cmd([colab_bin, "stop", "--all"], timeout=60)
        print(out)
        st["managed_sessions"].clear()
    atomic_write_json(STATE_FILE, st)
    _, out_s = run_cmd([colab_bin, "sessions"], timeout=30)
    print(out_s)
    if not args.no_pause:
        print("[stop] Auto-paused queue so daemon won't immediately re-allocate. Run `./colab/dcolab resume` when ready.")
    return rc


def cmd_notify_test(args: argparse.Namespace) -> int:
    title = args.title or "DehazeBench 通知测试"
    body = args.body or f"测试时间 {datetime.datetime.now().strftime('%H:%M:%S')}：Mac 桌面 + Bark 手机推送均已连通。"
    ok, info = send_bark(title, body, url=SWANLAB_PROJECT_URL, level="timeSensitive", sound="shake")
    osa = find_bin("osascript", ["/usr/bin/osascript"])
    if osa:
        safe_t = title.replace("\\", "\\\\").replace('"', '\\"')
        safe_m = body.replace("\\", "\\\\").replace('"', '\\"')
        subprocess.run([osa, "-e", f'display notification "{safe_m}" with title "{safe_t}"'], check=False)
    print(f"[notify-test] macOS banner sent | Bark: {'OK' if ok else 'FAILED'} ({info})")
    return 0 if (ok or info == "not configured") else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="DehazeBench zero-token Colab A100+ watcher & queue")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tick = sub.add_parser("tick", help="Run one probe/reap cycle")
    p_tick.add_argument("--dry-run", action="store_true", default=False)
    p_tick.set_defaults(fn=cmd_tick)

    p_st = sub.add_parser("status", help="Show live dashboard")
    p_st.add_argument("--fast", action="store_true", default=False, help="Skip Drive B CSV step check")
    p_st.set_defaults(fn=cmd_status)

    p_enq = sub.add_parser("enqueue", help="Add or update a job in queue.json")
    p_enq.add_argument("model", help="Repo folder under repos/, e.g. 02_2026_StarIR")
    p_enq.add_argument("run_name", help="Output folder name under gdrive_b:DehazeBench/output/")
    p_enq.add_argument("--gpus", default="A100,H100", help="Comma-separated GPU priority (default: A100,H100)")
    p_enq.add_argument("--session", default="", help="Colab session name")
    p_enq.add_argument("--iters", type=int, default=60000)
    p_enq.add_argument("--crop-size", type=int, default=512)
    p_enq.add_argument("--amp-dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_enq.add_argument("--high-mem", action="store_true", default=False)
    p_enq.add_argument("--no-auto-resume", action="store_true", default=False)
    p_enq.add_argument("--swanlab", action="store_true", default=True)
    p_enq.add_argument("--no-swanlab", action="store_false", dest="swanlab")
    p_enq.add_argument("--swanlab-project", default="dehaze")
    p_enq.add_argument("extra", nargs=argparse.REMAINDER)
    p_enq.set_defaults(fn=cmd_enqueue)

    p_q = sub.add_parser("queue", help="Print queue.json")
    p_q.set_defaults(fn=cmd_queue_list)

    p_w = sub.add_parser("watch", help="Manage macOS launchd LaunchAgent")
    p_w.add_argument("action", choices=["install", "start", "stop", "logs"])
    p_w.add_argument("--interval", type=int, default=600, help="Seconds between ticks (default: 600 = 10 min)")
    p_w.add_argument("--lines", type=int, default=40)
    p_w.set_defaults(fn=cmd_watch)

    p_p = sub.add_parser("pause", help="Pause GPU probing (reaping stays active)")
    p_p.add_argument("reason", nargs="?", default="")
    p_p.set_defaults(fn=cmd_pause)

    p_r = sub.add_parser("resume", help="Resume GPU probing")
    p_r.set_defaults(fn=cmd_resume)

    p_stop = sub.add_parser("stop", help="Stop Colab session(s) immediately")
    p_stop.add_argument("session", nargs="?", default="")
    p_stop.add_argument("--no-pause", action="store_true", default=False)
    p_stop.set_defaults(fn=cmd_stop)

    p_nt = sub.add_parser("notify-test", help="Send a test notification to macOS + Bark")
    p_nt.add_argument("title", nargs="?", default="")
    p_nt.add_argument("body", nargs="?", default="")
    p_nt.set_defaults(fn=cmd_notify_test)

    args = ap.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
