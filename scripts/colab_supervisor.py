#!/usr/bin/env python3
"""Supervisor that provisions Colab GPU/TPU, runs train_1b.py detached, syncs logs/weights to GitHub, and stops cleanly."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ADC_PATH = Path.home() / ".config" / "colab-cli" / "adc_credentials.json"
JSON_MARKER = "SUPERVISOR_JSON:"


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("GOOGLE_APPLICATION_CREDENTIALS", str(DEFAULT_ADC_PATH))
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "240")
    return env


def run_colab(args: list[str], check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    cmd = ["colab", "--auth=adc", *args]
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_colab_env(),
        text=True,
        capture_output=True,
        timeout=timeout,
        check=check,
    )


def parse_usage() -> tuple[float | None, float | None, int | None]:
    try:
        res = run_colab(["usage"], check=False, timeout=30)
    except Exception:
        return None, None, None
    if res.returncode != 0:
        return None, None, None
    out = res.stdout + "\n" + res.stderr
    bal_m = re.search(r"Current balance:\s*([0-9.]+)", out)
    rate_m = re.search(r"Usage rate:\s*([0-9.]+)/hr", out)
    cnt_m = re.search(r"Active assignments:\s*([0-9]+)", out)
    bal = float(bal_m.group(1)) if bal_m else None
    rate = float(rate_m.group(1)) if rate_m else None
    cnt = int(cnt_m.group(1)) if cnt_m else None
    return bal, rate, cnt


def _build_accel_candidates(
    accel_order: list[str],
) -> tuple[list[tuple[str, str, bool]], list[tuple[str, str, bool]], list[tuple[str, str, bool]]]:
    primary_gpu: list[tuple[str, str, bool]] = []
    tpu_cands: list[tuple[str, str, bool]] = []
    fallback_t4: list[tuple[str, str, bool]] = []
    for raw in accel_order:
        item = raw.strip().upper()
        if not item:
            continue
        if item.startswith("TPU:"):
            acc = item.split(":", 1)[1].strip()
            if acc:
                tpu_cands.append(("tpu", acc, False))
        elif item in {"V6E1", "V5E1"}:
            tpu_cands.append(("tpu", item, False))
        elif item == "A100":
            primary_gpu.extend([("gpu", "A100", True), ("gpu", "A100", False)])
        elif item in {"G4", "L4", "H100"}:
            primary_gpu.append(("gpu", item, False))
        elif item == "T4":
            fallback_t4.extend([("gpu", "T4", True), ("gpu", "T4", False)])
        else:
            primary_gpu.append(("gpu", item, False))
    return primary_gpu, tpu_cands, fallback_t4


def _try_provision_candidate(session: str, kind: str, accel: str, high_mem: bool) -> bool:
    if kind == "tpu":
        label = f"TPU {accel}"
        cmd = ["new", "-s", session, "--tpu", accel]
    else:
        label = f"{accel} --high-mem" if high_mem else accel
        cmd = ["new", "-s", session, "--gpu", accel]
        if high_mem:
            cmd.append("--high-mem")

    print(f"[supervisor] Attempting to provision Colab {label} ...", flush=True)
    try:
        res = run_colab(cmd, check=False, timeout=255)
    except subprocess.TimeoutExpired:
        print(f"[supervisor] {label} allocation timed out after 255s; checking sessions...", flush=True)
        try:
            chk = run_colab(["sessions"], check=False, timeout=30)
            if session in chk.stdout:
                print(f"[supervisor] Session '{session}' appeared after timeout ({label})!", flush=True)
                return True
        except Exception:
            pass
        return False
    if res.returncode == 0:
        print(f"[supervisor] Provisioned session '{session}' with {label}!", flush=True)
        return True
    detail = "\n".join(x for x in (res.stdout.strip(), res.stderr.strip()) if x)
    print(f"[supervisor] {label} unavailable:\n{detail}", flush=True)
    return False


def provision_best_accelerator(session: str, accel_order: list[str]) -> str:
    try:
        sess_res = run_colab(["sessions"], check=False, timeout=30)
        if session in sess_res.stdout:
            print(f"[supervisor] Reusing existing Colab session '{session}'.", flush=True)
            return "existing"
    except Exception:
        pass

    primary_gpu, tpu_cands, fallback_t4 = _build_accel_candidates(accel_order)
    for attempt in range(1, 3):
        for kind, accel, high_mem in primary_gpu:
            if _try_provision_candidate(session, kind, accel, high_mem):
                return f"{accel}{'-highmem' if high_mem else ''}"
        if attempt == 1 and primary_gpu:
            print("[supervisor] All primary BF16 GPUs busy/unavailable on pass 1; retrying in 5s...", flush=True)
            time.sleep(5)

    for kind, accel, high_mem in tpu_cands:
        if _try_provision_candidate(session, kind, accel, high_mem):
            return f"TPU-{accel}"

    for kind, accel, high_mem in fallback_t4:
        if _try_provision_candidate(session, kind, accel, high_mem):
            return f"{accel}{'-highmem' if high_mem else ''}"

    raise RuntimeError(f"Could not provision any accelerator from {accel_order} on Colab.")


def get_session_endpoint(session: str) -> str | None:
    try:
        res = run_colab(["sessions"], check=False, timeout=30)
    except Exception:
        return None
    for line in res.stdout.splitlines():
        if line.startswith(f"[{session}] "):
            parts = line.split()
            if len(parts) >= 2:
                return parts[1].strip()
    return None


def check_session_alive(session: str, known_endpoint: str | None) -> bool:
    try:
        res = run_colab(["sessions"], check=False, timeout=30)
    except Exception:
        return True
    out = res.stdout
    if session in out:
        return True
    if known_endpoint and known_endpoint in out:
        return True
    return False


def stop_session_safe(session: str, known_endpoint: str | None = None) -> None:
    try:
        run_colab(["stop", "-s", session], check=False, timeout=60)
    except Exception:
        pass
    if known_endpoint and check_session_alive(session, known_endpoint):
        try:
            run_colab(["stop", "-s", known_endpoint], check=False, timeout=60)
        except Exception:
            pass


def log_session_details(session: str) -> str | None:
    try:
        st_res = run_colab(["status", "-s", session], check=False, timeout=30)
        if st_res.stdout.strip():
            print(f"[session] Status:\n{st_res.stdout.strip()}", flush=True)
    except Exception:
        pass
    try:
        url_res = run_colab(["url", "-s", session], check=False, timeout=30)
        if url_res.stdout.strip():
            print(f"[session] Colab Web URL: {url_res.stdout.strip()}", flush=True)
    except Exception:
        pass
    return get_session_endpoint(session)


def remote_exec_py(
    session: str, code: str, timeout: int = 60, retries: int = 3
) -> subprocess.CompletedProcess[str] | None:
    last_res: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, retries + 1):
        try:
            res = subprocess.run(
                ["colab", "--auth=adc", "exec", "-s", session, "--timeout", str(timeout)],
                input=code,
                cwd=str(REPO_ROOT),
                env=_colab_env(),
                text=True,
                capture_output=True,
                timeout=timeout + 20,
                check=False,
            )
            last_res = res
            if res.returncode == 0:
                return res
        except Exception:
            last_res = None

        if attempt < retries:
            try:
                run_colab(["sessions"], check=False, timeout=30)
            except Exception:
                pass
            time.sleep(2 * attempt)
    return last_res


def _parse_marked_json(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith(JSON_MARKER):
            payload = line[len(JSON_MARKER) :].strip()
            try:
                obj = json.loads(payload)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                return None
    return None


def upload_if_exists(session: str, local_path: Path, remote_path: str) -> bool:
    if not local_path.is_file():
        return False
    try:
        res = run_colab(["upload", "-s", session, str(local_path), remote_path], check=False, timeout=300)
        return res.returncode == 0
    except Exception:
        return False


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1048576), b""):
            h.update(blk)
    return h.hexdigest()


def upload_file_chunked(
    session: str,
    local_path: Path,
    remote_path: str,
    chunk_size: int = 12 * 1024 * 1024,
    max_workers: int = 4,
) -> bool:
    if not local_path.is_file():
        return False
    expected_size = local_path.stat().st_size
    if expected_size <= chunk_size:
        return upload_if_exists(session, local_path, remote_path)

    expected_sha256 = _file_sha256(local_path)
    abs_remote = "/" + remote_path.lstrip("/")
    parent_dir = str(Path(abs_remote).parent)

    chk_code = f"""
import hashlib, json, os
p = {abs_remote!r}
ok = False
if os.path.isfile(p) and os.path.getsize(p) == {expected_size}:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1048576), b''):
            h.update(blk)
    ok = (h.hexdigest() == {expected_sha256!r})
print({JSON_MARKER!r} + json.dumps({{'ok': ok}}))
"""
    chk_res = remote_exec_py(session, chk_code, timeout=90, retries=2)
    if chk_res is not None and chk_res.returncode == 0:
        chk_info = _parse_marked_json(chk_res.stdout)
        if chk_info and chk_info.get("ok"):
            print(f"[seed] Skipped already-verified {local_path.name}", flush=True)
            return True

    try:
        run_colab(["sessions"], check=False, timeout=30)
        from colab_cli.state import StateStore

        sess = StateStore().get(session)
    except Exception:
        sess = None
    if sess is None:
        return False

    base_url = sess.url.rstrip("/")
    token = sess.token

    mk_res = remote_exec_py(
        session,
        f"import os; os.makedirs('/content/work/.upload_tmp', exist_ok=True); os.makedirs({parent_dir!r}, exist_ok=True)\n",
        timeout=60,
        retries=2,
    )
    if mk_res is None or mk_res.returncode != 0:
        return False

    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", local_path.name)
    ranges = [
        (idx, off, min(chunk_size, expected_size - off))
        for idx, off in enumerate(range(0, expected_size, chunk_size))
    ]
    num_chunks = len(ranges)

    def _upload_part(item: tuple[int, int, int]) -> bool:
        idx, off, length = item
        with local_path.open("rb") as f:
            f.seek(off)
            raw = f.read(length)
        b64 = base64.b64encode(raw).decode("ascii")
        part_name = f"{safe_name}.part_{idx:04d}"
        part_remote = f"content/work/.upload_tmp/{part_name}"
        quoted = quote(part_remote.strip("/"), safe="/")
        url = f"{base_url}/api/contents/{quoted}"
        payload = {
            "name": part_name,
            "path": part_remote,
            "type": "file",
            "format": "base64",
            "content": b64,
            "chunk": 1,
        }
        for attempt in range(1, 4):
            try:
                resp = requests.put(
                    url,
                    params={"authuser": "0", "colab-runtime-proxy-token": token},
                    json=payload,
                    timeout=(60, 180),
                )
                resp.raise_for_status()
                return True
            except Exception as exc:
                if attempt == 3:
                    print(f"[seed] Chunk {idx + 1}/{num_chunks} failed for {local_path.name}: {exc}", flush=True)
                    return False
                time.sleep(2**attempt)
        return False

    all_ok = True
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_upload_part, item) for item in ranges]
        for fut in as_completed(futures):
            if not fut.result():
                all_ok = False
                for pending in futures:
                    pending.cancel()
                break

    if not all_ok:
        remote_exec_py(
            session,
            f"import glob, os\nfor p in glob.glob('/content/work/.upload_tmp/' + {safe_name!r} + '.part_*'):\n    os.remove(p)\n",
            timeout=60,
            retries=1,
        )
        return False

    asm_code = f"""
import glob, hashlib, json, os
parts = [f'/content/work/.upload_tmp/{safe_name}.part_{{i:04d}}' for i in range({num_chunks})]
tmp_dst = {abs_remote!r} + '.part'
os.makedirs(os.path.dirname({abs_remote!r}), exist_ok=True)
h = hashlib.sha256()
total = 0
ok = False
try:
    with open(tmp_dst, 'wb') as out:
        for p in parts:
            with open(p, 'rb') as pf:
                while True:
                    blk = pf.read(1048576)
                    if not blk:
                        break
                    out.write(blk)
                    h.update(blk)
                    total += len(blk)
    if total == {expected_size} and h.hexdigest() == {expected_sha256!r}:
        os.replace(tmp_dst, {abs_remote!r})
        ok = True
    elif os.path.exists(tmp_dst):
        os.remove(tmp_dst)
finally:
    for p in glob.glob('/content/work/.upload_tmp/' + {safe_name!r} + '.part_*'):
        try:
            os.remove(p)
        except Exception:
            pass
print({JSON_MARKER!r} + json.dumps({{'ok': ok, 'total': total}}))
"""
    asm_res = remote_exec_py(session, asm_code, timeout=180, retries=2)
    if asm_res is None or asm_res.returncode != 0:
        return False
    asm_info = _parse_marked_json(asm_res.stdout)
    if asm_info and asm_info.get("ok"):
        print(
            f"[seed] Chunk-uploaded and verified {local_path.name} ({expected_size:,} bytes, {num_chunks} parts)",
            flush=True,
        )
        return True
    print(f"[seed] Assembly/SHA256 mismatch for {local_path.name}: {asm_res.stdout.strip()}", flush=True)
    return False


def download_if_exists(session: str, remote_path: str, local_path: Path) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_suffix(local_path.suffix + ".part")
    try:
        res = run_colab(["download", "-s", session, remote_path, str(tmp)], check=False, timeout=300)
        if res.returncode == 0 and tmp.is_file():
            tmp.replace(local_path)
            return True
    except Exception:
        pass
    if tmp.exists():
        tmp.unlink()
    return False


def download_files_parallel(
    session: str,
    remote_dir: str,
    filenames: list[str],
    local_dir: Path,
    max_workers: int = 4,
) -> list[Path]:
    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        run_colab(["sessions"], check=False, timeout=30)
        from colab_cli.contents import ContentsClient
        from colab_cli.state import StateStore

        sess = StateStore().get(session)
    except Exception:
        sess = None

    if sess is None:
        fetched: list[Path] = []
        for fname in filenames:
            dst = local_dir / fname
            if download_if_exists(session, f"{remote_dir}/{fname}", dst):
                fetched.append(dst)
            else:
                break
        return fetched

    cancel_ev = threading.Event()
    fetched_paths: list[Path] = []

    def _fetch_one(fname: str) -> Path | None:
        if cancel_ev.is_set():
            return None
        dst = local_dir / fname
        tmp = dst.with_suffix(dst.suffix + ".part")
        client = ContentsClient(sess)
        for attempt in range(1, 3):
            if cancel_ev.is_set():
                return None
            try:
                client.download(f"{remote_dir}/{fname}", str(tmp))
                if tmp.is_file():
                    tmp.replace(dst)
                    return dst
            except FileNotFoundError:
                break
            except Exception as exc:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                if attempt == 2 or any(code in str(exc) for code in ("401", "403", "404", "410")):
                    break
                time.sleep(2.0)
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        cancel_ev.set()
        return None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_fetch_one, fname) for fname in filenames]
        for fut in as_completed(futures):
            res_path = fut.result()
            if res_path is not None:
                fetched_paths.append(res_path)
            else:
                cancel_ev.set()
    return fetched_paths


def latest_local_export_dir() -> Path | None:
    work_root = REPO_ROOT / "work"
    if not work_root.is_dir():
        return None
    dirs = sorted(
        [p for p in work_root.glob("export_step_*") if p.is_dir() and (p / "trainer_state.json").is_file()],
        key=lambda p: p.name,
    )
    return dirs[-1] if dirs else None


def get_hf_checkpoint_step(hf_repo: str) -> int:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_repo or not token:
        return 0
    try:
        from huggingface_hub import hf_hub_download

        meta_path = hf_hub_download(
            repo_id=hf_repo,
            filename="trainer_state.json",
            repo_type="model",
            token=token,
            force_download=True,
        )
        data = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        return int(data.get("step", 0))
    except Exception:
        return 0


def sync_logs_from_hf(hf_repo: str, push_git: bool) -> int:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_repo or not token:
        return 0
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return 0

    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    updated = False
    for remote_name, local_name, merge_fn in (
        ("logs/metrics.jsonl", "metrics.jsonl", _merge_metrics),
        ("logs/eval_samples.jsonl", "eval_samples.jsonl", _merge_samples),
    ):
        try:
            dl_path = hf_hub_download(
                repo_id=hf_repo,
                filename=remote_name,
                repo_type="model",
                token=token,
                force_download=True,
            )
            merge_fn(results_dir / local_name, Path(dl_path))
            updated = True
        except Exception:
            continue

    latest_step = 0
    metrics_path = results_dir / "metrics.jsonl"
    if metrics_path.is_file():
        rows = _load_jsonl(metrics_path)
        steps = [int(r["step"]) for r in rows if "step" in r]
        latest_step = max(steps) if steps else 0
    if updated:
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "plot_metrics.py")],
            cwd=str(REPO_ROOT),
            check=False,
        )
        if push_git:
            git_sync_results(f"hf-sync step {latest_step}")
    return latest_step


def seed_remote_export(session: str, hf_repo: str = "") -> None:
    local_exp = latest_local_export_dir()
    probe = Path("/tmp/colab_remote_probe.json")
    if download_if_exists(session, "content/work/checkpoints/latest.json", probe) or download_if_exists(
        session, "content/work/export_latest/trainer_state.json", probe
    ):
        probe.unlink(missing_ok=True)
        return

    if hf_repo and os.environ.get("HF_TOKEN", "").strip():
        local_step = 0
        if local_exp is not None:
            try:
                local_step = int(json.loads((local_exp / "trainer_state.json").read_text(encoding="utf-8")).get("step", 0))
            except Exception:
                local_step = 0
        hf_step = get_hf_checkpoint_step(hf_repo)
        if hf_step >= local_step and hf_step > 0:
            print(
                f"[seed] HF Hub {hf_repo} has step={hf_step} >= local step={local_step}; "
                "skipping VM->Colab upload (Colab will pull directly from HF).",
                flush=True,
            )
            return

    if local_exp is None:
        return

    files = sorted([p for p in local_exp.iterdir() if p.is_file()])
    other_files = [p for p in files if p.name != "trainer_state.json"]
    state_files = [p for p in files if p.name == "trainer_state.json"]
    ordered = other_files + state_files
    print(
        f"[seed] Uploading local export {local_exp.name} ({len(ordered)} files) to {session}:content/work/export_latest/ ...",
        flush=True,
    )
    remote_exec_py(
        session,
        "import os; os.makedirs('/content/work/export_latest', exist_ok=True)\n",
        timeout=60,
        retries=2,
    )
    uploaded = 0
    for fpath in ordered:
        ok = upload_file_chunked(session, fpath, f"content/work/export_latest/{fpath.name}")
        if ok:
            uploaded += 1
        else:
            raise RuntimeError(
                f"Failed to seed {fpath.name} to {session}:content/work/export_latest/; aborting to prevent step-0 reset."
            )
    print(f"[seed] Uploaded {uploaded}/{len(ordered)} files to content/work/export_latest/", flush=True)


def launch_remote_training(session: str, env_vars: dict[str, str]) -> int:
    env_json = json.dumps(env_vars)
    code = f"""
import json, os, subprocess, sys, threading, time
os.makedirs('/content/work', exist_ok=True)
pid_path = '/content/work/train.pid'
exit_path = '/content/work/train.exit'
stop_path = '/content/work/STOP'

def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except Exception:
        return False
    stat_p = f'/proc/{{pid}}/stat'
    if os.path.isfile(stat_p):
        try:
            st = open(stat_p).read().split()
            if len(st) > 2 and st[2] == 'Z':
                return False
        except Exception:
            pass
    return True

if os.path.isfile(pid_path):
    try:
        existing_pid = int(open(pid_path).read().strip())
        if _is_alive(existing_pid):
            print({JSON_MARKER!r} + json.dumps({{"status": "already_running", "pid": existing_pid}}))
            raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        pass

for p in (exit_path, stop_path):
    if os.path.exists(p):
        try:
            os.remove(p)
        except Exception:
            pass

wrapper = '''import os, subprocess, sys
os.makedirs('/content/work', exist_ok=True)
with open('/content/work/train.log', 'ab', buffering=0) as logf:
    rc = subprocess.call(
        [sys.executable, '-u', '/content/train_1b.py'],
        stdin=subprocess.DEVNULL,
        stdout=logf,
        stderr=subprocess.STDOUT,
        cwd='/content',
    )
tmp = '/content/work/train.exit.tmp'
with open(tmp, 'w') as ef:
    ef.write(str(rc))
os.replace(tmp, '/content/work/train.exit')
'''

child_env = os.environ.copy()
child_env.update(json.loads({env_json!r}))

proc = subprocess.Popen(
    [sys.executable, '-c', wrapper],
    env=child_env,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    cwd='/content',
    start_new_session=True,
    close_fds=True,
)
threading.Thread(target=proc.wait, daemon=True).start()
with open(pid_path, 'w') as pf:
    pf.write(str(proc.pid))
time.sleep(1.0)
print({JSON_MARKER!r} + json.dumps({{"status": "launched", "pid": proc.pid, "poll": proc.poll()}}))
"""
    res = remote_exec_py(session, code, timeout=60, retries=3)
    if res is None or res.returncode != 0:
        detail = (res.stdout + "\n" + res.stderr).strip() if res else "no response"
        raise RuntimeError(f"Failed to launch detached training on '{session}': {detail}")
    info = _parse_marked_json(res.stdout)
    if not info or "pid" not in info:
        raise RuntimeError(f"Unexpected launch output on '{session}': {res.stdout.strip()}")
    pid = int(info["pid"])
    print(f"[exec] Detached training {info.get('status')} (LAUNCHED_PID={pid})", flush=True)
    return pid


def poll_remote_training(session: str, log_offset: int, train_log: Path) -> tuple[dict[str, Any] | None, int]:
    code = f"""
import json, os
pid_path = '/content/work/train.pid'
exit_path = '/content/work/train.exit'
log_path = '/content/work/train.log'
offset = {int(log_offset)}

pid = None
alive = False
if os.path.isfile(pid_path):
    try:
        pid = int(open(pid_path).read().strip())
        os.kill(pid, 0)
        stat_p = f'/proc/{{pid}}/stat'
        if os.path.isfile(stat_p):
            st = open(stat_p).read().split()
            alive = not (len(st) > 2 and st[2] == 'Z')
        else:
            alive = True
    except Exception:
        alive = False

exit_code = None
if os.path.isfile(exit_path):
    try:
        exit_code = int(open(exit_path).read().strip())
    except Exception:
        pass
if exit_code is not None:
    alive = False

log_size = os.path.getsize(log_path) if os.path.isfile(log_path) else 0
if offset > log_size:
    offset = 0
chunk = ''
new_offset = log_size
if log_size > offset:
    read_len = min(65536, log_size - offset)
    with open(log_path, 'rb') as f:
        f.seek(offset)
        data = f.read(read_len)
    new_offset = offset + len(data)
    chunk = data.decode('utf-8', errors='replace')

print({JSON_MARKER!r} + json.dumps({{
    'alive': alive,
    'pid': pid,
    'exit_code': exit_code,
    'log_size': log_size,
    'new_offset': new_offset,
    'log_chunk': chunk,
}}))
"""
    res = remote_exec_py(session, code, timeout=60, retries=3)
    if res is None or res.returncode != 0:
        return None, log_offset
    info = _parse_marked_json(res.stdout)
    if info is None:
        return None, log_offset

    chunk = info.get("log_chunk", "")
    if chunk:
        train_log.parent.mkdir(parents=True, exist_ok=True)
        with train_log.open("a", encoding="utf-8") as lf:
            lf.write(chunk)
    new_offset = int(info.get("new_offset", log_offset))
    return info, new_offset


def drain_remote_log(session: str, log_offset: int, train_log: Path, max_chunks: int = 16) -> int:
    for _ in range(max_chunks):
        info, new_offset = poll_remote_training(session, log_offset, train_log)
        if info is None:
            break
        log_offset = new_offset
        if log_offset >= int(info.get("log_size", log_offset)):
            break
    return log_offset


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _merge_metrics(local_path: Path, remote_path: Path) -> None:
    remote_rows = _load_jsonl(remote_path)
    if not remote_rows:
        return
    remote_by_step = {int(r["step"]): r for r in remote_rows if "step" in r}
    if not remote_by_step:
        return
    remote_min_step = min(remote_by_step)

    local_rows = _load_jsonl(local_path)
    merged: dict[int, dict[str, Any]] = {
        int(r["step"]): r
        for r in local_rows
        if "step" in r and int(r["step"]) < remote_min_step
    }
    merged.update(remote_by_step)
    ordered = [merged[s] for s in sorted(merged)]
    _atomic_write_jsonl(local_path, ordered)


def _merge_samples(local_path: Path, remote_path: Path) -> None:
    remote_rows = _load_jsonl(remote_path)
    if not remote_rows:
        return
    remote_by_key = {
        (int(r["step"]), int(r.get("prompt_id", 0))): r for r in remote_rows if "step" in r
    }
    if not remote_by_key:
        return
    remote_min_step = min(k[0] for k in remote_by_key)

    local_rows = _load_jsonl(local_path)
    merged: dict[tuple[int, int], dict[str, Any]] = {
        (int(r["step"]), int(r.get("prompt_id", 0))): r
        for r in local_rows
        if "step" in r and int(r["step"]) < remote_min_step
    }
    merged.update(remote_by_key)
    ordered = [merged[k] for k in sorted(merged)]
    _atomic_write_jsonl(local_path, ordered)


def sync_results_and_plot(session: str) -> dict[str, Any] | None:
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    remote_metrics = results_dir / ".metrics.remote.jsonl"
    if download_if_exists(session, "content/work/metrics.jsonl", remote_metrics):
        _merge_metrics(results_dir / "metrics.jsonl", remote_metrics)
        remote_metrics.unlink(missing_ok=True)

    remote_samples = results_dir / ".eval_samples.remote.jsonl"
    if download_if_exists(session, "content/work/eval_samples.jsonl", remote_samples):
        _merge_samples(results_dir / "eval_samples.jsonl", remote_samples)
        remote_samples.unlink(missing_ok=True)

    has_status = download_if_exists(session, "content/work/status.json", results_dir / "status.json")

    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "plot_metrics.py")],
        cwd=str(REPO_ROOT),
        check=False,
    )
    if has_status or (results_dir / "status.json").is_file():
        try:
            return json.loads((results_dir / "status.json").read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def prune_local_exports(keep: int = 2) -> None:
    work_root = REPO_ROOT / "work"
    if not work_root.is_dir():
        return
    dirs = sorted([p for p in work_root.glob("export_step_*") if p.is_dir()], key=lambda p: p.name)
    for old in dirs[:-max(1, keep)]:
        shutil.rmtree(old, ignore_errors=True)


def should_publish_release(step: int, is_final: bool, last_release_step: int) -> bool:
    if step <= 0:
        return False
    return is_final or step == 20 or (last_release_step == 0 and step >= 20) or step == 500 or (step % 1000 == 0)


def detect_existing_release_step() -> int:
    try:
        res = subprocess.run(["gh", "release", "list"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20)
        if res.returncode != 0:
            return 0
        steps = [int(m.group(1)) for m in re.finditer(r"ckpt-step-(\d+)", res.stdout)]
        return max(steps) if steps else 0
    except Exception:
        return 0


def sync_export_and_release(
    session: str,
    last_export_step: int,
    last_release_step: int,
    push_git: bool,
    is_final: bool = False,
    hf_repo: str = "",
) -> tuple[int, int]:
    hf_active = bool(hf_repo and os.environ.get("HF_TOKEN", "").strip())
    if hf_active and not is_final:
        return last_export_step, last_release_step

    probe_state = Path("/tmp/colab_export_trainer_state.json")
    if not download_if_exists(session, "content/work/export_latest/trainer_state.json", probe_state):
        return last_export_step, last_release_step

    state = json.loads(probe_state.read_text(encoding="utf-8"))
    step = int(state.get("step", 0))
    if hf_active and is_final and get_hf_checkpoint_step(hf_repo) >= step:
        return max(last_export_step, step), last_release_step
    if step <= 0 or (
        step <= last_export_step and not (last_release_step >= 0 and is_final and step > last_release_step)
    ):
        return last_export_step, last_release_step

    export_local = REPO_ROOT / "work" / f"export_step_{step:06d}"
    fetched: list[Path] = []
    if step > last_export_step or not (export_local.is_dir() and (export_local / "trainer_state.json").is_file()):
        try:
            ls_res = run_colab(["ls", "-s", session, "content/work/export_latest"], check=False, timeout=60)
        except Exception:
            return last_export_step, last_release_step
        if ls_res.returncode != 0:
            return last_export_step, last_release_step

        export_staging = REPO_ROOT / "work" / f".export_step_{step:06d}.tmp"
        if export_staging.exists():
            shutil.rmtree(export_staging)
        export_staging.mkdir(parents=True, exist_ok=True)

        files_to_fetch = [
            line.strip()
            for line in ls_res.stdout.splitlines()
            if line.strip() and not line.strip().endswith("/")
        ]
        print(f"[sync] Downloading export_latest (step={step}, {len(files_to_fetch)} files, 4-thread parallel)...", flush=True)
        fetched = download_files_parallel(
            session,
            "content/work/export_latest",
            files_to_fetch,
            export_staging,
            max_workers=4,
        )

        if len(fetched) == len(files_to_fetch) and (export_staging / "trainer_state.json").is_file():
            if export_local.exists():
                shutil.rmtree(export_local)
            export_staging.rename(export_local)
            fetched = sorted([p for p in export_local.iterdir() if p.is_file()])
            last_export_step = step
            prune_local_exports(keep=2)
        else:
            print(
                f"[sync] Warning: incomplete export download ({len(fetched)}/{len(files_to_fetch)} files); will retry.",
                flush=True,
            )
            shutil.rmtree(export_staging, ignore_errors=True)
            fetched = []
    else:
        fetched = sorted([p for p in export_local.iterdir() if p.is_file()])

    if (
        push_git
        and last_release_step >= 0
        and fetched
        and should_publish_release(step, is_final=is_final, last_release_step=last_release_step)
        and step > last_release_step
    ):
        tag = f"ckpt-step-{step:06d}"
        tokens = int(state.get("tokens_seen", 0))
        notes = f"Automated 1.00B Llama checkpoint at step {step:,} ({tokens:,} tokens)."
        chk = subprocess.run(["gh", "release", "view", tag], cwd=str(REPO_ROOT), capture_output=True, text=True)
        if chk.returncode != 0:
            rel = subprocess.run(
                ["gh", "release", "create", tag, "--title", tag, "--notes", notes, *[str(p) for p in fetched]],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
            )
            if rel.returncode == 0:
                print(f"[github] Published release {tag}: {rel.stdout.strip()}", flush=True)
                last_release_step = step
            else:
                err_txt = rel.stderr.strip()
                if "401" in err_txt or "Bad credentials" in err_txt:
                    print(
                        "[github] Release upload disabled due to HTTP 401/Bad credentials on uploads.github.com; "
                        "weights remain backed up locally in work/.",
                        flush=True,
                    )
                    last_release_step = -1
                else:
                    print(f"[github] Release create warning: {err_txt}", flush=True)
        else:
            last_release_step = step

    return last_export_step, last_release_step


def git_sync_results(step_label: str) -> None:
    status = subprocess.run(
        ["git", "status", "--porcelain", "results/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if not status.stdout.strip():
        return
    subprocess.run(["git", "add", "results/"], cwd=str(REPO_ROOT), check=False)
    subprocess.run(
        ["git", "commit", "-m", f"Sync training metrics and curves ({step_label})"],
        cwd=str(REPO_ROOT),
        check=False,
    )
    push = subprocess.run(["git", "push"], cwd=str(REPO_ROOT), capture_output=True, text=True)
    if push.returncode == 0:
        print(f"[github] Pushed results update ({step_label}).", flush=True)
    else:
        print(f"[github] Push warning: {push.stderr.strip()}", flush=True)


def trigger_remote_stop(session: str, log_offset: int, train_log: Path) -> int:
    stop_tmp = Path("/tmp/COLAB_STOP")
    stop_tmp.write_text("stop\n", encoding="utf-8")
    upload_if_exists(session, stop_tmp, "content/work/STOP")
    stop_tmp.unlink(missing_ok=True)
    deadline = time.time() + 360.0
    while time.time() < deadline:
        info, log_offset = poll_remote_training(session, log_offset, train_log)
        if info is not None and not info.get("alive", True):
            log_offset = drain_remote_log(session, log_offset, train_log)
            break
        time.sleep(10.0)
    return log_offset


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab 1B pre-training supervisor")
    parser.add_argument("--session", default="pretrain1b")
    parser.add_argument("--gpu-order", default="G4,A100,L4,V6E1,V5E1,T4")
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--max-hours", type=float, default=22.0)
    parser.add_argument("--max-sessions", type=int, default=20)
    parser.add_argument("--cu-buffer", type=float, default=30.0)
    parser.add_argument("--ckpt-minutes", type=float, default=15.0)
    parser.add_argument("--poll-interval", type=int, default=180)
    parser.add_argument("--no-git-push", action="store_true")
    parser.add_argument("--keep-session", action="store_true")
    parser.add_argument("--hf-repo", default=os.environ.get("PRETRAIN_HF_REPO", "").strip())
    args = parser.parse_args()

    adc_path = Path(_colab_env()["GOOGLE_APPLICATION_CREDENTIALS"])
    if not adc_path.is_file():
        print(f"Error: ADC credentials not found at {adc_path}. Complete OAuth first.", file=sys.stderr)
        return 1

    last_export_dir = latest_local_export_dir()
    last_export_step = 0
    if last_export_dir is not None:
        try:
            st_meta = json.loads((last_export_dir / "trainer_state.json").read_text(encoding="utf-8"))
            last_export_step = int(st_meta.get("step", 0))
        except Exception:
            pass
    last_release_step = detect_existing_release_step()
    last_pushed_step = -1
    accel_order = args.gpu_order.split(",")
    hf_repo = args.hf_repo.strip()
    if hf_repo and os.environ.get("HF_TOKEN", "").strip():
        print(f"[hf] Supervisor HF Hub sync enabled -> {hf_repo}", flush=True)

    for session_idx in range(1, args.max_sessions + 1):
        if hf_repo:
            recovered_step = sync_logs_from_hf(hf_repo, push_git=not args.no_git_push)
            if recovered_step > 0:
                print(f"[hf] Recovered logs from HF Hub through step={recovered_step}.", flush=True)
        bal, rate, active = parse_usage()
        print(
            f"[usage] Session {session_idx}/{args.max_sessions} start: balance={bal} CU | rate={rate}/hr | active={active}",
            flush=True,
        )
        if bal is not None and bal <= args.cu_buffer:
            print(f"[stop] Balance {bal:.2f} <= safety buffer {args.cu_buffer:.2f}; stopping.", flush=True)
            return 0

        accel_chosen = provision_best_accelerator(args.session, accel_order)
        known_endpoint = log_session_details(args.session)
        stop_due_to_cu = False
        rc = 1

        try:
            upload_if_exists(args.session, REPO_ROOT / "train_1b.py", "content/train_1b.py")
            seed_remote_export(args.session, hf_repo=hf_repo)

            logs_dir = REPO_ROOT / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            train_log = logs_dir / "colab_train.raw.log"

            env_vars = {
                "PRETRAIN_AUTO_INSTALL": "1",
                "PRETRAIN_RESUME": "auto",
                "PRETRAIN_MAX_STEPS": str(args.max_steps),
                "PRETRAIN_MAX_HOURS": str(args.max_hours),
                "PRETRAIN_CKPT_MINUTES": str(args.ckpt_minutes),
            }
            if hf_repo:
                env_vars["PRETRAIN_HF_REPO"] = hf_repo
                hf_tok = os.environ.get("HF_TOKEN", "").strip()
                if hf_tok:
                    env_vars["HF_TOKEN"] = hf_tok
            print(f"[exec] Launching detached training on {accel_chosen} -> logging to {train_log}", flush=True)
            launch_remote_training(args.session, env_vars)

            log_offset = 0
            unreach_count = 0
            step_num = 0
            while True:
                sleep_s = 30 if (last_release_step < 20 and step_num < 20) else args.poll_interval
                time.sleep(sleep_s)
                bal, rate, _ = parse_usage()

                poll_info, new_offset = poll_remote_training(args.session, log_offset, train_log)
                if poll_info is None:
                    unreach_count += 1
                    alive_on_server = check_session_alive(args.session, known_endpoint)
                    print(
                        f"[poll] Warning: poll failed ({unreach_count}/5), "
                        f"server_alive={alive_on_server}, CU balance={bal} (rate={rate}/hr)",
                        flush=True,
                    )
                    if not alive_on_server:
                        print(f"[poll] Session '{args.session}' disappeared from Colab server; rotating.", flush=True)
                        rc = 1
                        break
                    if unreach_count >= 5:
                        print(f"[poll] Session '{args.session}' unreachable 5 times; rotating.", flush=True)
                        rc = 1
                        break
                    continue

                unreach_count = 0
                log_offset = new_offset
                st = sync_results_and_plot(args.session)
                step_num = int(st.get("step", 0)) if st else 0
                tokens_seen = int(st.get("tokens_seen", 0)) if st else 0
                print(
                    f"[poll] step={step_num} tokens={tokens_seen:,} | CU balance={bal} (rate={rate}/hr)",
                    flush=True,
                )
                last_export_step, last_release_step = sync_export_and_release(
                    args.session,
                    last_export_step,
                    last_release_step,
                    push_git=not args.no_git_push,
                    is_final=False,
                    hf_repo=hf_repo,
                )
                if not args.no_git_push and st is not None and step_num > last_pushed_step:
                    git_sync_results(f"step {step_num}")
                    last_pushed_step = step_num

                if bal is not None and bal <= args.cu_buffer:
                    print(
                        f"[safety] CU balance {bal:.2f} <= {args.cu_buffer:.2f}; uploading STOP for clean checkpoint.",
                        flush=True,
                    )
                    stop_due_to_cu = True
                    log_offset = trigger_remote_stop(args.session, log_offset, train_log)
                    rc = 0
                    break

                if not poll_info.get("alive", True):
                    log_offset = drain_remote_log(args.session, log_offset, train_log)
                    ec = poll_info.get("exit_code")
                    rc = int(ec) if ec is not None else 1
                    print(f"[exec] Remote training process exited with code {rc}.", flush=True)
                    break

            st = sync_results_and_plot(args.session)
            final_step = int(st.get("step", 0)) if st else 0
            is_done = final_step >= args.max_steps or stop_due_to_cu
            last_export_step, last_release_step = sync_export_and_release(
                args.session,
                last_export_step,
                last_release_step,
                push_git=not args.no_git_push,
                is_final=is_done,
                hf_repo=hf_repo,
            )
            if not args.no_git_push and ((st is not None and final_step > last_pushed_step) or is_done):
                step_lbl = f"step {final_step}" if st else "final"
                git_sync_results(step_lbl)
                if st is not None:
                    last_pushed_step = final_step
        finally:
            if not args.keep_session:
                print(f"[cleanup] Stopping Colab session '{args.session}' to prevent idle CU burn...", flush=True)
                stop_session_safe(args.session, known_endpoint)

        bal_after, _, _ = parse_usage()
        status_path = REPO_ROOT / "results" / "status.json"
        cur_step = 0
        if status_path.is_file():
            try:
                cur_step = int(json.loads(status_path.read_text(encoding="utf-8")).get("step", 0))
            except Exception:
                pass

        if stop_due_to_cu or (bal_after is not None and bal_after <= args.cu_buffer):
            print(f"[supervisor] Reached CU safety buffer ({bal_after} <= {args.cu_buffer}); all done.", flush=True)
            return 0
        if cur_step >= args.max_steps:
            print(f"[supervisor] Reached target max_steps={args.max_steps}; all done.", flush=True)
            return 0
        if rc != 0:
            print(f"[supervisor] Training session exited with rc={rc}; will retry rotation if sessions remain.", flush=True)
        print(f"[rotate] Session {session_idx} paused at step={cur_step}; rotating to next session...", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
