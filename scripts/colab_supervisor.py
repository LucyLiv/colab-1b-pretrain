#!/usr/bin/env python3
"""Supervisor that provisions a Colab GPU, runs train_1b.py remotely, syncs logs/weights to GitHub, and stops cleanly."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ADC_PATH = Path.home() / ".config" / "colab-cli" / "adc_credentials.json"


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("GOOGLE_APPLICATION_CREDENTIALS", str(DEFAULT_ADC_PATH))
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
    res = run_colab(["usage"], check=False, timeout=30)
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


def provision_best_gpu(session: str, gpu_order: list[str]) -> str:
    # Reuse if session already exists and is alive
    sess_res = run_colab(["sessions"], check=False, timeout=30)
    if session in sess_res.stdout:
        print(f"[supervisor] Reusing existing Colab session '{session}'.", flush=True)
        return "existing"

    for gpu in gpu_order:
        gpu = gpu.strip().upper()
        if not gpu:
            continue
        print(f"[supervisor] Attempting to provision Colab --gpu {gpu} ...", flush=True)
        res = run_colab(["new", "-s", session, "--gpu", gpu], check=False, timeout=90)
        if res.returncode == 0:
            print(f"[supervisor] Provisioned session '{session}' with {gpu}!", flush=True)
            return gpu
        print(f"[supervisor] {gpu} unavailable ({res.stderr.strip() or res.stdout.strip()}).", flush=True)

    raise RuntimeError(f"Could not provision any GPU from {gpu_order} on Colab.")


def download_if_exists(session: str, remote_path: str, local_path: Path) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_suffix(local_path.suffix + ".part")
    res = run_colab(["download", "-s", session, remote_path, str(tmp)], check=False, timeout=300)
    if res.returncode == 0 and tmp.is_file():
        tmp.replace(local_path)
        return True
    if tmp.exists():
        tmp.unlink()
    return False


def sync_results_and_plot(session: str) -> dict[str, Any] | None:
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    download_if_exists(session, "content/work/metrics.jsonl", results_dir / "metrics.jsonl")
    download_if_exists(session, "content/work/eval_samples.jsonl", results_dir / "eval_samples.jsonl")
    has_status = download_if_exists(session, "content/work/status.json", results_dir / "status.json")

    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "plot_metrics.py")],
        cwd=str(REPO_ROOT),
        check=False,
    )
    if has_status:
        try:
            return json.loads((results_dir / "status.json").read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def sync_export_and_release(session: str, last_release_step: int, push_git: bool) -> int:
    probe_state = Path("/tmp/colab_export_trainer_state.json")
    if not download_if_exists(session, "content/work/export_latest/trainer_state.json", probe_state):
        return last_release_step

    state = json.loads(probe_state.read_text(encoding="utf-8"))
    step = int(state.get("step", 0))
    if step <= last_release_step or step <= 0:
        return last_release_step

    ls_res = run_colab(["ls", "-s", session, "content/work/export_latest"], check=False, timeout=60)
    if ls_res.returncode != 0:
        return last_release_step

    export_local = REPO_ROOT / "work" / f"export_step_{step:06d}"
    if export_local.exists():
        shutil.rmtree(export_local)
    export_local.mkdir(parents=True, exist_ok=True)

    files_to_fetch = [
        line.strip()
        for line in ls_res.stdout.splitlines()
        if line.strip() and not line.strip().endswith("/")
    ]
    print(f"[sync] Downloading export_latest (step={step}, {len(files_to_fetch)} files)...", flush=True)
    fetched: list[Path] = []
    for fname in files_to_fetch:
        dst = export_local / fname
        if download_if_exists(session, f"content/work/export_latest/{fname}", dst):
            fetched.append(dst)

    if push_git and fetched:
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
            else:
                print(f"[github] Release create warning: {rel.stderr.strip()}", flush=True)

    return step


def git_sync_results(step_label: str) -> None:
    status = subprocess.run(["git", "status", "--porcelain", "results/"], cwd=str(REPO_ROOT), capture_output=True, text=True)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab 1B pre-training supervisor")
    parser.add_argument("--session", default="pretrain1b")
    parser.add_argument("--gpu-order", default="H100,G4,A100,L4")
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--max-hours", type=float, default=14.0)
    parser.add_argument("--cu-buffer", type=float, default=30.0)
    parser.add_argument("--poll-interval", type=int, default=180)
    parser.add_argument("--no-git-push", action="store_true")
    parser.add_argument("--keep-session", action="store_true")
    args = parser.parse_args()

    adc_path = Path(_colab_env()["GOOGLE_APPLICATION_CREDENTIALS"])
    if not adc_path.is_file():
        print(f"Error: ADC credentials not found at {adc_path}. Complete OAuth first.", file=sys.stderr)
        return 1

    bal, rate, active = parse_usage()
    print(f"[usage] Initial balance={bal} CU | rate={rate}/hr | active={active}", flush=True)
    if bal is not None and bal <= args.cu_buffer:
        print(f"[stop] Balance {bal:.2f} <= safety buffer {args.cu_buffer:.2f}; aborting.", file=sys.stderr)
        return 1

    gpu_chosen = provision_best_gpu(args.session, args.gpu_order.split(","))
    last_release_step = 0
    proc: subprocess.Popen[str] | None = None

    try:
        logs_dir = REPO_ROOT / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        train_log = logs_dir / "colab_train.raw.log"

        cmd = [
            "colab",
            "--auth=adc",
            "exec",
            "-s",
            args.session,
            "--timeout",
            "0",
            "--env",
            "PRETRAIN_AUTO_INSTALL=1",
            "--env",
            "PRETRAIN_RESUME=auto",
            "--env",
            f"PRETRAIN_MAX_STEPS={args.max_steps}",
            "--env",
            f"PRETRAIN_MAX_HOURS={args.max_hours}",
            "-f",
            str(REPO_ROOT / "train_1b.py"),
        ]
        print(f"[exec] Launching remote training on {gpu_chosen} -> logging to {train_log}", flush=True)
        with train_log.open("a", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=_colab_env(), stdout=lf, stderr=subprocess.STDOUT, text=True)

            while proc.poll() is None:
                time.sleep(args.poll_interval)
                bal, rate, _ = parse_usage()
                st = sync_results_and_plot(args.session)
                step_num = int(st.get("step", 0)) if st else 0
                tokens_seen = int(st.get("tokens_seen", 0)) if st else 0
                print(
                    f"[poll] step={step_num} tokens={tokens_seen:,} | CU balance={bal} (rate={rate}/hr)",
                    flush=True,
                )
                last_release_step = sync_export_and_release(
                    args.session, last_release_step, push_git=not args.no_git_push
                )
                if not args.no_git_push:
                    git_sync_results(f"step {step_num}")

                if bal is not None and bal <= args.cu_buffer:
                    print(f"[safety] CU balance {bal:.2f} <= {args.cu_buffer:.2f}; stopping gracefully.", flush=True)
                    proc.terminate()
                    break

        rc = proc.wait(timeout=60) if proc else 0
        print(f"[exec] Remote training process exited with code {rc}.", flush=True)
        st = sync_results_and_plot(args.session)
        last_release_step = sync_export_and_release(
            args.session, last_release_step, push_git=not args.no_git_push
        )
        if not args.no_git_push:
            step_lbl = f"final step {st.get('step', 0)}" if st else "final"
            git_sync_results(step_lbl)
        return rc
    finally:
        if not args.keep_session:
            print(f"[cleanup] Stopping Colab session '{args.session}' to prevent idle CU burn...", flush=True)
            run_colab(["stop", "-s", args.session], check=False, timeout=60)


if __name__ == "__main__":
    raise SystemExit(main())
