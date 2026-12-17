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
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "120")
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


def _build_gpu_candidates(gpu_order: list[str]) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
    primary: list[tuple[str, bool]] = []
    fallback: list[tuple[str, bool]] = []
    for raw in gpu_order:
        gpu = raw.strip().upper()
        if not gpu:
            continue
        if gpu == "A100":
            primary.extend([("A100", True), ("A100", False)])
        elif gpu in {"G4", "L4", "H100"}:
            primary.append((gpu, False))
        elif gpu == "T4":
            fallback.extend([("T4", True), ("T4", False)])
        else:
            primary.append((gpu, False))
    return primary, fallback


def _try_provision_candidate(session: str, gpu: str, high_mem: bool) -> bool:
    label = f"{gpu} --high-mem" if high_mem else gpu
    cmd = ["new", "-s", session, "--gpu", gpu]
    if high_mem:
        cmd.append("--high-mem")
    print(f"[supervisor] Attempting to provision Colab --gpu {label} ...", flush=True)
    try:
        res = run_colab(cmd, check=False, timeout=135)
    except subprocess.TimeoutExpired:
        print(f"[supervisor] {label} allocation timed out after 135s; checking sessions...", flush=True)
        chk = run_colab(["sessions"], check=False, timeout=30)
        if session in chk.stdout:
            print(f"[supervisor] Session '{session}' appeared after timeout ({label})!", flush=True)
            return True
        return False
    if res.returncode == 0:
        print(f"[supervisor] Provisioned session '{session}' with {label}!", flush=True)
        return True
    detail = "\n".join(x for x in (res.stdout.strip(), res.stderr.strip()) if x)
    print(f"[supervisor] {label} unavailable:\n{detail}", flush=True)
    return False


def provision_best_gpu(session: str, gpu_order: list[str]) -> str:
    sess_res = run_colab(["sessions"], check=False, timeout=30)
    if session in sess_res.stdout:
        print(f"[supervisor] Reusing existing Colab session '{session}'.", flush=True)
        return "existing"

    primary, fallback = _build_gpu_candidates(gpu_order)
    for attempt in range(1, 3):
        for gpu, high_mem in primary:
            if _try_provision_candidate(session, gpu, high_mem):
                return f"{gpu}{'-highmem' if high_mem else ''}"
        if attempt == 1 and primary:
            print("[supervisor] All primary BF16 GPUs busy/unavailable on pass 1; retrying in 10s...", flush=True)
            time.sleep(10)

    for gpu, high_mem in fallback:
        if _try_provision_candidate(session, gpu, high_mem):
            return f"{gpu}{'-highmem' if high_mem else ''}"

    raise RuntimeError(f"Could not provision any GPU from {gpu_order} on Colab.")


def log_session_details(session: str) -> None:
    st_res = run_colab(["status", "-s", session], check=False, timeout=30)
    if st_res.stdout.strip():
        print(f"[session] Status:\n{st_res.stdout.strip()}", flush=True)
    url_res = run_colab(["url", "-s", session], check=False, timeout=30)
    if url_res.stdout.strip():
        print(f"[session] Colab Web URL: {url_res.stdout.strip()}", flush=True)


def upload_if_exists(session: str, local_path: Path, remote_path: str) -> bool:
    if not local_path.is_file():
        return False
    res = run_colab(["upload", "-s", session, str(local_path), remote_path], check=False, timeout=300)
    return res.returncode == 0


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


def latest_local_export_dir() -> Path | None:
    work_root = REPO_ROOT / "work"
    if not work_root.is_dir():
        return None
    dirs = sorted(
        [p for p in work_root.glob("export_step_*") if p.is_dir() and (p / "trainer_state.json").is_file()],
        key=lambda p: p.name,
    )
    return dirs[-1] if dirs else None


def seed_remote_export(session: str) -> None:
    local_exp = latest_local_export_dir()
    if local_exp is None:
        return
    # Skip if remote already has a checkpoint or export
    probe = Path("/tmp/colab_remote_probe.json")
    if download_if_exists(session, "content/work/checkpoints/latest.json", probe) or download_if_exists(
        session, "content/work/export_latest/trainer_state.json", probe
    ):
        probe.unlink(missing_ok=True)
        return

    print(f"[seed] Uploading local export {local_exp.name} to {session}:content/work/export_latest/ ...", flush=True)
    subprocess.run(
        ["colab", "--auth=adc", "exec", "-s", session, "--timeout", "60"],
        input="import os; os.makedirs('/content/work/export_latest', exist_ok=True)\n",
        cwd=str(REPO_ROOT),
        env=_colab_env(),
        text=True,
        capture_output=True,
        check=False,
    )
    for fpath in sorted(local_exp.iterdir()):
        if fpath.is_file():
            ok = upload_if_exists(session, fpath, f"content/work/export_latest/{fpath.name}")
            if not ok:
                print(f"[seed] Warning: failed to upload {fpath.name}", flush=True)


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


def prune_local_exports(keep: int = 2) -> None:
    work_root = REPO_ROOT / "work"
    if not work_root.is_dir():
        return
    dirs = sorted([p for p in work_root.glob("export_step_*") if p.is_dir()], key=lambda p: p.name)
    for old in dirs[:-max(1, keep)]:
        shutil.rmtree(old, ignore_errors=True)


def should_publish_release(step: int, is_final: bool) -> bool:
    if step <= 0:
        return False
    return is_final or step == 20 or step == 500 or (step % 1000 == 0)


def sync_export_and_release(
    session: str,
    last_export_step: int,
    last_release_step: int,
    push_git: bool,
    is_final: bool = False,
) -> tuple[int, int]:
    probe_state = Path("/tmp/colab_export_trainer_state.json")
    if not download_if_exists(session, "content/work/export_latest/trainer_state.json", probe_state):
        return last_export_step, last_release_step

    state = json.loads(probe_state.read_text(encoding="utf-8"))
    step = int(state.get("step", 0))
    if step <= 0 or (step <= last_export_step and not (is_final and step > last_release_step)):
        return last_export_step, last_release_step

    export_local = REPO_ROOT / "work" / f"export_step_{step:06d}"
    fetched: list[Path] = []
    if step > last_export_step or not export_local.is_dir():
        ls_res = run_colab(["ls", "-s", session, "content/work/export_latest"], check=False, timeout=60)
        if ls_res.returncode != 0:
            return last_export_step, last_release_step

        if export_local.exists():
            shutil.rmtree(export_local)
        export_local.mkdir(parents=True, exist_ok=True)

        files_to_fetch = [
            line.strip()
            for line in ls_res.stdout.splitlines()
            if line.strip() and not line.strip().endswith("/")
        ]
        print(f"[sync] Downloading export_latest (step={step}, {len(files_to_fetch)} files)...", flush=True)
        for fname in files_to_fetch:
            dst = export_local / fname
            if download_if_exists(session, f"content/work/export_latest/{fname}", dst):
                fetched.append(dst)
        last_export_step = step
        prune_local_exports(keep=2)
    else:
        fetched = sorted([p for p in export_local.iterdir() if p.is_file()])

    if push_git and fetched and should_publish_release(step, is_final=is_final) and step > last_release_step:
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
                print(f"[github] Release create warning: {rel.stderr.strip()}", flush=True)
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


def trigger_remote_stop(session: str, proc: subprocess.Popen[str]) -> None:
    stop_tmp = Path("/tmp/COLAB_STOP")
    stop_tmp.write_text("stop\n", encoding="utf-8")
    upload_if_exists(session, stop_tmp, "content/work/STOP")
    stop_tmp.unlink(missing_ok=True)
    deadline = time.time() + 180.0
    while proc.poll() is None and time.time() < deadline:
        time.sleep(5.0)
    if proc.poll() is None:
        proc.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab 1B pre-training supervisor")
    parser.add_argument("--session", default="pretrain1b")
    parser.add_argument("--gpu-order", default="H100,G4,A100,L4,T4")
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--max-hours", type=float, default=22.0)
    parser.add_argument("--max-sessions", type=int, default=5)
    parser.add_argument("--cu-buffer", type=float, default=30.0)
    parser.add_argument("--poll-interval", type=int, default=180)
    parser.add_argument("--no-git-push", action="store_true")
    parser.add_argument("--keep-session", action="store_true")
    args = parser.parse_args()

    adc_path = Path(_colab_env()["GOOGLE_APPLICATION_CREDENTIALS"])
    if not adc_path.is_file():
        print(f"Error: ADC credentials not found at {adc_path}. Complete OAuth first.", file=sys.stderr)
        return 1

    last_export_step = 0
    last_release_step = 0
    gpu_order = args.gpu_order.split(",")

    for session_idx in range(1, args.max_sessions + 1):
        bal, rate, active = parse_usage()
        print(
            f"[usage] Session {session_idx}/{args.max_sessions} start: balance={bal} CU | rate={rate}/hr | active={active}",
            flush=True,
        )
        if bal is not None and bal <= args.cu_buffer:
            print(f"[stop] Balance {bal:.2f} <= safety buffer {args.cu_buffer:.2f}; stopping.", flush=True)
            return 0

        gpu_chosen = provision_best_gpu(args.session, gpu_order)
        log_session_details(args.session)
        proc: subprocess.Popen[str] | None = None
        stop_due_to_cu = False

        try:
            upload_if_exists(args.session, REPO_ROOT / "train_1b.py", "content/train_1b.py")
            seed_remote_export(args.session)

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
                proc = subprocess.Popen(
                    cmd, cwd=str(REPO_ROOT), env=_colab_env(), stdout=lf, stderr=subprocess.STDOUT, text=True
                )

                while proc.poll() is None:
                    sleep_s = 45 if last_release_step < 20 else args.poll_interval
                    time.sleep(sleep_s)
                    bal, rate, _ = parse_usage()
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
                    )
                    if not args.no_git_push:
                        git_sync_results(f"step {step_num}")

                    if bal is not None and bal <= args.cu_buffer:
                        print(
                            f"[safety] CU balance {bal:.2f} <= {args.cu_buffer:.2f}; uploading STOP for clean checkpoint.",
                            flush=True,
                        )
                        stop_due_to_cu = True
                        trigger_remote_stop(args.session, proc)
                        break

            rc = proc.wait(timeout=60) if proc else 0
            print(f"[exec] Remote training process exited with code {rc}.", flush=True)
            st = sync_results_and_plot(args.session)
            final_step = int(st.get("step", 0)) if st else 0
            is_done = final_step >= args.max_steps or stop_due_to_cu
            last_export_step, last_release_step = sync_export_and_release(
                args.session,
                last_export_step,
                last_release_step,
                push_git=not args.no_git_push,
                is_final=is_done,
            )
            if not args.no_git_push:
                step_lbl = f"step {final_step}" if st else "final"
                git_sync_results(step_lbl)
        finally:
            if not args.keep_session:
                print(f"[cleanup] Stopping Colab session '{args.session}' to prevent idle CU burn...", flush=True)
                run_colab(["stop", "-s", args.session], check=False, timeout=60)

        # Decide whether to rotate into next Colab session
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
