#!/usr/bin/env python3
"""Self-contained 1.00B Llama pre-training script with zero-disk Cosmopedia-v2 streaming.

Designed to run identically:
  1. Remotely on Google Colab via `colab --auth=adc exec -s pretrain1b --timeout 0 -f train_1b.py`
  2. Interactively in Google Colab notebooks (with optional Google Drive checkpointing)
  3. Locally on CPU/GPU for unit & resume smoke testing.
"""

import argparse
import contextlib
import copy
import gc
import importlib.util
import inspect
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

# Embedded 1.00B default config (998,311,936 parameters) so `colab exec -f train_1b.py`
# works on a clean Colab runtime without needing separate files uploaded first.
DEFAULT_1B_CONFIG: dict[str, Any] = {
    "model": {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 49152,
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 7424,
        "hidden_act": "silu",
        "max_position_embeddings": 2048,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "mlp_bias": False,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
    },
    "data": {
        "dataset_repo": "HuggingFaceTB/smollm-corpus",
        "subset": "cosmopedia-v2",
        "total_shards": 104,
        "val_shard_idx": 103,
        "val_row_group_idx": 0,
        "val_num_batches": 8,
        "tokenizer_name": "HuggingFaceTB/cosmo2-tokenizer",
        "seq_len": 2048,
        "parquet_batch_rows": 256,
    },
    "train": {
        "seed": 42,
        "global_batch_tokens": 524288,
        "micro_batch_size": 0,
        "lr": 4e-4,
        "min_lr": 4e-5,
        "warmup_steps": 500,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "grad_clip": 1.0,
        "max_steps": 20000,
        "max_tokens": 0,
        "max_hours": 0.0,
        "log_interval": 10,
        "eval_interval": 250,
        "ckpt_interval": 500,
        "ckpt_minutes": 15.0,
        "keep_checkpoints": 2,
        "gradient_checkpointing": "auto",
        "use_liger": True,
        "compile": False,
    },
}

EMERGENCE_PROMPTS: list[str] = [
    "When Mary and John went to the store, John gave a drink to",
    "Textbook Chapter 1: How Photosynthesis Converts Sunlight into Chemical Energy\n\nIntroduction:\n",
    "Question: Why is the sky blue during a clear afternoon? Answer step by step:\n",
    "Once upon a time in a quiet coastal village, a young clockmaker discovered",
    "A Beginner's Guide to Python Generators:\nIn Python, a generator function uses the `yield` keyword to",
    "Summary of Newton's Second Law of Motion:\nForce equals mass times acceleration, which means",
]

_STOP_REQUESTED = False


def _signal_handler(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[signal] Received signal {signum}; will checkpoint and exit cleanly after current step.", flush=True)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name, "").strip().lower()
    if not val:
        return default
    return val in {"1", "true", "yes", "on", "auto"}


def _ensure_dependencies(auto_install: bool, try_liger: bool) -> None:
    core_pkgs = {
        "transformers": "transformers",
        "safetensors": "safetensors",
        "huggingface_hub": "huggingface_hub",
        "pyarrow": "pyarrow",
    }
    missing = [pip_name for mod, pip_name in core_pkgs.items() if importlib.util.find_spec(mod) is None]
    if missing:
        if not auto_install:
            raise RuntimeError(
                f"Missing required packages: {missing}. Pass --auto-install-deps or PRETRAIN_AUTO_INSTALL=1."
            )
        print(f"[deps] Installing missing core packages: {missing} ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
        print("[deps] Core packages installed.", flush=True)

    if auto_install and try_liger and torch.cuda.is_available() and sys.platform.startswith("linux"):
        if importlib.util.find_spec("liger_kernel") is None:
            print("[deps] Installing optional liger-kernel for fused Triton kernels ...", flush=True)
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "liger-kernel"])
                print("[deps] liger-kernel installed.", flush=True)
            except Exception as exc:
                print(f"[deps] liger-kernel install skipped ({exc}); falling back to standard PyTorch.", flush=True)

    if auto_install and torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if vram_gb < 18.0 and importlib.util.find_spec("bitsandbytes") is None:
            print("[deps] Installing bitsandbytes for <18GB VRAM 8-bit AdamW support ...", flush=True)
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
                print("[deps] bitsandbytes installed.", flush=True)
            except Exception as exc:
                print(f"[deps] bitsandbytes install skipped ({exc}).", flush=True)


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_1B_CONFIG)

    env_cfg = os.environ.get("PRETRAIN_CONFIG_JSON", "").strip()
    if env_cfg:
        if env_cfg.startswith("{"):
            cfg = _deep_merge(cfg, json.loads(env_cfg))
        elif Path(env_cfg).is_file():
            cfg = _deep_merge(cfg, json.loads(Path(env_cfg).read_text(encoding="utf-8")))

    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        cfg = _deep_merge(cfg, json.loads(cfg_path.read_text(encoding="utf-8")))

    train_cfg = cfg["train"]
    if args.max_steps is not None:
        train_cfg["max_steps"] = args.max_steps
    elif os.environ.get("PRETRAIN_MAX_STEPS"):
        train_cfg["max_steps"] = int(os.environ["PRETRAIN_MAX_STEPS"])

    if args.max_tokens is not None:
        train_cfg["max_tokens"] = args.max_tokens
    elif os.environ.get("PRETRAIN_MAX_TOKENS"):
        train_cfg["max_tokens"] = int(os.environ["PRETRAIN_MAX_TOKENS"])

    if args.max_hours is not None:
        train_cfg["max_hours"] = args.max_hours
    elif os.environ.get("PRETRAIN_MAX_HOURS"):
        train_cfg["max_hours"] = float(os.environ["PRETRAIN_MAX_HOURS"])

    if args.micro_batch_size is not None:
        train_cfg["micro_batch_size"] = args.micro_batch_size
    elif os.environ.get("PRETRAIN_MICRO_BATCH_SIZE"):
        train_cfg["micro_batch_size"] = int(os.environ["PRETRAIN_MICRO_BATCH_SIZE"])

    if args.compile or _env_flag("PRETRAIN_COMPILE"):
        train_cfg["compile"] = True
    if args.log_interval is not None:
        train_cfg["log_interval"] = args.log_interval
    elif os.environ.get("PRETRAIN_LOG_INTERVAL"):
        train_cfg["log_interval"] = int(os.environ["PRETRAIN_LOG_INTERVAL"])
    if args.eval_interval is not None:
        train_cfg["eval_interval"] = args.eval_interval
    elif os.environ.get("PRETRAIN_EVAL_INTERVAL"):
        train_cfg["eval_interval"] = int(os.environ["PRETRAIN_EVAL_INTERVAL"])
    if args.ckpt_interval is not None:
        train_cfg["ckpt_interval"] = args.ckpt_interval
    elif os.environ.get("PRETRAIN_CKPT_INTERVAL"):
        train_cfg["ckpt_interval"] = int(os.environ["PRETRAIN_CKPT_INTERVAL"])
    if args.ckpt_minutes is not None:
        train_cfg["ckpt_minutes"] = args.ckpt_minutes
    elif os.environ.get("PRETRAIN_CKPT_MINUTES"):
        train_cfg["ckpt_minutes"] = float(os.environ["PRETRAIN_CKPT_MINUTES"])
    if getattr(args, "hf_repo", None):
        train_cfg["hf_repo"] = args.hf_repo.strip()
    elif os.environ.get("PRETRAIN_HF_REPO"):
        train_cfg["hf_repo"] = os.environ["PRETRAIN_HF_REPO"].strip()
    if getattr(args, "hf_squash_every", None) is not None:
        train_cfg["hf_squash_every"] = args.hf_squash_every
    elif os.environ.get("PRETRAIN_HF_SQUASH_EVERY"):
        train_cfg["hf_squash_every"] = int(os.environ["PRETRAIN_HF_SQUASH_EVERY"])
    if getattr(args, "hf_milestone_interval", None) is not None:
        train_cfg["hf_milestone_interval"] = args.hf_milestone_interval
    elif os.environ.get("PRETRAIN_HF_MILESTONE_INTERVAL"):
        train_cfg["hf_milestone_interval"] = int(os.environ["PRETRAIN_HF_MILESTONE_INTERVAL"])
    if getattr(args, "decay_start_step", None) is not None:
        train_cfg["decay_start_step"] = args.decay_start_step
    elif os.environ.get("PRETRAIN_DECAY_START_STEP"):
        train_cfg["decay_start_step"] = int(os.environ["PRETRAIN_DECAY_START_STEP"])
    if getattr(args, "re_warmup_steps", None) is not None:
        train_cfg["re_warmup_steps"] = args.re_warmup_steps
    elif os.environ.get("PRETRAIN_RE_WARMUP_STEPS"):
        train_cfg["re_warmup_steps"] = int(os.environ["PRETRAIN_RE_WARMUP_STEPS"])
    if getattr(args, "min_lr", None) is not None:
        train_cfg["min_lr"] = args.min_lr
    elif os.environ.get("PRETRAIN_MIN_LR"):
        train_cfg["min_lr"] = float(os.environ["PRETRAIN_MIN_LR"])

    return cfg


def resolve_work_dir(cli_work_dir: str | None) -> Path:
    if cli_work_dir:
        return Path(cli_work_dir)
    if os.environ.get("PRETRAIN_WORK_DIR"):
        return Path(os.environ["PRETRAIN_WORK_DIR"])
    if Path("/content").is_dir():
        return Path("/content/work")
    return Path("./work")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


class CosmopediaParquetStreamer:
    """Streams Cosmopedia-v2 Parquet shards via HTTP range reads with exact row-group resume."""

    def __init__(
        self,
        dataset_repo: str,
        subset: str,
        total_shards: int,
        val_shard_idx: int,
        tokenizer: Any,
        seq_len: int,
        parquet_batch_rows: int = 256,
        cursor: dict[str, Any] | None = None,
        token_buffer: list[int] | None = None,
    ) -> None:
        self.dataset_repo = dataset_repo
        self.subset = subset
        self.total_shards = total_shards
        self.val_shard_idx = val_shard_idx
        self.train_shards = [i for i in range(total_shards) if i != val_shard_idx]
        self.tokenizer = tokenizer
        self.eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
        self.seq_len = seq_len
        self.parquet_batch_rows = parquet_batch_rows

        self.cursor: dict[str, int] = {
            "epoch": int(cursor.get("epoch", 0)) if cursor else 0,
            "shard_idx": int(cursor.get("shard_idx", self.train_shards[0])) if cursor else self.train_shards[0],
            "row_group_idx": int(cursor.get("row_group_idx", 0)) if cursor else 0,
            "row_in_rg": int(cursor.get("row_in_rg", 0)) if cursor else 0,
        }
        self.token_buffer: list[int] = list(token_buffer) if token_buffer else []
        self._iter: Iterator[tuple[torch.Tensor, torch.Tensor]] | None = None

    def _shard_path(self, shard_idx: int) -> str:
        return (
            f"datasets/{self.dataset_repo}/{self.subset}/"
            f"train-{shard_idx:05d}-of-{self.total_shards:05d}.parquet"
        )

    def _sequence_generator(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem

        chunk_len = self.seq_len + 1
        while True:
            shard_pos = self.train_shards.index(self.cursor["shard_idx"])
            for s_idx in self.train_shards[shard_pos:]:
                self.cursor["shard_idx"] = s_idx
                path = self._shard_path(s_idx)

                attempt = 0
                while True:
                    try:
                        fs = HfFileSystem()
                        with fs.open(path, "rb") as f:
                            pf = pq.ParquetFile(f)
                            num_rgs = pf.num_row_groups
                            while self.cursor["row_group_idx"] < num_rgs:
                                rg = self.cursor["row_group_idx"]
                                rg_rows = pf.metadata.row_group(rg).num_rows
                                if self.cursor["row_in_rg"] >= rg_rows:
                                    self.cursor["row_group_idx"] += 1
                                    self.cursor["row_in_rg"] = 0
                                    continue

                                row_offset = 0
                                for batch in pf.iter_batches(
                                    batch_size=self.parquet_batch_rows,
                                    row_groups=[rg],
                                    columns=["text"],
                                ):
                                    texts = batch.column("text").to_pylist()
                                    n_rows = len(texts)
                                    if row_offset + n_rows <= self.cursor["row_in_rg"]:
                                        row_offset += n_rows
                                        continue

                                    start_in_batch = max(0, self.cursor["row_in_rg"] - row_offset)
                                    slice_texts = [t for t in texts[start_in_batch:] if t]
                                    if slice_texts:
                                        encoded = self.tokenizer(
                                            slice_texts,
                                            add_special_tokens=False,
                                            truncation=False,
                                        )["input_ids"]
                                        for ids in encoded:
                                            self.token_buffer.extend(ids)
                                            self.token_buffer.append(self.eos_id)

                                    row_offset += n_rows
                                    self.cursor["row_in_rg"] = row_offset

                                    while len(self.token_buffer) >= chunk_len:
                                        chunk = self.token_buffer[:chunk_len]
                                        del self.token_buffer[:chunk_len]
                                        arr = torch.tensor(chunk, dtype=torch.long)
                                        yield arr[:-1], arr[1:]

                                self.cursor["row_group_idx"] += 1
                                self.cursor["row_in_rg"] = 0
                        break
                    except Exception as exc:
                        attempt += 1
                        if attempt > 5:
                            raise RuntimeError(
                                f"Failed streaming {path} at cursor {self.cursor} after 5 retries: {exc}"
                            ) from exc
                        wait_s = min(60, 2**attempt)
                        print(
                            f"[data] Transient stream error on shard {s_idx} rg {self.cursor['row_group_idx']}: "
                            f"{exc}. Retrying in {wait_s}s (attempt {attempt}/5)...",
                            flush=True,
                        )
                        time.sleep(wait_s)

                self.cursor["row_group_idx"] = 0
                self.cursor["row_in_rg"] = 0

            self.cursor["epoch"] += 1
            self.cursor["shard_idx"] = self.train_shards[0]
            self.cursor["row_group_idx"] = 0
            self.cursor["row_in_rg"] = 0

    def next_microbatch(self, micro_batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._iter is None:
            self._iter = self._sequence_generator()
        xs, ys = [], []
        for _ in range(micro_batch_size):
            x, y = next(self._iter)
            xs.append(x)
            ys.append(y)
        return torch.stack(xs, dim=0), torch.stack(ys, dim=0)

    def state_dict(self) -> dict[str, Any]:
        return {
            "cursor": copy.deepcopy(self.cursor),
            "token_buffer": list(self.token_buffer),
        }


def build_validation_batches(
    cfg: dict[str, Any],
    tokenizer: Any,
    micro_batch_size: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    dcfg = cfg["data"]
    seq_len = int(dcfg["seq_len"])
    chunk_len = seq_len + 1
    num_batches = int(dcfg.get("val_num_batches", 8))
    needed_seqs = num_batches * micro_batch_size
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)

    path = (
        f"datasets/{dcfg['dataset_repo']}/{dcfg['subset']}/"
        f"train-{int(dcfg['val_shard_idx']):05d}-of-{int(dcfg['total_shards']):05d}.parquet"
    )
    rg = int(dcfg.get("val_row_group_idx", 0))

    token_buf: list[int] = []
    seqs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for attempt in range(1, 6):
        try:
            fs = HfFileSystem()
            with fs.open(path, "rb") as f:
                pf = pq.ParquetFile(f)
                for batch in pf.iter_batches(
                    batch_size=int(dcfg.get("parquet_batch_rows", 256)),
                    row_groups=[rg],
                    columns=["text"],
                ):
                    texts = [t for t in batch.column("text").to_pylist() if t]
                    if texts:
                        encoded = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
                        for ids in encoded:
                            token_buf.extend(ids)
                            token_buf.append(eos_id)
                    while len(token_buf) >= chunk_len and len(seqs) < needed_seqs:
                        chunk = token_buf[:chunk_len]
                        del token_buf[:chunk_len]
                        arr = torch.tensor(chunk, dtype=torch.long)
                        seqs.append((arr[:-1], arr[1:]))
                    if len(seqs) >= needed_seqs:
                        break
            break
        except Exception as exc:
            if attempt == 5:
                raise
            wait_s = min(30, 2**attempt)
            print(f"[val] Retry {attempt}/5 fetching validation shard: {exc}", flush=True)
            time.sleep(wait_s)

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i in range(0, len(seqs) - micro_batch_size + 1, micro_batch_size):
        xs = torch.stack([s[0] for s in seqs[i : i + micro_batch_size]], dim=0)
        ys = torch.stack([s[1] for s in seqs[i : i + micro_batch_size]], dim=0)
        batches.append((xs, ys))
    return batches


def build_llama_config(cfg: dict[str, Any]) -> Any:
    from transformers import LlamaConfig

    return LlamaConfig(**cfg["model"])


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def apply_depth_scaled_init(model: torch.nn.Module, initializer_range: float, num_layers: int) -> None:
    resid_std = initializer_range / math.sqrt(2.0 * max(1, num_layers))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                torch.nn.init.normal_(param, mean=0.0, std=resid_std)


def try_enable_liger(use_liger: bool, device: torch.device, dtype: torch.dtype, master_fp32: bool = True) -> str:
    if not use_liger or device.type != "cuda":
        return "disabled"
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_llama
        import transformers.models.llama.modeling_llama as modeling_llama
        from transformers import LlamaConfig, LlamaForCausalLM
    except Exception as exc:
        print(f"[liger] Unavailable ({exc}); using standard PyTorch Llama.", flush=True)
        return "unavailable"

    saved_attrs = {
        k: getattr(modeling_llama, k)
        for k in ("LlamaRMSNorm", "LlamaMLP", "apply_rotary_pos_emb", "LlamaForCausalLM")
        if hasattr(modeling_llama, k)
    }
    saved_forward = modeling_llama.LlamaForCausalLM.forward

    sig = inspect.signature(apply_liger_kernel_to_llama)
    candidates = []
    if "fused_linear_cross_entropy" in sig.parameters:
        candidates.append(
            {
                k: v
                for k, v in {
                    "rope": True,
                    "swiglu": True,
                    "rms_norm": True,
                    "cross_entropy": False,
                    "fused_linear_cross_entropy": True,
                }.items()
                if k in sig.parameters
            }
        )
        candidates.append(
            {
                k: v
                for k, v in {
                    "rope": True,
                    "swiglu": True,
                    "rms_norm": True,
                    "cross_entropy": True,
                    "fused_linear_cross_entropy": False,
                }.items()
                if k in sig.parameters
            }
        )
    else:
        candidates.append(
            {
                k: v
                for k, v in {"rope": True, "swiglu": True, "rms_norm": True, "cross_entropy": True}.items()
                if k in sig.parameters
            }
        )

    probe_cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    for kw in candidates:
        try:
            apply_liger_kernel_to_llama(**kw)
            probe = LlamaForCausalLM(probe_cfg)
            probe = probe.to(device=device) if master_fp32 else probe.to(device=device, dtype=dtype)
            x = torch.randint(0, 256, (1, 16), device=device)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = probe(input_ids=x, labels=x)
            out.loss.backward()
            del probe, out, x
            torch.cuda.empty_cache()
            mode = "fused_ce" if kw.get("fused_linear_cross_entropy") else "ce"
            print(f"[liger] Enabled Liger Kernel ({mode}: {kw}).", flush=True)
            return mode
        except Exception as exc:
            print(f"[liger] Probe failed for {kw}: {exc}", flush=True)
            torch.cuda.empty_cache()

    for k, v in saved_attrs.items():
        setattr(modeling_llama, k, v)
    modeling_llama.LlamaForCausalLM.forward = saved_forward
    return "fallback_pytorch"


_XLA_AUTOCAST_OK: bool | None = None


def _get_xla_module() -> tuple[Any, Any]:
    import torch_xla
    import torch_xla.core.xla_model as xm

    return torch_xla, xm


def _detect_tpu() -> bool:
    if torch.cuda.is_available():
        return False
    if importlib.util.find_spec("torch_xla") is None:
        return False
    if any(os.environ.get(k) for k in ("COLAB_TPU_ADDR", "TPU_NAME", "PJRT_DEVICE", "XRT_TPU_CONFIG")):
        return True
    if Path("/dev/vfio/0").exists() or Path("/dev/accel0").exists():
        return True
    try:
        torch_xla, xm = _get_xla_module()
        dev = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
        return "xla" in str(dev).lower()
    except Exception:
        return False


def _autocast_ctx(device: torch.device, dtype: torch.dtype, is_xla: bool = False) -> Any:
    global _XLA_AUTOCAST_OK
    if is_xla:
        if _XLA_AUTOCAST_OK is None:
            try:
                with torch.amp.autocast("xla", dtype=dtype):
                    pass
                _XLA_AUTOCAST_OK = True
            except Exception:
                _XLA_AUTOCAST_OK = False
        if _XLA_AUTOCAST_OK:
            return torch.amp.autocast("xla", dtype=dtype)
        return contextlib.nullcontext()
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def _to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


def select_hardware_plan(cfg: dict[str, Any]) -> dict[str, Any]:
    tcfg = cfg["train"]
    seq_len = int(cfg["data"]["seq_len"])
    req_mbs = int(tcfg.get("micro_batch_size", 0))
    req_gc = str(tcfg.get("gradient_checkpointing", "auto")).lower()

    use_8bit_adam = False
    is_xla = False
    if torch.cuda.is_available():
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1e9
        sm_major, sm_minor = torch.cuda.get_device_capability(0)
        if vram_gb >= 18.0:
            master_fp32 = True
        elif importlib.util.find_spec("bitsandbytes") is not None:
            master_fp32 = True
            use_8bit_adam = True
        else:
            master_fp32 = False

        if sm_major >= 8:
            dtype = torch.bfloat16
            use_scaler = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            dtype = torch.float16
            use_scaler = master_fp32

        if req_mbs > 0:
            mbs = req_mbs
        elif vram_gb >= 70.0:
            mbs = 16
        elif vram_gb >= 35.0:
            mbs = 8
        elif vram_gb >= 18.0:
            mbs = 4
        else:
            mbs = 1

        if req_gc in {"on", "true", "1"}:
            grad_ckpt = True
        elif req_gc in {"off", "false", "0"}:
            grad_ckpt = False
        else:
            grad_ckpt = vram_gb < 70.0

        hw_name = f"{props.name} ({vram_gb:.1f} GB, SM {sm_major}.{sm_minor})"
    elif _detect_tpu():
        torch_xla, xm = _get_xla_module()
        device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
        is_xla = True
        dtype = torch.bfloat16
        use_scaler = False
        use_8bit_adam = False

        hbm_gb = 32.0
        try:
            info = xm.get_memory_info(device)
            if isinstance(info, dict) and info.get("bytes_limit"):
                hbm_gb = float(info["bytes_limit"]) / 1e9
        except Exception:
            hbm_gb = 32.0

        if hbm_gb >= 24.0:
            master_fp32 = True
            mbs = req_mbs if req_mbs > 0 else 4
        else:
            master_fp32 = False
            mbs = req_mbs if req_mbs > 0 else 2

        if req_gc in {"off", "false", "0"}:
            grad_ckpt = False
        else:
            grad_ckpt = True

        hw_name = f"TPU/XLA ({hbm_gb:.1f} GB HBM)"
    else:
        device = torch.device("cpu")
        dtype = torch.float32
        master_fp32 = True
        use_scaler = False
        mbs = req_mbs if req_mbs > 0 else 1
        grad_ckpt = req_gc in {"on", "true", "1"}
        hw_name = f"CPU ({os.cpu_count() or 1} cores)"

    return {
        "device": device,
        "dtype": dtype,
        "master_fp32": master_fp32,
        "use_8bit_adam": use_8bit_adam,
        "use_scaler": use_scaler,
        "micro_batch_size": mbs,
        "grad_ckpt": grad_ckpt,
        "seq_len": seq_len,
        "hw_name": hw_name,
        "is_xla": is_xla,
    }


def get_wsd_lr(
    step: int,
    max_steps: int,
    warmup_steps: int,
    lr: float,
    min_lr: float,
    decay_start_step: int = 0,
) -> float:
    if step <= warmup_steps and warmup_steps > 0:
        return lr * max(1, step) / float(warmup_steps)
    decay_start = decay_start_step if decay_start_step > 0 else max(warmup_steps, int(0.85 * max_steps))
    if step <= decay_start:
        return lr
    denom = max(1, max_steps - decay_start)
    progress = min(1.0, (step - decay_start) / float(denom))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine


def build_optimizer(
    model: torch.nn.Module,
    cfg: dict[str, Any],
    device: torch.device,
    use_8bit_adam: bool = False,
) -> torch.optim.Optimizer:
    tcfg = cfg["train"]
    decay_params = []
    nodecay_params = []
    seen = set()
    for _name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": float(tcfg["weight_decay"])},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    kwargs: dict[str, Any] = {
        "lr": float(tcfg["lr"]),
        "betas": (float(tcfg.get("beta1", 0.9)), float(tcfg.get("beta2", 0.95))),
        "eps": float(tcfg.get("eps", 1e-8)),
    }
    if use_8bit_adam:
        import bitsandbytes as bnb

        print("[optim] Using bitsandbytes AdamW8bit.", flush=True)
        return bnb.optim.AdamW8bit(groups, **kwargs)
    if device.type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(groups, **kwargs)
    except Exception:
        kwargs.pop("fused", None)
        return torch.optim.AdamW(groups, **kwargs)


def run_memory_probe(
    model: torch.nn.Module,
    plan: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int,
    seq_len: int,
) -> int:
    is_xla = bool(plan.get("is_xla", False))
    if device.type != "cuda" and not is_xla:
        return plan["micro_batch_size"]

    mbs = plan["micro_batch_size"]
    while True:
        try:
            x = torch.randint(0, vocab_size, (mbs, seq_len), device=device)
            with _autocast_ctx(device, dtype, is_xla=is_xla):
                out = model(input_ids=x, labels=x)
                loss = out.loss
            loss.backward()
            if is_xla:
                _, xm = _get_xla_module()
                xm.mark_step()
            model.zero_grad(set_to_none=not is_xla)
            del x, out, loss
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return mbs
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and not isinstance(exc, torch.OutOfMemoryError):
                msg = str(exc).lower()
                if "out of memory" not in msg and "resource exhausted" not in msg:
                    raise
            model.zero_grad(set_to_none=not is_xla)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if not plan["grad_ckpt"]:
                plan["grad_ckpt"] = True
                model.gradient_checkpointing_enable()
                model.config.use_cache = False
                print(f"[probe] OOM at mbs={mbs}; enabling gradient checkpointing and retrying.", flush=True)
            elif mbs > 1:
                mbs = max(1, mbs // 2)
                print(f"[probe] OOM; halving micro_batch_size to {mbs}.", flush=True)
            else:
                raise


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    is_xla: bool = False,
) -> tuple[float, float]:
    model.eval()
    if is_xla:
        _, xm = _get_xla_module()
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        for x, y in val_batches:
            x = x.to(device)
            y = y.to(device)
            with _autocast_ctx(device, dtype, is_xla=True):
                out = model(input_ids=x, labels=y)
            total_loss = total_loss + out.loss.detach().to(torch.float32)
            xm.mark_step()
        val_loss = float(total_loss.cpu()) / max(1, len(val_batches))
    else:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        losses = []
        for x, y in val_batches:
            for i in range(x.shape[0]):
                xi = x[i : i + 1].to(device, non_blocking=True)
                yi = y[i : i + 1].to(device, non_blocking=True)
                with _autocast_ctx(device, dtype, is_xla=False):
                    out = model(input_ids=xi, labels=yi, use_cache=False)
                losses.append(float(out.loss.detach().cpu()))
                del xi, yi, out
        val_loss = sum(losses) / max(1, len(losses))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    model.train()
    val_ppl = math.exp(min(20.0, val_loss))
    return val_loss, val_ppl


@torch.no_grad()
def generate_samples(
    model: torch.nn.Module,
    tokenizer: Any,
    device: torch.device,
    dtype: torch.dtype,
    step: int,
    tokens_seen: int,
    max_new_tokens: int = 64,
    is_xla: bool = False,
) -> list[dict[str, Any]]:
    raw_model = getattr(model, "_orig_mod", model)
    was_gc = False
    if is_xla:
        from transformers import LlamaForCausalLM

        _, xm = _get_xla_module()
        xm.mark_step()
        gen_device = torch.device("cpu")
        gen_model = LlamaForCausalLM(copy.deepcopy(raw_model.config))
        gen_model.config.use_cache = True
        cpu_sd = {k: v.detach().to(device="cpu", dtype=torch.float32) for k, v in raw_model.state_dict().items()}
        gen_model.load_state_dict(cpu_sd)
        del cpu_sd
        gen_model.eval()
    else:
        gen_device = device
        gen_model = model
        gen_model.eval()
        was_gc = getattr(gen_model, "is_gradient_checkpointing", False)
        if was_gc:
            gen_model.gradient_checkpointing_disable()
        if gen_device.type == "cuda":
            torch.cuda.empty_cache()

    samples: list[dict[str, Any]] = []
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    for idx, prompt in enumerate(EMERGENCE_PROMPTS):
        enc = tokenizer(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to(gen_device)
        if not is_xla and gen_device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=dtype):
                gen = gen_model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=eos_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
        else:
            gen = gen_model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=eos_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
        comp = tokenizer.decode(gen[0][input_ids.shape[1] :], skip_special_tokens=True)
        del enc, input_ids, gen
        samples.append(
            {
                "step": step,
                "tokens_seen": tokens_seen,
                "prompt_id": idx,
                "prompt": prompt,
                "completion": comp,
            }
        )

    if is_xla:
        del gen_model
        gc.collect()
    else:
        if was_gc:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
        model.train()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return samples


def _rng_state_dict() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _get_optimizer_step(optimizer: torch.optim.Optimizer) -> int:
    max_step = 0
    for st in optimizer.state.values():
        if not isinstance(st, dict) or "step" not in st:
            continue
        val = st["step"]
        try:
            s = int(val.item()) if isinstance(val, torch.Tensor) else int(val)
            if s > max_step:
                max_step = s
        except Exception:
            continue
    return max_step


class HFHubCheckpointSyncer:
    """Background non-blocking Hugging Face Hub syncer for private checkpoint & log backup."""

    def __init__(
        self,
        repo_id: str,
        work_dir: Path,
        squash_every: int = 4,
        milestone_interval: int = 1000,
    ) -> None:
        self.repo_id = (repo_id or "").strip()
        self.work_dir = work_dir
        self.squash_every = max(0, int(squash_every))
        self.milestone_interval = max(0, int(milestone_interval))
        self._token = os.environ.get("HF_TOKEN", "").strip()
        self._repo_ready = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_enabled(self) -> bool:
        return bool(self.repo_id and self._token)

    def get_remote_step(self) -> int:
        if not self.is_enabled:
            return 0
        try:
            from huggingface_hub import hf_hub_download

            meta_path = hf_hub_download(
                repo_id=self.repo_id,
                filename="trainer_state.json",
                repo_type="model",
                token=self._token,
                force_download=True,
            )
            data = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            return int(data.get("step", 0))
        except Exception:
            return 0

    def pull_logs_if_missing(self) -> None:
        if not self.is_enabled:
            return
        self.work_dir.mkdir(parents=True, exist_ok=True)
        for name in ("metrics.jsonl", "eval_samples.jsonl"):
            local_dst = self.work_dir / name
            if local_dst.is_file() and local_dst.stat().st_size > 0:
                continue
            try:
                from huggingface_hub import hf_hub_download

                dl = hf_hub_download(
                    repo_id=self.repo_id,
                    filename=f"logs/{name}",
                    repo_type="model",
                    token=self._token,
                    force_download=True,
                )
                shutil.copy2(dl, local_dst)
                print(f"[hf] Restored logs/{name} -> {local_dst}", flush=True)
            except Exception:
                continue

    def pull_latest_export_if_newer(self, export_dir: Path) -> int:
        local_step = 0
        local_state = export_dir / "trainer_state.json"
        if local_state.is_file():
            try:
                local_step = int(json.loads(local_state.read_text(encoding="utf-8")).get("step", 0))
            except Exception:
                local_step = 0
        if not self.is_enabled:
            return local_step

        hf_step = self.get_remote_step()
        if hf_step <= local_step:
            return local_step

        tmp_dir = self.work_dir / ".export_hf_pull.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=self.repo_id,
                repo_type="model",
                local_dir=str(tmp_dir),
                token=self._token,
                ignore_patterns=["logs/*", "code/*", ".gitattributes", "README.md"],
            )
            if not (tmp_dir / "trainer_state.json").is_file():
                raise RuntimeError("Downloaded HF snapshot missing trainer_state.json")
            if export_dir.exists():
                shutil.rmtree(export_dir)
            tmp_dir.rename(export_dir)
            print(f"[hf] Pulled newer checkpoint step={hf_step} from {self.repo_id} -> {export_dir}", flush=True)
            self.pull_logs_if_missing()
            return hf_step
        except Exception as exc:
            print(f"[hf] Warning: failed to pull step={hf_step} from {self.repo_id}: {type(exc).__name__}: {exc}", flush=True)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return local_step

    def enqueue_upload(self, export_dir: Path, step: int, tokens_seen: int, is_final: bool = False) -> None:
        if not self.is_enabled or not (export_dir / "trainer_state.json").is_file():
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                if not is_final:
                    print(f"[hf] Previous HF upload still active; deferring step {step} sync.", flush=True)
                    return
                prev_thread = self._thread
            else:
                prev_thread = None
        if prev_thread is not None:
            prev_thread.join(timeout=600.0)

        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                print(f"[hf] Previous HF upload still active after join; deferring step {step} sync.", flush=True)
                return
            stage_dir = self.work_dir / ".hf_upload_stage"
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            stage_dir.mkdir(parents=True, exist_ok=True)
            for item in export_dir.iterdir():
                if not item.is_file():
                    continue
                dst = stage_dir / item.name
                try:
                    os.link(item, dst)
                except OSError:
                    shutil.copy2(item, dst)
            stage_logs = stage_dir / "logs"
            stage_logs.mkdir(parents=True, exist_ok=True)
            for log_name in ("metrics.jsonl", "eval_samples.jsonl", "status.json"):
                src = self.work_dir / log_name
                if src.is_file():
                    shutil.copy2(src, stage_logs / log_name)
            self._thread = threading.Thread(
                target=self._upload_worker,
                args=(stage_dir, step, tokens_seen, is_final),
                daemon=True,
            )
            self._thread.start()

    def _upload_worker(self, stage_dir: Path, step: int, tokens_seen: int, is_final: bool) -> None:
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=self._token)
            if not self._repo_ready:
                api.create_repo(repo_id=self.repo_id, repo_type="model", private=True, exist_ok=True)
                self._repo_ready = True
            t0 = time.time()
            api.upload_folder(
                folder_path=str(stage_dir),
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=f"Checkpoint step {step:06d} ({tokens_seen:,} tokens)",
            )
            dt = time.time() - t0
            print(f"[hf] Uploaded step {step} ({tokens_seen:,} tokens) -> {self.repo_id} in {dt:.1f}s", flush=True)
            is_milestone = bool(
                step > 0 and (is_final or (self.milestone_interval > 0 and step % self.milestone_interval == 0))
            )
            should_squash = False
            if self.squash_every > 0:
                if is_milestone:
                    should_squash = True
                else:
                    try:
                        n_commits = len(api.list_repo_commits(repo_id=self.repo_id, repo_type="model"))
                        should_squash = n_commits >= (self.squash_every + 1)
                    except Exception:
                        should_squash = False
            if should_squash:
                try:
                    api.super_squash_history(
                        repo_id=self.repo_id,
                        branch="main",
                        repo_type="model",
                        commit_message=f"Squashed checkpoint history at step {step:06d} ({tokens_seen:,} tokens)",
                    )
                    print(f"[hf] Squashed HF repo history at step {step} -> single commit (~2.2 GB active)", flush=True)
                except Exception as sq_exc:
                    print(f"[hf] Warning: super_squash_history skipped: {type(sq_exc).__name__}: {sq_exc}", flush=True)
            if is_milestone:
                try:
                    api.create_tag(
                        repo_id=self.repo_id,
                        tag=f"step-{step:06d}",
                        repo_type="model",
                        exist_ok=True,
                    )
                    print(f"[hf] Tagged milestone step-{step:06d} on {self.repo_id}", flush=True)
                except Exception:
                    pass
        except Exception as exc:
            print(f"[hf] Warning: upload failed at step {step}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    def wait(self, timeout: float = 600.0) -> None:
        with self._lock:
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)


def save_checkpoint_and_export(
    work_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    tokenizer: Any,
    streamer: CosmopediaParquetStreamer,
    cfg: dict[str, Any],
    step: int,
    tokens_seen: int,
    keep_checkpoints: int,
    device: torch.device,
    is_xla: bool = False,
) -> None:
    ckpt_root = work_dir / "checkpoints"
    ckpt_dir = ckpt_root / f"step_{step:06d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if is_xla:
        _, xm = _get_xla_module()
        xm.mark_step()

    raw_model = getattr(model, "_orig_mod", model)
    model_sd = _to_cpu(raw_model.state_dict())
    torch.save(model_sd, ckpt_dir / "model.pt")
    torch.save(_to_cpu(optimizer.state_dict()), ckpt_dir / "optimizer.pt")
    if scaler is not None:
        torch.save(_to_cpu(scaler.state_dict()), ckpt_dir / "scaler.pt")
    torch.save(_rng_state_dict(), ckpt_dir / "rng_state.pt")

    trainer_state = {
        "step": step,
        "tokens_seen": tokens_seen,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "streamer": streamer.state_dict(),
        "config": cfg,
    }
    atomic_write_json(ckpt_dir / "trainer_state.json", trainer_state)
    atomic_write_json(
        ckpt_root / "latest.json",
        {"step": step, "tokens_seen": tokens_seen, "path": str(ckpt_dir)},
    )

    # Prune old checkpoints beyond keep_checkpoints
    existing = sorted(
        [p for p in ckpt_root.glob("step_*") if p.is_dir()],
        key=lambda p: p.name,
    )
    for old in existing[:-max(1, keep_checkpoints)]:
        shutil.rmtree(old, ignore_errors=True)

    # Export clean inference-ready HF sharded safetensors (<= 200MB shards)
    export_tmp = work_dir / "export_tmp"
    export_dir = work_dir / "export_latest"
    if export_tmp.exists():
        shutil.rmtree(export_tmp)
    export_tmp.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda" or is_xla:
        raw_model.config.torch_dtype = "bfloat16"
        sd = {k: v.to(torch.bfloat16) for k, v in model_sd.items()}
        raw_model.save_pretrained(
            export_tmp,
            state_dict=sd,
            max_shard_size="200MB",
            safe_serialization=True,
        )
        del sd
    else:
        raw_model.save_pretrained(
            export_tmp,
            state_dict=model_sd,
            max_shard_size="200MB",
            safe_serialization=True,
        )
    del model_sd

    tokenizer.save_pretrained(export_tmp)
    atomic_write_json(
        export_tmp / "trainer_state.json",
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "timestamp": trainer_state["timestamp"],
            "cursor": trainer_state["streamer"]["cursor"],
        },
    )

    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_tmp.rename(export_dir)
    gc.collect()
    print(f"[ckpt] Saved step {step} ({tokens_seen:,} tokens) -> {ckpt_dir} & {export_dir}", flush=True)


def try_load_checkpoint(
    work_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    is_xla: bool = False,
) -> dict[str, Any] | None:
    latest_file = work_dir / "checkpoints" / "latest.json"
    if not latest_file.is_file():
        export_dir = work_dir / "export_latest"
        export_state_file = export_dir / "trainer_state.json"
        if export_state_file.is_file():
            from transformers import LlamaForCausalLM

            raw_model = getattr(model, "_orig_mod", model)
            loaded = LlamaForCausalLM.from_pretrained(export_dir)
            raw_model.load_state_dict(loaded.state_dict())
            del loaded
            if is_xla:
                _, xm = _get_xla_module()
                xm.mark_step()
            meta = json.loads(export_state_file.read_text(encoding="utf-8"))
            print(
                f"[resume] Seeded weights from {export_dir} step={meta['step']} "
                f"tokens_seen={meta['tokens_seen']:,} cursor={meta['cursor']}",
                flush=True,
            )
            return {
                "step": int(meta["step"]),
                "tokens_seen": int(meta["tokens_seen"]),
                "streamer": {"cursor": meta["cursor"], "token_buffer": []},
                "weights_only": True,
            }
        return None
    meta = json.loads(latest_file.read_text(encoding="utf-8"))
    ckpt_dir = Path(meta["path"])
    if not ckpt_dir.is_dir():
        ckpt_dir = work_dir / "checkpoints" / f"step_{int(meta['step']):06d}"
    if not (ckpt_dir / "trainer_state.json").is_file():
        return None

    raw_model = getattr(model, "_orig_mod", model)
    model_sd = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
    raw_model.load_state_dict(model_sd)
    del model_sd
    weights_only = False
    try:
        opt_sd = torch.load(ckpt_dir / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(opt_sd)
        del opt_sd
    except Exception as exc:
        weights_only = True
        print(f"[resume] Warning: could not restore optimizer state ({exc}); continuing with fresh optimizer.", flush=True)
    if scaler is not None and (ckpt_dir / "scaler.pt").is_file():
        try:
            scaler_sd = torch.load(ckpt_dir / "scaler.pt", map_location="cpu", weights_only=True)
            scaler.load_state_dict(scaler_sd)
            del scaler_sd
        except Exception as exc:
            print(f"[resume] Warning: could not restore scaler state ({exc}).", flush=True)
    if (ckpt_dir / "rng_state.pt").is_file():
        _restore_rng_state(torch.load(ckpt_dir / "rng_state.pt", map_location="cpu", weights_only=False))
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if is_xla:
        _, xm = _get_xla_module()
        xm.mark_step()

    state = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
    if weights_only:
        state["weights_only"] = True
    print(
        f"[resume] Loaded checkpoint step={state['step']} tokens_seen={state['tokens_seen']:,} "
        f"cursor={state['streamer']['cursor']}",
        flush=True,
    )
    return state


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="1.00B Llama pre-training with Cosmopedia-v2 streaming")
    p.add_argument("--config", type=str, default=None, help="Path to JSON config file")
    p.add_argument("--work-dir", type=str, default=None, help="Working directory for logs/checkpoints")
    p.add_argument("--max-steps", type=int, default=None, help="Override max training steps")
    p.add_argument("--max-tokens", type=int, default=None, help="Stop after seeing at least N tokens")
    p.add_argument("--max-hours", type=float, default=None, help="Graceful stop after N wall-clock hours")
    p.add_argument("--micro-batch-size", type=int, default=None, help="Override micro-batch size")
    p.add_argument("--log-interval", type=int, default=None, help="Logging interval in steps")
    p.add_argument("--eval-interval", type=int, default=None, help="Validation/generation interval")
    p.add_argument("--ckpt-interval", type=int, default=None, help="Checkpoint interval in steps")
    p.add_argument("--ckpt-minutes", type=float, default=None, help="Time-based checkpoint interval in minutes")
    p.add_argument("--resume", action="store_true", help="Resume from latest checkpoint if present")
    p.add_argument("--hf-repo", type=str, default=None, help="Private Hugging Face repo_id for checkpoint backup/resume")
    p.add_argument("--hf-squash-every", type=int, default=None, help="Squash HF repo history every N uploads (default 4, 0 to disable)")
    p.add_argument("--hf-milestone-interval", type=int, default=None, help="Create HF git tag every N steps (default 1000, 0 to disable)")
    p.add_argument("--decay-start-step", type=int, default=None, help="Explicit step at which WSD cosine decay starts (0 = auto 0.85 * max_steps)")
    p.add_argument("--re-warmup-steps", type=int, default=None, help="Linear LR re-warmup steps for cold/fresh optimizer on resume (default 100)")
    p.add_argument("--min-lr", type=float, default=None, help="Override minimum learning rate at end of WSD cosine decay")
    p.add_argument("--auto-install-deps", action="store_true", help="Install missing deps via pip")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile")
    args, _ = p.parse_known_args()
    return args


def main() -> int:
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    args = parse_args()
    cfg = load_config(args)
    auto_install = args.auto_install_deps or _env_flag("PRETRAIN_AUTO_INSTALL", False)
    _ensure_dependencies(auto_install=auto_install, try_liger=bool(cfg["train"].get("use_liger", True)))

    from transformers import AutoTokenizer, LlamaForCausalLM

    work_dir = resolve_work_dir(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = work_dir / "metrics.jsonl"
    samples_path = work_dir / "eval_samples.jsonl"
    status_path = work_dir / "status.json"

    tcfg = cfg["train"]
    dcfg = cfg["data"]
    seed = int(tcfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    plan = select_hardware_plan(cfg)
    device: torch.device = plan["device"]
    dtype: torch.dtype = plan["dtype"]
    is_xla = bool(plan.get("is_xla", False))

    print(
        f"[init] Hardware: {plan['hw_name']} | autocast_dtype={dtype} | master_fp32={plan['master_fp32']} | work_dir={work_dir}",
        flush=True,
    )
    liger_mode = try_enable_liger(
        bool(tcfg.get("use_liger", True)),
        device=device,
        dtype=dtype,
        master_fp32=plan["master_fp32"],
    )

    tokenizer = AutoTokenizer.from_pretrained(dcfg["tokenizer_name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    llama_cfg = build_llama_config(cfg)
    model = LlamaForCausalLM(llama_cfg)
    apply_depth_scaled_init(model, float(llama_cfg.initializer_range), int(llama_cfg.num_hidden_layers))
    total_params, trainable_params = count_parameters(model)
    print(f"[model] Parameters: total={total_params:,} ({total_params/1e9:.4f}B) | trainable={trainable_params:,}", flush=True)

    if plan["master_fp32"] or (device.type != "cuda" and not is_xla):
        model.to(device=device)
    else:
        model.to(device=device, dtype=dtype)
    if plan["grad_ckpt"]:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    mbs = run_memory_probe(
        model=model,
        plan=plan,
        device=device,
        dtype=dtype,
        vocab_size=int(llama_cfg.vocab_size),
        seq_len=int(dcfg["seq_len"]),
    )
    seq_len = int(dcfg["seq_len"])
    global_batch_tokens = int(tcfg["global_batch_tokens"])
    grad_accum = max(1, global_batch_tokens // (mbs * seq_len))
    tokens_per_step = mbs * grad_accum * seq_len
    print(
        f"[batch] micro_batch_size={mbs} | grad_accum={grad_accum} | seq_len={seq_len} "
        f"| tokens_per_step={tokens_per_step:,} | grad_ckpt={plan['grad_ckpt']} | liger={liger_mode}",
        flush=True,
    )

    if tcfg.get("compile", False) and hasattr(torch, "compile") and not is_xla:
        print("[model] Compiling model with torch.compile ...", flush=True)
        model = torch.compile(model)

    optimizer = build_optimizer(model, cfg, device=device, use_8bit_adam=bool(plan.get("use_8bit_adam", False)))
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and plan["use_scaler"]) else None

    hf_syncer = HFHubCheckpointSyncer(
        str(tcfg.get("hf_repo", "")),
        work_dir,
        squash_every=int(tcfg.get("hf_squash_every", 4)),
        milestone_interval=int(tcfg.get("hf_milestone_interval", 1000)),
    )
    if hf_syncer.is_enabled:
        print(
            f"[hf] Enabled private HF Hub sync -> {hf_syncer.repo_id} "
            f"(squash_every={hf_syncer.squash_every}, milestone_interval={hf_syncer.milestone_interval})",
            flush=True,
        )

    resume_requested = args.resume or _env_flag("PRETRAIN_RESUME", False)
    if resume_requested and hf_syncer.is_enabled:
        hf_syncer.pull_logs_if_missing()
        if not (work_dir / "checkpoints" / "latest.json").is_file():
            hf_syncer.pull_latest_export_if_newer(work_dir / "export_latest")

    resumed_state = None
    if resume_requested:
        resumed_state = try_load_checkpoint(work_dir, model, optimizer, scaler, device, is_xla=is_xla)

    start_step = int(resumed_state["step"]) if resumed_state else 0
    tokens_seen = int(resumed_state["tokens_seen"]) if resumed_state else 0
    streamer_state = resumed_state.get("streamer", {}) if resumed_state else {}
    opt_steps_done = 0 if (not resumed_state or resumed_state.get("weights_only")) else _get_optimizer_step(optimizer)
    re_warmup_target = max(0, int(tcfg.get("re_warmup_steps", 100)))
    re_warmup_active = bool(start_step > 0 and re_warmup_target > 0 and opt_steps_done < re_warmup_target)
    if re_warmup_active:
        print(
            f"[resume] Optimizer step={opt_steps_done} < {re_warmup_target}; "
            f"applying linear LR re-warmup through optimizer step {re_warmup_target}.",
            flush=True,
        )
    if hf_syncer.is_enabled and start_step > 0 and (work_dir / "export_latest" / "trainer_state.json").is_file():
        if hf_syncer.get_remote_step() < start_step:
            hf_syncer.enqueue_upload(work_dir / "export_latest", step=start_step, tokens_seen=tokens_seen, is_final=False)

    streamer = CosmopediaParquetStreamer(
        dataset_repo=dcfg["dataset_repo"],
        subset=dcfg["subset"],
        total_shards=int(dcfg["total_shards"]),
        val_shard_idx=int(dcfg["val_shard_idx"]),
        tokenizer=tokenizer,
        seq_len=seq_len,
        parquet_batch_rows=int(dcfg.get("parquet_batch_rows", 256)),
        cursor=streamer_state.get("cursor"),
        token_buffer=streamer_state.get("token_buffer"),
    )

    val_batches = build_validation_batches(cfg, tokenizer, micro_batch_size=mbs)
    print(f"[val] Cached {len(val_batches)} validation micro-batches from shard {dcfg['val_shard_idx']}.", flush=True)

    max_steps = int(tcfg["max_steps"])
    max_tokens = int(tcfg.get("max_tokens", 0))
    max_hours = float(tcfg.get("max_hours", 0.0))
    warmup_steps = int(tcfg["warmup_steps"])
    decay_start_step = max(0, int(tcfg.get("decay_start_step", 0)))
    peak_lr = float(tcfg["lr"])
    min_lr = float(tcfg["min_lr"])
    if decay_start_step > 0:
        print(
            f"[lr] WSD schedule: peak={peak_lr:.2e} -> min={min_lr:.2e}, "
            f"decay_start={decay_start_step}, max_steps={max_steps}",
            flush=True,
        )
    grad_clip = float(tcfg["grad_clip"])
    log_interval = max(1, int(tcfg["log_interval"]))
    eval_interval = max(1, int(tcfg["eval_interval"]))
    ckpt_interval = max(1, int(tcfg["ckpt_interval"]))
    ckpt_minutes = float(tcfg.get("ckpt_minutes", 15.0))
    keep_ckpts = int(tcfg.get("keep_checkpoints", 2))

    run_start_wall = time.time()
    last_ckpt_wall = run_start_wall
    last_saved_step = start_step
    step = start_step
    model.train()

    atomic_write_json(
        status_path,
        {
            "state": "running",
            "step": step,
            "max_steps": max_steps,
            "tokens_seen": tokens_seen,
            "hardware": plan["hw_name"],
            "params": total_params,
            "liger": liger_mode,
        },
    )

    while step < max_steps:
        if _STOP_REQUESTED:
            break
        stop_file = work_dir / "STOP"
        if stop_file.exists():
            print("[stop] Detected STOP file; saving checkpoint and exiting.", flush=True)
            stop_file.unlink(missing_ok=True)
            break
        if max_tokens > 0 and tokens_seen >= max_tokens:
            print(f"[stop] Reached max_tokens={max_tokens:,}.", flush=True)
            break
        if max_hours > 0 and (time.time() - run_start_wall) >= max_hours * 3600.0:
            print(f"[stop] Reached max_hours={max_hours:.2f}h; saving final checkpoint.", flush=True)
            break

        step_t0 = time.time()
        next_step = step + 1
        cur_lr = get_wsd_lr(
            next_step,
            max_steps,
            warmup_steps,
            peak_lr,
            min_lr,
            decay_start_step=decay_start_step,
        )
        if re_warmup_active:
            eff_opt_step = opt_steps_done + (next_step - start_step)
            if eff_opt_step < re_warmup_target:
                cur_lr *= eff_opt_step / float(re_warmup_target)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if is_xla:
            _, xm = _get_xla_module()
            optimizer.zero_grad(set_to_none=False)
            accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)

            for _ in range(grad_accum):
                x, y = streamer.next_microbatch(mbs)
                x = x.to(device)
                y = y.to(device)
                with _autocast_ctx(device, dtype, is_xla=True):
                    out = model(input_ids=x, labels=y)
                    loss = out.loss / grad_accum
                accum_loss_t = accum_loss_t + loss.detach().to(torch.float32)
                loss.backward()
                xm.mark_step()

            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            xm.optimizer_step(optimizer, barrier=True)
            accum_loss = float(accum_loss_t.cpu())
            grad_norm = float(grad_norm_t.detach().cpu())
        else:
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(grad_accum):
                x, y = streamer.next_microbatch(mbs)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with _autocast_ctx(device, dtype, is_xla=False):
                    out = model(input_ids=x, labels=y)
                    loss = out.loss / grad_accum

                accum_loss += float(loss.detach().cpu())
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            if scaler is not None:
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).detach().cpu())
                scaler.step(optimizer)
                scaler.update()
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).detach().cpu())
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        step = next_step
        tokens_seen += tokens_per_step
        dt = max(1e-6, time.time() - step_t0)
        tok_per_sec = tokens_per_step / dt
        train_ppl = math.exp(min(20.0, accum_loss))
        grad_norm_json = round(grad_norm, 4) if math.isfinite(grad_norm) else None

        record: dict[str, Any] = {
            "step": step,
            "tokens_seen": tokens_seen,
            "train_loss": round(accum_loss, 5),
            "train_ppl": round(train_ppl, 3),
            "lr": round(cur_lr, 8),
            "grad_norm": grad_norm_json,
            "tok_per_sec": round(tok_per_sec, 1),
            "step_sec": round(dt, 3),
            "cursor": copy.deepcopy(streamer.cursor),
            "wall_time": round(time.time() - run_start_wall, 1),
        }

        if step == 20 or step % eval_interval == 0 or step == max_steps:
            val_loss, val_ppl = evaluate_validation(model, val_batches, device, dtype, is_xla=is_xla)
            record["val_loss"] = round(val_loss, 5)
            record["val_ppl"] = round(val_ppl, 3)
            samples = generate_samples(
                model, tokenizer, device, dtype, step=step, tokens_seen=tokens_seen, is_xla=is_xla
            )
            for smp in samples:
                append_jsonl(samples_path, smp)
            print(
                f"[eval] step={step}/{max_steps} val_loss={val_loss:.4f} val_ppl={val_ppl:.2f} "
                f"| IOI prompt -> {samples[0]['completion']!r}",
                flush=True,
            )

        append_jsonl(metrics_path, record)

        if step <= 20 or step % log_interval == 0 or step == max_steps or "val_loss" in record:
            vmem = ""
            if device.type == "cuda":
                vmem = f" | vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB"
            elif is_xla:
                try:
                    _, xm = _get_xla_module()
                    hbm_used = xm.get_memory_info(device).get("bytes_used", 0) / 1e9
                    if hbm_used > 0:
                        vmem = f" | hbm={hbm_used:.1f}GB"
                except Exception:
                    pass
            print(
                f"[step {step:6d}/{max_steps}] tokens={tokens_seen:,} loss={accum_loss:.4f} "
                f"ppl={train_ppl:.2f} lr={cur_lr:.2e} gnorm={grad_norm:.2f} "
                f"tps={tok_per_sec:.0f}{vmem} shard={streamer.cursor['shard_idx']}:rg{streamer.cursor['row_group_idx']}",
                flush=True,
            )

        atomic_write_json(
            status_path,
            {
                "state": "running",
                **record,
                "max_steps": max_steps,
                "hardware": plan["hw_name"],
                "params": total_params,
            },
        )

        time_due = ckpt_minutes > 0 and (time.time() - last_ckpt_wall) >= ckpt_minutes * 60.0
        if step == 20 or step % ckpt_interval == 0 or step == max_steps or time_due:
            save_checkpoint_and_export(
                work_dir=work_dir,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                tokenizer=tokenizer,
                streamer=streamer,
                cfg=cfg,
                step=step,
                tokens_seen=tokens_seen,
                keep_checkpoints=keep_ckpts,
                device=device,
                is_xla=is_xla,
            )
            hf_syncer.enqueue_upload(
                work_dir / "export_latest",
                step=step,
                tokens_seen=tokens_seen,
                is_final=(step >= max_steps),
            )
            last_ckpt_wall = time.time()
            last_saved_step = step

    # Save final checkpoint if we broke early due to signal / STOP / max_tokens / max_hours
    if step > start_step and step != last_saved_step:
        save_checkpoint_and_export(
            work_dir=work_dir,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            tokenizer=tokenizer,
            streamer=streamer,
            cfg=cfg,
            step=step,
            tokens_seen=tokens_seen,
            keep_checkpoints=keep_ckpts,
            device=device,
            is_xla=is_xla,
        )
        hf_syncer.enqueue_upload(
            work_dir / "export_latest",
            step=step,
            tokens_seen=tokens_seen,
            is_final=True,
        )

    hf_syncer.wait(timeout=600.0)
    atomic_write_json(
        status_path,
        {
            "state": "completed" if not _STOP_REQUESTED else "stopped_gracefully",
            "step": step,
            "max_steps": max_steps,
            "tokens_seen": tokens_seen,
            "hardware": plan["hw_name"],
            "params": total_params,
        },
    )
    print(f"[done] Training finished at step={step}, tokens_seen={tokens_seen:,}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
