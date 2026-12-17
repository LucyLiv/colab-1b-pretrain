#!/usr/bin/env python3
"""Build interactive Google Colab notebook notebooks/train_1b_colab.ipynb."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str) -> None:
        cells.append(nbf.v4.new_code_cell(src.strip()))

    md(
        """
# 🚀 1.00B 参数 Llama 从头预训练（Google Colab + Cosmopedia-v2 离线蒸馏流式语料）

本 Notebook 在 **Google Colab 单卡（H100 / A100 / G4 / L4）** 上从零初始化并预训练一个 **精确 0.998B (~1.00B) 参数** 的标准 Llama 架构语言模型：

- **模型结构**：`hidden_size=2048`, `layers=16`, `heads=32`, `kv_heads=8` (4:1 GQA), `intermediate_size=7424`, `vocab_size=49152`（总参数 **998,311,936**），完全兼容 Hugging Face `transformers` 与 `LucyLiv/llm-xray-interpretability`（TransformerLens）。
- **零本地磁盘 / 零教师推理开销**：通过 `HfFileSystem` + `pyarrow.parquet` HTTP Range 请求直接流式读取 `HuggingFaceTB/smollm-corpus`（`cosmopedia-v2` 合成教材与问答语料），支持行组级精确断点续训。
- **高性能训练**：自动检测 GPU 精度（SM >= 8.0 自动 BF16 + Liger Kernel 融合算子；自动 OOM 探测与梯度检查点切换），支持 Google Drive 自动存盘与断点接续。
"""
    )

    code(
        """
# @title 1. 环境检查与依赖安装
import os, subprocess, sys, torch

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"✅ GPU: {props.name} | VRAM: {props.total_memory / 1e9:.1f} GB | SM: {torch.cuda.get_device_capability(0)}")
else:
    print("⚠️ 未检测到 GPU，当前运行在 CPU 上（仅建议用于代码检查或极小步数测试）。")

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "transformers", "safetensors", "huggingface_hub", "pyarrow", "accelerate", "matplotlib"
])
if torch.cuda.is_available():
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "liger-kernel"])
        print("✅ liger-kernel 安装成功")
    except Exception as e:
        print("⚠️ liger-kernel 跳过（将使用 PyTorch 原生算子）:", e)
"""
    )

    code(
        """
# @title 2. 挂载 Google Drive（交互式运行时强烈建议开启，防止 24h 断连丢进度）
USE_GOOGLE_DRIVE = True  # @param {type:"boolean"}
WORK_DIR = "/content/work"

if USE_GOOGLE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        WORK_DIR = "/content/drive/MyDrive/colab-1b-pretrain/work"
        os.makedirs(WORK_DIR, exist_ok=True)
        print("✅ 已挂载 Google Drive，工作目录:", WORK_DIR)
    except Exception as e:
        print("⚠️ 无法挂载 Drive，回退到本地工作目录 /content/work:", e)
        os.makedirs(WORK_DIR, exist_ok=True)
else:
    os.makedirs(WORK_DIR, exist_ok=True)
    print("使用本地临时目录:", WORK_DIR)
"""
    )

    code(
        """
# @title 3. 下载或同步训练代码（如已克隆仓库则直接复用）
import pathlib

REPO_DIR = pathlib.Path("/content/colab-1b-pretrain")
if not (REPO_DIR / "train_1b.py").is_file():
    print("请先将 train_1b.py 上传到 /content 或克隆您的私有仓库到 /content/colab-1b-pretrain。")
    print("若通过 `colab exec -f train_1b.py` 远程调度，训练脚本会自动直接注入执行。")
else:
    print("✅ 找到训练脚本:", REPO_DIR / "train_1b.py")
"""
    )

    code(
        """
# @title 4. 启动 / 断点续训 1.00B 预训练（自动流式读取 Cosmopedia-v2）
MAX_STEPS = 20000  # @param {type:"integer"}
MAX_HOURS = 12.0   # @param {type:"number"}
EVAL_INTERVAL = 250  # @param {type:"integer"}
CKPT_INTERVAL = 500  # @param {type:"integer"}

import subprocess, sys, pathlib

script_path = pathlib.Path("/content/colab-1b-pretrain/train_1b.py")
if not script_path.is_file():
    script_path = pathlib.Path("/content/train_1b.py")

if script_path.is_file():
    cmd = [
        sys.executable, str(script_path),
        "--work-dir", WORK_DIR,
        "--max-steps", str(MAX_STEPS),
        "--max-hours", str(MAX_HOURS),
        "--eval-interval", str(EVAL_INTERVAL),
        "--ckpt-interval", str(CKPT_INTERVAL),
        "--resume",
    ]
    print("执行命令:", " ".join(cmd))
    subprocess.check_call(cmd)
else:
    print("❌ 未找到 train_1b.py，请先确认仓库或脚本路径。")
"""
    )

    code(
        """
# @title 5. 可视化 Loss / Perplexity / 吞吐量曲线与涌现样本
import json, pathlib
import matplotlib.pyplot as plt

metrics_file = pathlib.Path(WORK_DIR) / "metrics.jsonl"
if metrics_file.is_file():
    rows = [json.loads(line) for line in metrics_file.read_text().splitlines() if line.strip()]
    steps = [r["step"] for r in rows]
    losses = [r["train_loss"] for r in rows]
    val_rows = [r for r in rows if "val_loss" in r]

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(steps, losses, label="Train Loss")
    if val_rows:
        ax[0].plot([r["step"] for r in val_rows], [r["val_loss"] for r in val_rows], "o-", label="Val Loss")
    ax[0].set_title("Loss")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(steps, [r.get("tok_per_sec", 0) for r in rows], color="purple")
    ax[1].set_title("Throughput (tokens/sec)")
    ax[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
else:
    print("暂无 metrics.jsonl 记录。")
"""
    )

    code(
        """
# @title 6. 加载导出权重进行交互式生成与 IOI X 光探针测试
import pathlib, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

export_dir = pathlib.Path(WORK_DIR) / "export_latest"
if export_dir.is_dir():
    tok = AutoTokenizer.from_pretrained(export_dir)
    mdl = AutoModelForCausalLM.from_pretrained(
        export_dir,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    prompt = "When Mary and John went to the store, John gave a drink to"
    inputs = tok(prompt, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        out = mdl.generate(**inputs, max_new_tokens=32, do_sample=False)
    print("Prompt:", prompt)
    print("Output:", tok.decode(out[0], skip_special_tokens=True))
else:
    print("暂无 export_latest 导出目录。")
"""
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
        "colab": {"provenance": [], "gpuType": "A100"},
    }
    return nb


def main() -> int:
    out_path = Path(__file__).resolve().parent.parent / "notebooks" / "train_1b_colab.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    nbf.validate(nb)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated and validated {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
