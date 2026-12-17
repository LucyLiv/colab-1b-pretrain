#!/usr/bin/env python3
"""Render training curves PNG and readable emergence sample logs from JSONL metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def render_curves(metrics: list[dict[str, Any]], out_png: Path) -> bool:
    if not metrics:
        return False

    steps = [m["step"] for m in metrics]
    train_loss = [m["train_loss"] for m in metrics]
    train_ppl = [m.get("train_ppl") for m in metrics]
    tps = [m.get("tok_per_sec", 0.0) for m in metrics]
    lrs = [m.get("lr", 0.0) for m in metrics]
    tokens_b = [m.get("tokens_seen", 0) / 1e9 for m in metrics]

    val_points = [(m["step"], m["val_loss"], m["val_ppl"]) for m in metrics if "val_loss" in m]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    fig.suptitle(
        f"1.00B Llama Pre-Training on Cosmopedia-v2 (step {steps[-1]:,}, {tokens_b[-1]:.3f}B tokens)",
        fontsize=13,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(steps, train_loss, label="Train Loss", color="#2563eb", linewidth=1.6)
    if val_points:
        ax.plot(
            [v[0] for v in val_points],
            [v[1] for v in val_points],
            "o-",
            label="Val Loss (Shard 103)",
            color="#dc2626",
            linewidth=1.8,
            markersize=4,
        )
    ax.set_title("Cross-Entropy Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(steps, train_ppl, label="Train PPL", color="#059669", linewidth=1.6)
    if val_points:
        ax.plot(
            [v[0] for v in val_points],
            [v[2] for v in val_points],
            "o-",
            label="Val PPL (Shard 103)",
            color="#d97706",
            linewidth=1.8,
            markersize=4,
        )
    ax.set_yscale("log")
    ax.set_title("Perplexity (log scale)")
    ax.set_xlabel("Step")
    ax.set_ylabel("PPL")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(steps, tps, color="#7c3aed", linewidth=1.6)
    ax.set_title("Training Throughput (tokens / sec)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Tokens / sec")
    ax.grid(True, alpha=0.25)

    ax = axes[1, 1]
    ax.plot(steps, lrs, color="#0891b2", linewidth=1.6)
    ax.set_title("WSD Learning Rate Schedule")
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning Rate")
    ax.grid(True, alpha=0.25)

    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return True


def render_emergence_md(samples: list[dict[str, Any]], out_md: Path) -> bool:
    if not samples:
        return False

    by_step: dict[int, list[dict[str, Any]]] = {}
    for s in samples:
        by_step.setdefault(int(s["step"]), []).append(s)

    lines = [
        "# 1.00B Llama Pre-Training Emergence Samples",
        "",
        "Greedy continuations (`max_new_tokens=64`) evaluated periodically on fixed prompts, "
        "including the IOI interpretability benchmark prompt from `LucyLiv/llm-xray-interpretability`.",
        "",
    ]
    for step in sorted(by_step):
        group = sorted(by_step[step], key=lambda x: int(x.get("prompt_id", 0)))
        tokens = group[0].get("tokens_seen", 0)
        lines.append(f"## Step {step:,} ({tokens:,} tokens)")
        lines.append("")
        for item in group:
            prompt = item["prompt"].replace("\n", "\\n")
            comp = item["completion"].replace("\n", "\\n")
            lines.append(f"- **Prompt {item['prompt_id']}**: `{prompt}`")
            lines.append(f"  - Completion: `{comp}`")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot training curves and format emergence samples")
    parser.add_argument("--metrics", type=str, default="results/metrics.jsonl")
    parser.add_argument("--samples", type=str, default="results/eval_samples.jsonl")
    parser.add_argument("--out-png", type=str, default="results/training_curves.png")
    parser.add_argument("--out-md", type=str, default="results/emergence_samples.md")
    args = parser.parse_args()

    metrics = load_jsonl(Path(args.metrics))
    samples = load_jsonl(Path(args.samples))

    plotted = render_curves(metrics, Path(args.out_png))
    wrote_md = render_emergence_md(samples, Path(args.out_md))
    print(f"plotted={plotted} ({len(metrics)} steps), emergence_md={wrote_md} ({len(samples)} samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
