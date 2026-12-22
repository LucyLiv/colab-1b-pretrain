# 1.00B Llama 从头预训练（Google Colab + Cosmopedia-v2 离线蒸馏流式语料）

本项目在 Google Colab 加速器上从头预训练一个 **精确 1.00B 参数（`998,311,936`）** 的标准 Llama 架构大语言模型，全程零本地磁盘流式读取由开源大模型合成的教材与问答语料 `HuggingFaceTB/smollm-corpus`（`cosmopedia-v2`），并将训练曲线、涌现生成样本与工程文档自动同步至本仓库。

> 📖 **系统学习与复盘推荐阅读**：[**完整训练实操步骤、原理笔记与 9 个真实工程踩坑复盘 (`docs/TRAINING_JOURNAL.md`)**](docs/TRAINING_JOURNAL.md) —— 详细记录了模型逐层参数核算、端到端命令与 Git 提交索引、T4 vs L4 vs A100 80GB 实测对比、断点续训 / 冷启动重预热 / Eval OOM / HF 自动压缩防爆仓全过程，以及训练结束后的可解释性实验路线图。

## 0. 最终训练成果（已完成 ✅）

| 指标 | 数值 / 状态 |
| --- | --- |
| 模型规模 | **`998,311,936` 参数（1.00B Llama）** |
| 训练步数 / 数据量 | **`Step 2,800` / `1,468,006,400` tokens（`1.47B tokens`）** |
| 最终 Train Loss / PPL | **`2.9490` / `19.09`** |
| 最终 Val Loss / PPL（`shard 103`） | **`2.9298` / `18.72`**（较 Step 20 的 `6,829` 下降 **365×**） |
| WSD 余弦退火收益 | Step 2,250 → 2,800 额外下降 **`-0.2044` nats**（PPL `22.97 → 18.72`） |
| 私有 HF 权重与里程碑 tag | `LucyLiv/colab-1b-pretrain-ckpt`（1 提交 ~2.2 GB；tags: **`step-001000` / `step-002000` / `step-002800`**） |
| Colab 资源收尾 | A100 80GB 完工后已自动释放（`Active assignments: 0`，余 **`11.93 CU`**） |
| 训练曲线与涌现样本 | [`results/training_curves.png`](results/training_curves.png) · [`results/emergence_samples.md`](results/emergence_samples.md)（90 组样本） |

## 1. 核心架构与配置（[`configs/llama_1b.json`](configs/llama_1b.json)）

- **架构**：标准 Hugging Face `LlamaForCausalLM`（与 `LucyLiv/llm-xray-interpretability` 中的 TransformerLens / 可解释性探针完全兼容）
- **规模**：`998,311,936` 参数（`~1.00B`）
  - `vocab_size`: `49,152`（词表：`HuggingFaceTB/cosmo2-tokenizer`，`<|endoftext|>` = `0`）
  - `hidden_size`: `2048`
  - `num_hidden_layers`: `16`
  - `num_attention_heads`: `32`（`head_dim = 64`）
  - `num_key_value_heads`: `8`（4:1 GQA）
  - `intermediate_size`: `7424`（SwiGLU，所有矩阵维度均为 256 倍数）
  - `max_position_embeddings`: `2048`，`rope_theta = 500000.0`，`tie_word_embeddings = true`
- **训练策略与工程加固特性**：
  - **零老师推理开销 / 零本地磁盘**：通过 `HfFileSystem` + `pyarrow.parquet` HTTP Range 请求按 Row Group 流式拉取 `cosmopedia-v2`（训练分片 `0..102`，验证分片 `103`），行组级精确游标写入每次存盘，断连后 `<1s` 精确跳回原位置续训。
  - **异构硬件自适应路由**：
    - `SM >= 8.0` GPU（`G4 / A100 / L4`）：自动启用原生 `bfloat16` + TF32 + `liger-kernel`（融合 RoPE / RMSNorm / SwiGLU / CrossEntropy）+ PyTorch `AdamW(fused=True)`。
    - `<18GB` 旧架构 GPU（如 `T4`）：自动切换为 FP32 Master 权重 + `float16` `GradScaler` + `bitsandbytes` 8-bit AdamW（显存压至 ~13.4 GB）。
    - Google Colab TPU（`V6E1 / V5E1`）：内置 PyTorch/XLA 静态图训练、`xm.mark_step()` 微批累加与 CPU 安全导出生成支持。
  - **后台持久化守护与断点保底**：远端采用独立会话后台运行 + 短连接增量轮询；默认每 **15 分钟**（`--ckpt-minutes 15`）及里程碑步数自动导出 `<=200MB` BF16 safetensors 分片，跨 session 重建时采用 **12MB 并发分块上传 + SHA256 严格校验**与 **100 步线性学习率重预热**，防止优化器冷启动震荡。
  - **学习率调度**：WSD（Warmup-Stable-Decay，500 步线性预热 → 85% 稳定平台 → 15% 余弦退火至 `4e-5`）。

## 2. 目录结构

```text
.
├── docs/
│   └── TRAINING_JOURNAL.md          # 完整实操步骤、原理笔记、7 个踩坑复盘与学习路线图
├── train_1b.py                      # 单文件自包含预训练脚本（GPU/TPU/CPU 自适应 + 定时存盘）
├── configs/
│   ├── llama_1b.json                # 1.00B 正式预训练超参配置
│   └── llama_tiny_smoke.json        # CPU 快速端到端流式与断点续训冒烟测试配置
├── notebooks/
│   └── train_1b_colab.ipynb         # 可直接在 Colab 浏览器打开运行的交互式 Notebook
├── scripts/
│   ├── build_colab_notebook.py      # 生成与校验 Notebook
│   ├── colab_oauth_helper.py        # 无头环境 PKCE OAuth2 -> ADC 凭证工具
│   ├── colab_supervisor.py          # Colab GPU/TPU 调度、分块传输、指标合并与 GitHub 同步
│   └── plot_metrics.py              # 绘制 Loss/PPL/TPS/LR 曲线与整理涌现样本
└── results/                         # 自动同步回传的训练指标、曲线图与生成样本
```

## 3. 在 Google Colab 上运行

### 方式 A：通过 `google-colab-cli` 远程自动化调度（推荐）

```bash
# 1. 生成授权链接（一次性，遵循无头 PKCE 流程）
python3 scripts/colab_oauth_helper.py init

# 2. 完成 OAuth 换取 ADC 凭证后，按优先级自动选卡、后台持久化训练并同步 GitHub
GOOGLE_APPLICATION_CREDENTIALS=~/.config/colab-cli/adc_credentials.json \
python3 -u scripts/colab_supervisor.py \
  --session pretrain1b \
  --gpu-order G4,A100,L4,V6E1,V5E1,T4 \
  --max-steps 20000 \
  --max-hours 22.0 \
  --cu-buffer 30.0 \
  --ckpt-minutes 15
```

### 方式 B：在 Colab 网页端运行 Notebook

直接将 [`notebooks/train_1b_colab.ipynb`](notebooks/train_1b_colab.ipynb) 导入 Google Colab，选择 **G4 / A100 / L4 GPU**（或 T4 High-RAM），挂载 Google Drive 后依次运行即可。

## 4. 加载导出的模型权重

训练每 `15` 分钟、步数 `20`、每 `500` 步及结束/中断时会在 `work/export_latest/` 导出分片 `<=200MB` 的 `bfloat16` Hugging Face 权重：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = "./work/export_latest"  # 或本地缓存目录 ./work/export_step_XXXXXX
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

prompt = "When Mary and John went to the store, John gave a drink to"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```
