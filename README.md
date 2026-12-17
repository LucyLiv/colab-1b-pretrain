# 1.00B Llama 从头预训练（Google Colab + Cosmopedia-v2 离线蒸馏流式语料）

本项目在 Google Colab 单卡 GPU 上从头预训练一个 **精确 1.00B 参数（`998,311,936`）** 的标准 Llama 架构大语言模型，全程流式读取由开源大模型合成的教材与问答语料 `HuggingFaceTB/smollm-corpus`（`cosmopedia-v2`），并将训练曲线、涌现生成样本与分片权重自动同步至本仓库。

## 1. 核心架构与配置（`configs/llama_1b.json`）

- **架构**：标准 Hugging Face `LlamaForCausalLM`（与 `LucyLiv/llm-xray-interpretability` 中的 TransformerLens / 可解释性探针完全兼容）
- **规模**：`998,311,936` 参数（`~1.00B`）
  - `vocab_size`: `49,152`（词表：`HuggingFaceTB/cosmo2-tokenizer`，`<|endoftext|>` = `0`）
  - `hidden_size`: `2048`
  - `num_hidden_layers`: `16`
  - `num_attention_heads`: `32`（`head_dim = 64`）
  - `num_key_value_heads`: `8`（4:1 GQA）
  - `intermediate_size`: `7424`（SwiGLU，所有矩阵维度均为 256 倍数）
  - `max_position_embeddings`: `2048`，`rope_theta = 500000.0`，`tie_word_embeddings = true`
- **训练策略**：
  - **零老师推理开销 / 零本地磁盘**：通过 `HfFileSystem` + `pyarrow.parquet` HTTP Range 请求按 Row Group 流式拉取 `cosmopedia-v2`（训练分片 `0..102`，验证分片 `103`），断点游标 `(epoch, shard_idx, row_group_idx, row_in_rg)` 写入每次存盘，断连后 `<1s` 精确跳回原位置续训。
  - **算子与精度**：SM >= 8.0 GPU（H100 / G4 / A100 / L4）自动启用 `bfloat16` + TF32 + `liger-kernel` 融合 RoPE / RMSNorm / SwiGLU / CrossEntropy；自动执行显存探测与 OOM 降批容错。
  - **学习率调度**：WSD（Warmup-Stable-Decay，500 步线性预热 → 85% 稳定平台 → 15% 余弦退火至 `4e-5`）。

## 2. 目录结构

```text
.
├── train_1b.py                      # 单文件自包含预训练脚本（可直接 colab exec -f 远程运行）
├── configs/
│   ├── llama_1b.json                # 1.00B 正式预训练超参配置
│   └── llama_tiny_smoke.json        # CPU 快速端到端流式与断点续训冒烟测试配置
├── notebooks/
│   └── train_1b_colab.ipynb         # 可直接在 Colab 浏览器打开运行的交互式 Notebook
├── scripts/
│   ├── build_colab_notebook.py      # 生成与校验 Notebook
│   ├── colab_oauth_helper.py        # 无头环境 PKCE OAuth2 -> ADC 凭证工具
│   ├── colab_supervisor.py          # 远程 Colab GPU 调度、监控与 GitHub 同步脚本
│   └── plot_metrics.py              # 绘制 Loss/PPL/TPS/LR 曲线与整理涌现样本
└── results/                         # 同步回传的训练指标、曲线图与生成样本
```

## 3. 在 Google Colab 上运行

### 方式 A：通过 `google-colab-cli` 远程自动化调度（推荐）

```bash
# 1. 生成授权链接（一次性）
python3 scripts/colab_oauth_helper.py init

# 2. 完成 OAuth 换取 ADC 凭证后，自动选卡并启动远程训练与 GitHub 同步
python3 scripts/colab_supervisor.py --gpu-order H100,G4,A100,L4 --cu-buffer 30
```

### 方式 B：在 Colab 网页端运行 Notebook

直接将 `notebooks/train_1b_colab.ipynb` 导入 Google Colab，选择 **H100 / A100 / L4 GPU**，挂载 Google Drive 后依次运行即可。

## 4. 加载导出的模型权重

训练每 `500` 步（及结束/中断时）会在 `work/export_latest/` 导出分片 `<=200MB` 的 `bfloat16` Hugging Face 权重（并同步至 GitHub Releases）：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = "./work/export_latest"  # 或从 GitHub Release 下载解包后的目录
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir)

prompt = "When Mary and John went to the store, John gave a drink to"
inputs = tokenizer(prompt, return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```
