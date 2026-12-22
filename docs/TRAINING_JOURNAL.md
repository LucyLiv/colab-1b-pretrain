# 1.00B Llama 从头预训练全记录：原理、实操步骤、工程踩坑复盘与学习路线图

> **文档定位**：本文档系统记录了本项目在 Google Colab 环境下从零设计、验证、调试并长跑一个 **1.00B 参数 Llama 语言模型**的全过程——涵盖模型与算法原理、可复现的端到端操作步骤、Git 提交索引、**7 个真实生产级工程踩坑复盘**，以及训练结束后的进阶学习与可解释性实验路线图。
>
> **重要安全约定**：本文档与仓库代码严格遵守凭证隔离规范，**绝不包含**任何 OAuth 授权码、Refresh Token、ADC JSON 内容或 GitHub Token。

---

## 1. 模型架构与核心训练原理解析

### 1.1 1.00B Llama 结构与逐层参数核算（精确 `998,311,936` 参数）

模型配置文件位于 [`configs/llama_1b.json`](../configs/llama_1b.json)（同时内嵌于 [`train_1b.py`](../train_1b.py) 的 `DEFAULT_1B_CONFIG` 中，确保单文件远程执行不依赖额外上传），采用标准 Hugging Face `LlamaForCausalLM` 架构，所有矩阵维度均为 256 的倍数以最大化 Tensor Core 利用率：

| 组件 / 超参数 | 数值 | 说明与参数量核算 |
| --- | --- | --- |
| 词表大小 `vocab_size` | `49,152` | 分词器 `HuggingFaceTB/cosmo2-tokenizer`（`bos=eos=pad=0`） |
| 隐藏维度 `hidden_size` | `2,048` | 与输入嵌入层、残差流宽度一致 |
| 词嵌入（Tied Embeddings） | `tie_word_embeddings = true` | `embed_tokens` 与 `lm_head` 共享权重：$49,152 \times 2,048 = 100,663,296$ |
| Transformer 层数 `num_hidden_layers` | `16` | 每层含 Attention + SwiGLU MLP + 2 个 RMSNorm |
| 注意力头数（GQA） | `32` Query 头 / `8` KV 头 | `head_dim = 64`，4:1 分组查询注意力（GQA），显著降低 KV Cache 与显存占用 |
| Attention 投影参数（单层） | `q/o: 2048×2048`，`k/v: 2048×512` | $(4,194,304 \times 2) + (1,048,576 \times 2) = 10,485,760$ |
| SwiGLU MLP `intermediate_size` | `7,424`（无 bias） | `gate/up/down` 三矩阵：$3 \times (2,048 \times 7,424) = 45,613,056$ / 层 |
| RMSNorm（单层 + 末层） | $\varepsilon = 10^{-5}$ | 每层 $2 \times 2,048 = 4,096$；16 层合计 $65,536$；末层 `norm`: $2,048$ |
| 位置编码 `RoPE` | $\theta = 500,000$ | 上下文长度 `max_position_embeddings = 2048` |
| **总参数量（Meta 设备精确核验）** | **`998,311,936`（`0.9983B`）** | $100,663,296 + 16 \times 56,102,912 + 2,048 = 998,311,936$ |

> **与可解释性研究对齐**：该结构与 [`LucyLiv/llm-xray-interpretability`](https://github.com/LucyLiv/llm-xray-interpretability) 中的 TransformerLens / 激活探针工具完全兼容，且在验证阶段固定纳入了经典的 **IOI（Indirect Object Identification）** 基准提示词（`"When Mary and John went to the store, John gave a drink to"`），用于观察模型从“高频标点重复”逐步涌现出语法、语义和间接宾语识别能力的轨迹。

---

### 1.2 离线蒸馏零磁盘数据管线（Cosmopedia-v2）

- **数据来源**：`HuggingFaceTB/smollm-corpus` 的 `cosmopedia-v2` 子集（共 `104` 个 Parquet 分片，由开源大模型合成的高质量教材、博客与问答语料）。
  - **为什么选择离线蒸馏**：相比在 Colab 上同时部署老师模型做在线蒸馏（会吞噬大量显存和 CU 计费速率），直接读取合成高质量教科书语料等效于**零老师推理开销的离线蒸馏**，把全部 GPU 显存和算力都集中在学生模型预训练上。
  - **划分方式**：分片 `0..102` 用于训练，分片 `103`（`val_row_group_idx=0` 前 `8` 个 micro-batch）永久留出作为固定验证集，确保不同步数、不同 GPU 间的 `val_loss` / `val_ppl` 严格可比。
- **零本地磁盘流式读取（`CosmopediaParquetStreamer`）**：
  - 使用 `huggingface_hub.HfFileSystem` 配合 `pyarrow.parquet.ParquetFile`，通过 HTTP Range 请求按 Row Group 按需拉取 `"text"` 列，不将数十 GB 语料写入 Colab 本地磁盘。
  - **EOS Packing**：将文档编码后追加 `eos_id = 0` 拼接进 `token_buffer`，每满 `seq_len + 1 = 2049` 个 token 切出 `(x, y) = (arr[:-1], arr[1:])` 用于 Next-Token Prediction 训练，无浪费 padding。
  - **行组级精确断点游标**：每次存盘记录 `cursor = {"epoch", "shard_idx", "row_group_idx", "row_in_rg"}` 与 `token_buffer`；断连或切卡恢复后直接通过 `row_groups=[rg]` 精确定位续读，无需重扫历史数据。

---

### 1.3 关键稳定训练与显存优化技术

1. **Depth-Scaled Residual Initialization（深度缩放初始化）**：
   - 常规线性层与 Embedding 使用 `initializer_range = 0.02` 初始化；
   - 对所有残差输出投影层（`o_proj.weight` 和 `down_proj.weight`）额外按 $\sigma_{\text{resid}} = \frac{0.02}{\sqrt{2L}}$（$L=16$，即 $\approx 0.00354$）缩放，抑制深层残差叠加导致的激活方差爆炸。
2. **WSD 学习率调度（Warmup-Stable-Decay）**：
   - 线性预热（`0 → warmup_steps=500`）：从 $0$ 升至峰值 $\text{lr} = 4 \times 10^{-4}$；
   - 稳定平台期（`500 → 0.85 * max_steps`）：保持峰值 `4e-4` 充分探索特征；
   - 余弦退火期（最后 `15%` 步数）：余弦衰减至 $\text{min\_lr} = 4 \times 10^{-5}$。
   - 这种设计非常适合**预算弹性停机**：平台期任一步存盘后若需提前终止或再接续，权重始终处于高质量训练态。
3. **全局批大小与硬件自适应探测（`select_hardware_plan` + `run_memory_probe`）**：
   - 固定 `global_batch_tokens = 524,288`（约 0.52M tokens/step）。
   - 启动时先运行一次真实前向+反向显存探测，若 OOM 则自动开启梯度检查点或将 `micro_batch_size` 折半，同时自动调整 `grad_accum = 524,288 // (mbs * 2048)`，保证跨卡切换时**每步有效 token 数完全不变**。
4. **Liger Kernel 算子融合**：
   - 在 CUDA 上自动启用 `liger-kernel`（`rope=True, swiglu=True, rms_norm=True, fused_linear_cross_entropy=True`），跳过将巨大 `(batch*seq, vocab_size=49152)` logits 张量完整物化到显存的过程，单卡显存峰值大幅下降并提升吞吐。
5. **T4（SM 7.5）vs L4（SM 8.9）双精度路线适配**：
   - **Tesla T4（15.6 GB，不支持硬件 BF16）**：采用 **FP32 Master 权重 + FP16 Autocast + `GradScaler` + `bitsandbytes` 8-bit AdamW** + `mbs=1, grad_accum=256`，把原本会超出 16GB 显存的 1B 训练稳定压在 `11.4–13.4 GB` 内。
   - **NVIDIA L4（23.7 GB，Ada Lovelace SM 8.9）**：自动切换为 **FP32 Master 权重 + 原生 BF16 Autocast + TF32 矩阵乘 + PyTorch `AdamW(fused=True)`**（无需 GradScaler）+ `mbs=4, grad_accum=64`，峰值显存 `~19.1 GB`，算力利用率 100%。

---

## 2. 完整端到端执行步骤（按时间线与 Git Commit 索引）

> **注意**：`results/` 目录下的 `Sync training metrics and curves` 为守护进程自动同步的指标提交；以下重点索引全部**工程研发提交**。

### Phase 1：仓库初始化与单文件自包含架构（`7cb7659` → `ec016d2`）

1. **创建私有仓库并设计代码结构**（`7cb7659`）：
   - 将超参配置内嵌于 [`train_1b.py`](../train_1b.py)，确保即使只向远端上传单脚本也可独立启动；
   - 配套构建 [`configs/llama_1b.json`](../configs/llama_1b.json)、[`configs/llama_tiny_smoke.json`](../configs/llama_tiny_smoke.json)、[`scripts/plot_metrics.py`](../scripts/plot_metrics.py)、[`scripts/colab_supervisor.py`](../scripts/colab_supervisor.py)、[`scripts/build_colab_notebook.py`](../scripts/build_colab_notebook.py) 与 [`notebooks/train_1b_colab.ipynb`](../notebooks/train_1b_colab.ipynb)。
2. **多小时 Colab 运行加固**（`ec016d2`）：
   - 移除不必要的 `accelerate` 依赖；
   - 去除 `train_1b.py` 顶部的 `from __future__ import annotations`（兼容 `colab exec --env` 在脚本头部注入 `import os`）；
   - 将 `argparse` 的 `parse_args()` 改为 `parse_known_args()`（兼容 IPython 内核注入的 `-f` 参数）。

### Phase 2：本地 CPU 端到端冒烟测试与续训验证

在向 Colab 提交正式任务前，必须在本地 CPU 上用 tiny 配置（`3.2M` 参数）跑通全流程：

```bash
# 1. 语法编译检查
python3 -m py_compile train_1b.py scripts/colab_supervisor.py scripts/plot_metrics.py

# 2. 流式训练 3 步并验证时间触发 Checkpoint、严格 JSON（无非法 NaN）与 HF 导出
rm -rf /tmp/smoke_test_1b
python3 train_1b.py \
  --config configs/llama_tiny_smoke.json \
  --work-dir /tmp/smoke_test_1b \
  --max-steps 3 \
  --ckpt-minutes 0.01

# 3. 校验 metrics.jsonl 为严格标准 JSON
python3 -c "import json; [json.loads(l, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c))) for l in open('/tmp/smoke_test_1b/metrics.jsonl')]"

# 4. 验证断点续训到第 5 步
python3 train_1b.py \
  --config configs/llama_tiny_smoke.json \
  --work-dir /tmp/smoke_test_1b \
  --resume \
  --max-steps 5

# 5. 验证指标绘图与样本格式化输出
python3 scripts/plot_metrics.py \
  --metrics /tmp/smoke_test_1b/metrics.jsonl \
  --samples /tmp/smoke_test_1b/eval_samples.jsonl \
  --out-png /tmp/smoke_test_1b/curves.png \
  --out-md /tmp/smoke_test_1b/emergence.md

rm -rf /tmp/smoke_test_1b
```

同时验证了删除 `checkpoints/` 后仅凭 `export_latest/` 跨机器加载权重并续训、以及标准 `AutoModelForCausalLM.from_pretrained` 加载推理全部通过。

### Phase 3：Google Colab 无头 OAuth2 授权与硬件权限探测

1. 使用 [`scripts/colab_oauth_helper.py`](../scripts/colab_oauth_helper.py) 在无桌面/无浏览器沙盒中执行 PKCE OAuth2 授权流程，将受限权限（0600）的 ADC 凭证写入 `~/.config/colab-cli/adc_credentials.json`。
2. 后续所有 CLI 命令均通过显式指定凭证与策略运行（不触发本地 `gcloud auth`）：
   ```bash
   GOOGLE_APPLICATION_CREDENTIALS=~/.config/colab-cli/adc_credentials.json colab --auth=adc sessions
   GOOGLE_APPLICATION_CREDENTIALS=~/.config/colab-cli/adc_credentials.json colab --auth=adc usage
   ```
3. 对后端 `/tun/m/assign` 只读接口探测确认当前 **Colab Pro** 账号权限：
   - **有权限**：`G4`（仅 Standard shape）、`A100`（含 High-RAM）、`L4`、`T4`（含 High-RAM）、`TPU V6E1`、`TPU V5E1`；
   - **无权限（HTTP 400）**：`H100`（`Backend rejected accelerator 'H100'`）。

### Phase 4：T4 High-RAM 长跑验证与收敛基线（Step 1 → Step 104）

- 初版运行遇到 503 重试卡顿与分配超时后，通过 `60c3f08` 与 `72612f7`（设置 `COLAB_CLI_ASSIGN_RETRIES=0`、补充 `--high-mem` 与 T4 `AdamW8bit`）成功启动 T4 High-RAM。
- 随后通过 `3d5d84a` 解决远端断连问题后（见第 3 节坑 1–3），**T4 High-RAM 连续稳定运行超过 11 小时无任何中断**，验证了：
  - Step 1 → Step 104（`54.53M` tokens）：`train_loss` 从 **`11.1736` 稳步下降至 `7.3555`**（`ppl` 从 `71,223` 降至 `1,565`）；
  - Step 20 首个里程碑：验证集 `val_loss = 8.8290`、`val_ppl = 6,829.34`，并自动导出生成样本 [`results/emergence_samples.md`](../results/emergence_samples.md)；
  - 每 15 分钟自动保存并拉取到本地 `work/export_step_000104/`（19 个文件、约 `2.15 GB` BF16 分片）。

### Phase 5：架构加固与无缝升级切卡至 NVIDIA L4（`3d5d84a` → `add5e3a` → `a685b19` → `d5dc32c` → `7d2b44d`）

1. **停旧释槽**：待本地完整收齐 `work/export_step_000104`（19/19 文件）后，优雅停止 T4 会话 `pretrain1b`，释放 Colab Pro 唯一并发 GPU 槽位（余额 `313.57 CU`）。
2. **成功抢占 NVIDIA L4**：在 `G4`/`A100` 返回 HTTP 503 后，成功分配到 **NVIDIA L4（23.7 GB 显存，原生 BF16，仅 `2.73 CU/hr`）**。
3. **攻克大文件上传与冷启动震荡**：
   - 新增 **12 MB 4 线程并发分块上传 + 远端 SHA256 严格校验**（`a685b19`），将 `2.15 GB` Step 104 权重完整无损传送至 L4；
   - 新增 **仅权重续训 100 步学习率线性重预热**（`d5dc32c` → `7d2b44d`），彻底消除冷优化器第一步震荡，在 L4 上实现 Step 105 → Step 107 平滑承接与 `~2.8×` 吞吐加速！

---

## 3. 7 个真实生产级工程踩坑与根因复盘

### 坑 1：前台 `colab exec` 长连接断连导致 Colab 容器销毁、进度全部白跑
- **现象**：早期版本在 `colab_supervisor.py` 中直接用前台子进程执行 `colab exec --timeout 0 -f train_1b.py`。训练分别跑到 Step 8 与 Step 1 时，一旦本地沙盒休眠或 WebSocket 波动，`colab_cli` 立刻抛出 `RuntimeError: Connection was lost.`（返回码 1），紧接着 supervisor 的 `finally:` 块执行 `colab stop`，**直接把还没来得及存盘的远端容器和全部权重销毁**。
- **根因**：Jupyter WebSocket 是短生命周期交互通道，不适合作为长达十余小时训练进程的存活绑定；且本地代理 token 默认约 1 小时过期，断链即触发异常退出。
- **解法**（提交 [`3d5d84a`](../scripts/colab_supervisor.py)）：
  1. 在 [`launch_remote_training`](../scripts/colab_supervisor.py) 中通过极短的 `colab exec` 在远端容器内以 `start_new_session=True, close_fds=True, stdin=DEVNULL` 拉起独立守护包装进程，标准输出重定向至 `/content/work/train.log`，退出码原子写入 `/content/work/train.exit`；
  2. 在 [`poll_remote_training`](../scripts/colab_supervisor.py) 中每次只建立短连接查询进程存活、增量读取最多 `64 KB` 日志追加到本地 `logs/colab_train.raw.log`；
  3. 加入 **5 次断连容错保护**：偶发网络失败先调 `colab sessions` 刷新 proxy token 并确认服务端会话是否仍在；只要会话还在、连续失败 < 5 次，**绝不调用 `colab stop`**；并记录 `known_endpoint` 作为最终 `stop_session_safe` 兜底防止漏停孤儿实例。

### 坑 2：T4 上首个存盘点设在 Step 20 / 每 500 步，时间窗口过长
- **现象**：T4 上每步约需 5.5 分钟，到 Step 20 需 ~1.8 小时、500 步需 ~44 小时，任何早期波动都会导致数小时算力白费。
- **解法**（提交 [`3d5d84a`](../train_1b.py)）：
  - 在 [`train_1b.py`](../train_1b.py) 新增 `--ckpt-minutes` / `PRETRAIN_CKPT_MINUTES`（默认 `15.0` 分钟）；
  - 每步结束只要时间距离上次存盘达到 15 分钟即保存完整断点与 `export_latest/`（同时保留本地最多 2 份最新 `work/export_step_*`）；
  - 为防止 `work/export_step_*` 在下载 19 个文件的过程中因沙盒休眠出现半成品混杂目录（实际观测到一次跨休眠下载导致 107/113 分片混杂且缺少 shard 8），后续在 [`sync_export_and_release`](../scripts/colab_supervisor.py) 加入了 `.export_step_*.tmp` 原子暂存目录，确认 19 个文件与 `trainer_state.json` 齐全后再原子重命名。

### 坑 3：跨 Session 续训覆盖历史指标 & `rc` 未初始化 & 高频无用 Push
- **现象**：① 第二轮新容器从 step 0 起跑时，supervisor 直接用远端 `metrics.jsonl` 覆盖本地文件，洗掉了第一轮 8 步数据（当时幸好留在旧 commit `cbc0be7`）；② 每次 30 秒轮询都执行一次 `git commit/push`；③ 若 `main()` 的 `try` 块在给 `rc` 赋值前抛异常，后续 `if rc != 0:` 会触发 `NameError`。
- **解法**（提交 [`3d5d84a`](../scripts/colab_supervisor.py)）：
  - 实现 [`_merge_metrics`](../scripts/colab_supervisor.py) 与 [`_merge_samples`](../scripts/colab_supervisor.py)：只保留本地 `step < remote_min_step` 的历史记录，并与远端记录按键去重合并升序写出；
  - 维护 `last_pushed_step`，仅当步数真正前进时才提交推送 GitHub；
  - 在进入 `try:` 前显式初始化 `rc = 1`；此外同步修复了 `train_1b.py` 首步 `grad_norm=NaN` 写入非标准 JSON 的问题（改为有限性校验，非有限值写为 `null`）。

### 坑 4：Colab Pro 单并发槽位 HTTP 412 与 `G4 --high-mem` 400
- **现象**：在保持旧 T4 会话运行的情况下试探高算力卡时，`G4 --high-mem` 返回 HTTP 400（不支持 High-RAM），而 `G4`（Standard）返回 **HTTP 412 (`Allocation refused: precondition failed`)**。
- **根因**：当前 Colab Pro 账号同时只能分配 **1 个活跃 GPU 运行时**；且 `G4` 仅有 Standard 形状，传 `--high-mem` 会直接被后端拒绝；另外 `TPU V6E1` / `V5E1` 默认 120s HTTP 超时偏短，容易误判失败。
- **解法**（提交 [`add5e3a`](../scripts/colab_supervisor.py)）：
  - 在 [`_build_accel_candidates`](../scripts/colab_supervisor.py) 中明确 `G4` 不加 `--high-mem`，且加入 `V6E1`/`V5E1` TPU/XLA 备选路线（将 `COLAB_CLI_REQUEST_TIMEOUT` 提升至 `240s`）；
  - 确认本地 `work/export_step_000104` 19/19 文件完整后，先优雅 `colab stop -s pretrain1b` 释放唯一并发槽位，随后成功抢占到 **NVIDIA L4**。

### 坑 5：`colab upload` 整包发送 200MB 分片触发 30 秒写超时
- **现象**：切到 L4 后，supervisor 尝试上传 `work/export_step_000104/` 的 `200 MB` safetensors 分片，全部报 `[colab] Upload failed: ('Connection aborted.', TimeoutError('The write operation timed out'))`。
- **根因**：查看 `colab_cli/contents.py` 源码发现，`colab upload` 会把整份文件读取并 base64 编码为一个约 **270 MB 的单次 JSON PUT 请求**发送给 `/api/contents/...`，而其超时设置为 `(30, 300)`——代理连接或服务端写入在单包过大时于 30 秒左右直接断开；而小文件可秒传成功。
- **解法**（提交 [`a685b19`](../scripts/colab_supervisor.py)）：
  - 新增 [`upload_file_chunked`](../scripts/colab_supervisor.py)：对 `>12 MB` 文件切分为 `12 MB` 小块，使用 4 线程 `ThreadPoolExecutor` 并发 PUT 至远端 `/content/work/.upload_tmp/`（每块最多 3 次指数退避重试）；
  - 上传前先检查远端目标文件大小与 **SHA256** 是否已匹配（幂等断点跳过，如 shard 1 测试上传后即自动跳过）；全部分块上传完成后在远端流式拼装并再次核验 SHA256，最后原子替换目标文件；
  - 在 [`seed_remote_export`](../scripts/colab_supervisor.py) 中强制**最后上传 `trainer_state.json`**，且任何文件失败即抛出 `RuntimeError`，彻底杜绝“半截权重”或“误从 step 0 重训”事故。

### 坑 6：跨卡“仅权重续训”时冷启动 AdamW 引发剧烈 Loss 震荡（极经典深度学习坑！）
- **现象（真实数据惊心动魄）**：
  - L4 从 Step 104 的 `export_latest` 恢复权重后，**Step 105 的前向计算完全正确**：`train_loss = 7.34762`、`grad_norm = 2.0116`（与 T4 Step 104 的 `7.3555` 无缝衔接！）。
  - **但紧接着 Step 106–110 发生剧烈震荡与梯度爆炸**：
    - Step 106：`loss = 10.56254`（`gnorm = 50.94`）
    - Step 107：`loss = 9.36558`（`gnorm = 27.80`）
    - Step 108：`loss = 13.85634`（`gnorm = 44.93`）
    - Step 110：**`loss = 11.76917`**（`gnorm = 139.64`）
- **深度原理解析**：
  - `export_latest` 仅保存模型权重，**不保存 ~4 GB 的优化器动量状态（`m_t, v_t`）**。
  - 当新容器上的 AdamW 从 `m_0 = 0, v_0 = 0` 冷启动，而 `get_wsd_lr(105)` 直接给出 `lr = 8.4e-5`（是正常 Step 1 学习率 `8.0e-7` 的 **105 倍**）时，经过偏置修正后的第一步更新为：
    $$\Delta \theta_1 = -\eta \cdot \frac{m_1 / (1 - \beta_1)}{\sqrt{v_1 / (1 - \beta_2)} + \varepsilon} = -\eta \cdot \frac{(1-\beta_1)g_1 / (1-\beta_1)}{\sqrt{(1-\beta_2)g_1^2 / (1-\beta_2)} + \varepsilon} \approx -\eta \cdot \operatorname{sign}(g_1)$$
  - **无论当前模型权重本身多么接近局部最优解、无论梯度多小，冷 AdamW 在第一步都会对全部 9.98 亿个参数（包括非常敏感的 RMSNorm 缩放参数和注意力层）统一迈出高达 $\pm 8.4 \times 10^{-5}$ 的等幅步长**，瞬间把已经收敛良好的模型“踢飞”出损失山谷！
- **解法与效果验证**（提交 [`d5dc32c`](../train_1b.py) → [`7d2b44d`](../train_1b.py)）：
  - 在 [`try_load_checkpoint`](../train_1b.py) 中当从 `export_latest` 恢复（或因跨优化器/跨硬件跳过 `optimizer.pt`）时标记 `"weights_only": True`；
  - 在 [`main`](../train_1b.py) 中检测到 `weights_only=True` 时，自动启用 **`re_warmup_steps = 100` 步线性学习率重预热**（将 Step 105 起始学习率降为 $8.4 \times 10^{-5} / 100 = 8.4 \times 10^{-7}$，与正常 Step 1 完全一致，让 AdamW 的二阶矩 $v_t$ 平滑积累后再线性回到 WSD 正常轨迹）；
  - 清洗震荡期指标后在同一 L4 上重启验证，**震荡瞬间消失**，恢复如丝般顺滑的收敛（见第 4.2 节对比表）。

### 坑 7：沙盒 GitHub 代理不支持 `uploads.github.com` 上传 Release 附件
- **现象**：到达步数后 `gh release create` 能访问 `github.com` / `api.github.com`，但向 `uploads.github.com` 上传 `200 MB` safetensors 附件时返回 `HTTP 401: Bad credentials`。
- **根因**：当前云端环境的托管 GitHub 凭证代理仅覆盖主域 Git 推送与核心 API，未对 Release 二进制上传子域注入凭据。
- **解法**（提交 [`add5e3a`](../scripts/colab_supervisor.py)）：
  - 在 [`sync_export_and_release`](../scripts/colab_supervisor.py) 中识别 `401 / Bad credentials` 后将其置为 `last_release_step = -1` 优雅禁用重复尝试，确保不阻塞每轮指标、曲线、生成样本同步和本地 2 份最新 `work/export_step_*` 完整备份；
  - 如需将最终 ~2.1 GB 模型权重长期归档云端，可在训练完成后通过你的 Hugging Face Token 推送至 HF Hub，或在 Colab Notebook 中拷贝至 Google Drive。

### 坑 8：Step 250 验证评估触发 L4 22GB CUDA OOM（Liger Eval 回退 + 梯度未释放）
- **现象**：凌晨跑至 Step 250 首次常规验证评估时，[`evaluate_validation`](../train_1b.py) 在 `out = model(input_ids=x, labels=y)` 抛出 `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.50 GiB`（L4 总显存 `22.03 GiB`，已分配 `19.82 GiB`，仅剩 `989 MiB`）。
- **根因（双重显存叠加）**：
  1. 原训练循环只在**下一步开头**才调用 `optimizer.zero_grad(set_to_none=True)`，进入验证评估时 GPU 仍保留 **~3.72 GiB** 的 FP32 梯度张量（叠加 ~3.72 GiB 权重与 ~7.44 GiB AdamW 状态，静态基准已达 **14.88 GiB**）；
  2. `evaluate_validation` 切换为 `model.eval()` 后，Liger Kernel 的 `lce_forward` 会从融合线性交叉熵回退至标准 `ForCausalLMLoss`，一次性物化完整 `[mbs=4, seq=2048, vocab=49152]` 维度 Logits——仅 BF16 Logits（`0.75 GiB`）、上采样 FP32 Logits（`1.50 GiB`）及 `cross_entropy` 内部缓冲（`1.50 GiB`）即额外申请超过 `3.75 GiB`，直接突破 `22.03 GiB` 显存上限。
- **解法与线上保活恢复**（提交 [`9bf74b6`](../train_1b.py)）：
  - 在旧守护进程尚未触发 `finally: colab stop` 前紧急终止，**保住存活的 L4 实例与完整优化器断点 `/content/work/checkpoints/step_000248`**（免去再次冷启动重预热）；
  - 在训练循环 `optimizer.step()` / `scaler.update()` 后**立即调用 `optimizer.zero_grad(set_to_none=True)`**，先释放 ~3.72 GiB 梯度再进入评估或存盘；
  - [`evaluate_validation`](../train_1b.py) 改为逐条序列切片前向（`b=1`、`use_cache=False`）并显式 `del` 与 `torch.cuda.empty_cache()`（验证集均为无 padding 满长 `2048` token 打包，逐条 loss 均值与整批均值数学严格等价）；
  - [`generate_samples`](../train_1b.py) 及时释放生成张量并在恢复 gradient checkpointing 时显式重置 `model.config.use_cache = False`；[`try_load_checkpoint`](../train_1b.py) 改用 `map_location="cpu"` 加载 `model.pt` / `optimizer.pt` / `scaler.pt` 并立即 `del` + `gc.collect()`，杜绝恢复断点时 GPU 瞬时双份 7.44 GiB 优化器状态；
  - 从 `step_000248` 完整续训重启后，**Step 250 验证评估与 6 组涌现样本一次通过**，VRAM 稳控在 `19.9 GB`。

### 坑 9：Colab Pro ~9.5 小时容器回收导致未回传步数丢失 → 接入 Hugging Face 私有仓库实时云备份
- **现象**：上一台 L4 容器在通过 Step 250 并跑至 Step 256 后约 1 小时（累计运行约 **9.5 小时**，当时云端对话沙盒已进入休眠），Colab Pro 后端自动回收了容器（回收后速率立即归 `0.00 CU/hr`，无空烧）；由于 2.1 GB 断点仅存于 Colab 临时盘且沙盒休眠未能及时拉回，重新分配新 L4 后只能从本地最新校验断点 `export_step_000248` 恢复，损失了约 8–30 步（同时发现旧串行 `colab download` 在断连实例上容易逐文件超时）。
- **解法与架构升级**（提交 [`eb6fe94`](../scripts/colab_supervisor.py) → [`74df0c1`](../train_1b.py)）：
  - **4 线程并发下载 + 断连秒退**：在 [`colab_supervisor.py`](../scripts/colab_supervisor.py) 新增 [`download_files_parallel`](../scripts/colab_supervisor.py)，大幅加速本地拉取并在遇到 401/403/404/410 时立即取消队列防止卡死；
  - **Colab → Hugging Face 私有仓库直传**（[`HFHubCheckpointSyncer`](../train_1b.py)）：创建私有仓库 `LucyLiv/colab-1b-pretrain-ckpt`，每 15 分钟存盘后在后台线程**零阻塞**直传 `export_latest/` 全部 19 个分片及 `logs/{metrics.jsonl,eval_samples.jsonl,status.json}`（**实测 49.0 秒完成 2.1 GB 首传**，每 500 步及结束时自动打 `step-XXXXXX` tag）；
  - **新容器直拉续训 + 日志自动找回**：新容器启动时由 Colab 直接从 HF 千兆网拉取最新权重（跳过缓慢的沙盒中转上传），supervisor 同步从 HF `logs/` 合并补齐历史指标至 GitHub；
  - **连续优化器步数重预热**（[`_get_optimizer_step`](../train_1b.py)）：将重预热进度绑定到真实的 AdamW `optimizer.state["step"]`，即使在重预热中途热重启也不会重头来过或产生学习率跳变；
  - **HF 历史自动压缩防爆仓 + Notebook 后台执行接管**：
    - 全参预训练权重难以块级去重，按每 15 分钟一次（4 天 ~370 次）会远超 HF 100 GB 免费私有配额。因此在 [`HFHubCheckpointSyncer`](../train_1b.py) 增加 `--hf-squash-every 4` 与 `--hf-milestone-interval 1000`：**每满 4 次上传（以及每个 1,000 步里程碑打 tag 前）自动执行 `super_squash_history`**，将仓库体积永久锁死在 `~2.2–10 GB`；同时支持启动时自动恢复 `logs/{metrics.jsonl,eval_samples.jsonl}` 并跳过 `code/*` 目录。
    - 观察到对话静默休眠后 CLI 后台进程易因 Jupyter 内核处于 `IDLE` 在 20–30 分钟内被回收；现已切换为 **Colab Pro 官方 Notebook +「后台执行 (Background execution)」** 前台运行（见 [`notebooks/colab_1b_pretrain.ipynb`](../notebooks/colab_1b_pretrain.ipynb)），关电脑也能稳跑 22 小时并自动备份至 `LucyLiv/colab-1b-pretrain-ckpt`。
  - **安全隔离**：`HF_TOKEN` 仅通过环境凭据注入远程子进程内存，绝不写入 CLI 参数、日志、配置文件或 Git 仓库。

---

## 4. 实测硬件基准、收敛进展与训练后学习路线图

### 4.1 T4 High-RAM vs NVIDIA L4 vs NVIDIA A100 80GB 实测对比

| 指标 | Tesla T4 (High-RAM) | NVIDIA L4 (Standard) | **NVIDIA A100-SXM4-80GB (High-RAM)** | 说明 |
| --- | --- | --- | --- | --- |
| 显存与计算能力 | `15.6 GB` (SM 7.5) | `23.7 GB` (SM 8.9 Ada) | **`81.9 GB` (SM 8.0 Ampere)** | A100 关闭梯度检查点（省 33% 重算） |
| 训练精度与优化器 | FP32 Master + FP16 Autocast + GradScaler + `AdamW8bit` | FP32 Master + BF16 Autocast + `AdamW(fused)` | FP32 Master + **BF16 Autocast** + `AdamW(fused)` | 功耗 `375W/400W`，利用率 **`100%`** |
| Micro-Batch × Accum | `1 × 256`（524,288 tok/step） | `4 × 64`（524,288 tok/step） | **`16 × 16`（524,288 tok/step）** | A100 显存占用 `67.6 GB` 黄金甜点位 |
| 实测吞吐 `tok/s` | `~1,570–1,605 tok/s` | `~4,420–4,700 tok/s` | **`~28,845–29,433 tok/s`** | **L4 的 6.4×、T4 的 18.4×**（MFU **`~56.5%`**） |
| 单步耗时 `step_sec` | `~328 秒/步` | `~117 秒/步` | **`~17.8 秒/步`** | ~18 秒吞下 52.4 万 tokens |
| Colab 计费速率 | `2.17 CU/hr` | `2.73 CU/hr` | **`13.10 CU/hr`** | 综合性价比 **`~7.5M tok/CU`**（比 L4 高 **~27%**） |

### 4.2 关键节点收敛数据记录（含冷启动重预热前后对照）

| 阶段 / 步数 | 累计 Tokens | Train Loss | Train PPL | Val Loss / PPL | Grad Norm | 吞吐 (`tok/s`) | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Step 1** (T4) | `0.52M` | `11.1736` | `71,223` | — | `null` (Scaler溢出回退) | `1,599` | 随机初始化起点（理论值 $\approx \ln 49152 \approx 10.80$） |
| **Step 20** (T4) | `10.49M` | `8.8673` | `7,096` | **`8.8290 / 6,829`** | `4.96` | `1,605` | 首个验证点，样本主要为标点/换行 |
| **Step 60** (T4) | `31.46M` | `~7.8` | `~2,440` | — | `~2.2` | `~1,600` | 稳定学习高频词与基本句法 |
| **Step 104** (T4) | `54.53M` | `7.3555` | `1,565` | — | `2.27` | `1,601` | 切卡前最后完整断点（19 分片 SHA256 校验通过） |
| *(反面对照：无重预热 Step 106→110)* | `57.67M` | `10.56 → 13.86 → 11.77` | `>129,000` | — | `50.9 → 139.6` | `4,477` | **`lr=8.4e-5` 冷 AdamW 震荡，已清洗重跑** |
| **Step 105** (L4 + 重预热) | `55.05M` | **`7.3476`** | `1,552` | — | `2.01` | **`4,474`** | `lr=8.40e-7` 平滑接棒，无任何震荡 |
| **Step 106** (L4 + 重预热) | `55.57M` | **`7.3508`** | `1,557` | — | `2.03` | **`4,477`** | `lr=1.70e-6`，梯度平稳 |
| **Step 107** (L4 + 重预热) | `56.10M` | **`7.3321`** | **`1,529`** | — | **`1.95`** | **`4,423`** | `lr=2.57e-6`，重新进入稳步下降通道 |
| **Step 249** (L4 稳态) | `130.55M` | `5.8331` | `341.4` | — | `3.26` | **`4,746`** | 重预热已于 Step 204 收官（`lr=1.99e-4`），夜间无人值守稳定推进 |
| **Step 250** (L4 验证里程碑) | `131.07M` | **`5.8137`** | **`334.9`** | **`5.8371 / 342.8`** | `1.82` | `4,541` | 修复坑 8 后一次通过验证；`val_ppl` 较 Step 20（`6,829`）降幅近 **20×**，开始生成高频功能词与 Markdown 语法 |
| **Step 256** (L4 HF 首传节点) | `134.22M` | `5.7387` | `310.7` | — | `1.62` | `4,467` | 新 L4 热重启零丢步保存；后台 49.0s 直传私有 HF 仓库（23 文件齐全） |
| **Step 257** (L4 连续重预热) | `134.74M` | **`5.7352`** | **`309.6`** | — | **`0.94`** | **`4,642`** | `opt_step=8 -> 9/100` 连续重预热（`lr=1.85e-5`），曲线丝滑衔接 |
| **Step 265** (HF 接力找回) | `138.94M` | `5.67` | `~290` | — | — | `~4,650` | 容器回收前自动直传 HF，下一台新 L4 直接秒拉接棒 |
| **Step 273** (Notebook 交接点) | `143.13M` | **`5.5969`** | **`269.6`** | — | **`0.44`** | **`4,671`** | HF 已压平为单提交（~2.2 GB，含 `code/train_1b.py` 与完整 1–273 日志），交由 Colab Pro 官方 Notebook 后台接力 |
| **Step 500** (A100 验证节点) | `262.14M` | `5.0323` | `153.3` | **`5.0215 / 151.6`** | `0.52` | **`29,378`** | A100 80GB 全速（`17.85s/step`），开始生成 `cup water` / `data` 等主题实词 |
| **Step 750** (A100 验证节点) | `393.22M` | `4.1146` | `61.2` | **`4.0598 / 58.0`** | `0.26` | `28,932` | Loss 大幅跳水，故事提示出现 `discovered hidden and treasures` 短语 |
| **Step 1,000** (A100 里程碑 tag) | `524.29M` | `3.7430` | `42.2` | **`3.6848 / 39.8`** | `0.26` | **`29,395`** | HF 自动压平并打 **`step-001000`** tag；IOI 提示涌现 `John Mary`，Python 出现代码块 ```` ``` ```` |
| **Step 1,250** (A100 验证节点) | `655.36M` | `3.5323` | `34.2` | **`3.4953 / 32.96`** | `0.20` | **`29,378`** | `val_ppl` 破 33；Python 提示输出 `function takes arguments ... \ndef` |
| **Step 1,456** (A100 最新同步) | `763.36M` | `3.4246` | `30.71` | — | `0.20` | `28,845` | HF 仓库仅 **2 条提交**（自动 `super_squash_history` 于 Step 1,405 生效） |
| **Step 1,500** (A100 验证节点) | `786.43M` | `3.4194` | `30.55` | **`3.3659 / 28.96`** | `0.21` | `28,753` | `val_ppl` 首破 30；光合作用提示涌现 `sunlight / leaves / wavelengths / atmosphere` |
| **Step 1,750** (A100 验证节点) | `917.50M` | `3.3266` | `27.84` | **`3.2700 / 26.31`** | `0.21` | `28,978` | 故事提示出现引号对话结构，牛顿定律涌现 `force / mass / object` |
| **Step 2,000** (A100 里程碑 tag) | `1,048.58M` | `3.2505` | `25.80` | **`3.1983 / 24.49`** | `0.23` | `28,957` | 突破 **1.0B tokens**，HF 自动压平并打 **`step-002000`** tag；天空问答涌现 `atmosphere / horizon / colors` |
| **Step 2,250** (A100 验证节点) | `1,179.65M` | `3.1877` | `24.23` | **`3.1342 / 22.97`** | `0.24` | `29,113` | `val_ppl` 逼近 **23**；教科书提示出现 `photosynthesis` / `Section 1 What Light?` 结构 |
| **Step 2,356** (A100 会话断点) | `1,235.22M` | `3.1218` | `22.69` | — | `0.28` | **`29,426`** | 连跑 **10.86 小时**后达到单会话上限断开；`lr` 仍处恒定高学习率 **`4.0e-4`** |
| **Step 2,400** (WSD 退火重启) | `1,258.29M` | `3.1768` | `23.97` | **`3.0750 / 21.65`** | `0.23` | `29,370` | 50 步平滑重预热尾段（`lr=3.52e-4`），`val_loss` 已显著下降 |
| **Step 2,500** (WSD 退火中) | `1,310.72M` | `3.1395` | `23.09` | **`3.0744 / 21.64`** | `0.20` | `29,360` | 进入余弦退火（`lr=3.48e-4`） |
| **Step 2,600** (WSD 退火中) | `1,363.15M` | `3.0120` | `20.33` | **`3.0145 / 20.38`** | `0.18` | `29,341` | `lr=2.10e-4`，Loss 逼近 `3.0` 大关 |
| **Step 2,700** (WSD 退火中) | `1,415.58M` | `2.9681` | `19.46` | **`2.9532 / 19.17`** | `0.16` | `29,219` | `lr=6.88e-5`，**双双跌破 `3.0` Loss 与 `20.0` PPL！** |
| **Step 2,800** (**最终退火毕业**) | **`1,468.01M`** | **`2.9490`** | **`19.09`** | **`2.9298 / 18.72`** | **`0.15`** | **`29,324`** | `lr=1.00e-5` 退火收官，自动打 **`step-002800`** tag 并压平 HF 仓库为 1 条提交，随后自动释放 A100 停机 |

### 4.3 最终结项总结（已完成）

- **最终核心指标**：
  - 总参数量：**`998,311,936`（`1.00B`）**；
  - 总训练步数与数据量：**`2,800` 步 / `1,468,006,400` tokens（约 `1.47B tokens`）**；
  - 独立验证集（`shard 103`）：`val_loss` 从 **`8.8290`（Step 20）** 降至 **`2.9298`（Step 2,800）**，`val_ppl` 从 **`6,829`** 降至 **`18.72`**（**下降 365 倍**！）；
  - **WSD 余弦退火收益验证**：最后 444 步（`Step 2,250 → 2,800`，约占总训练量 14.1% 退火窗口），仅凭把学习率从 `4.0e-4` 平滑余弦降至 `1.0e-5`，就将 `val_loss` 额外压低 **`-0.2044` nats**（`val_ppl` 从 `22.97` 降至 `18.72`，降幅 **`-18.5%`**）。
- **算力消耗与归档状态**：
  - 本轮退火历时 **`2.30 小时`** 后已自动调用 `runtime.unassign()` 释放 A100（`Active assignments: 0`，`0.00 CU/hr`，零空烧），账户最终剩余 **`11.93 CU`**（足够未来在 L4/T4 上跑 ~4–5 小时可解释性实验或 SFT 测试）；
  - 私有 Hugging Face 仓库 `LucyLiv/colab-1b-pretrain-ckpt` 已压平为 **1 条提交（~2.2 GB）**，完整保留 **`step-001000`、`step-002000`、`step-002800`** 三个里程碑 tag；
  - 本仓库 `results/` 完整保存了 `2,800` 步指标、高清训练曲线图 [`results/training_curves.png`](../results/training_curves.png) 及全部 `90` 组涌现生成样本 [`results/emergence_samples.md`](../results/emergence_samples.md)。

---

### 4.4 训练完成后的系统学习路线图

训练已完成，建议按以下 4 步精读并实验本项目成果：

1. **精读核心代码（从简单到复杂）**：
   - 先看 [`configs/llama_1b.json`](../configs/llama_1b.json) 与 [`scripts/plot_metrics.py`](../scripts/plot_metrics.py)（理解评价指标与可视化）；
   - 再精读 [`train_1b.py`](../train_1b.py)：重点看 `CosmopediaParquetStreamer`（流式打包）、`apply_depth_scaled_init`（残差缩放）、`try_enable_liger`（算子融合探测）、`select_hardware_plan`（精度路由）、`HFHubCheckpointSyncer`（后台上传 + `super_squash_history` 防爆仓）与 `get_wsd_lr`（WSD 余弦退火）；
   - 最后看 [`scripts/colab_supervisor.py`](../scripts/colab_supervisor.py)：体会云端异构算力调度、进程守护、分块校验传输与幂等合并机制。
2. **分析训练动态与涌现节点**：
   - 对比 [`results/training_curves.png`](../results/training_curves.png) 与 [`results/emergence_samples.md`](../results/emergence_samples.md)：观察 `Step 20 → 250 → 500 → 1,000 → 2,000 → 2,800` 处 `val_ppl` 跨越阈值时，模型从纯标点复读演进到主题实词、Markdown/代码块结构与物理概念关联的过程。
3. **直接从私有 Hugging Face 仓库加载不同里程碑做温度采样生成实验**：
   ```python
   import torch
   from transformers import AutoModelForCausalLM, AutoTokenizer

   repo_id = "LucyLiv/colab-1b-pretrain-ckpt"
   revision = "step-002800"  # 可切换对比: "step-001000" / "step-002000" / "step-002800"

   tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
   model = AutoModelForCausalLM.from_pretrained(
       repo_id,
       revision=revision,
       torch_dtype=torch.bfloat16,
       device_map="auto",
   )
   model.eval()

   for prompt in [
       "When Mary and John went to the store, John gave a drink to",
       "Question: Why is the sky blue during a clear afternoon? Answer step by step:\n",
       "A Beginner's Guide to Python Generators:\nIn Python, a generator function uses the `yield` keyword to",
   ]:
       inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
       with torch.no_grad():
           out = model.generate(
               **inputs,
               max_new_tokens=96,
               do_sample=True,
               temperature=0.7,
               top_p=0.9,
               repetition_penalty=1.15,
               pad_token_id=tokenizer.eos_token_id,
           )
       print(tokenizer.decode(out[0], skip_special_tokens=True))
       print("-" * 60)
   ```
4. **结合可解释性仓库追踪“能力涌现机理”**：
   - 本模型的标准 `LlamaForCausalLM` 权重可直接配合 [`LucyLiv/llm-xray-interpretability`](https://github.com/LucyLiv/llm-xray-interpretability) 使用，直接对比 `step-001000`、`step-002000` 与 `step-002800` 三个里程碑 tag 下，**IOI（`"When Mary and John went to the store, John gave a drink to"`）** 注意力头（Name Mover Heads / S-Inhibition Heads）与 Induction Heads 是如何逐步分化并固化的。

---

*项目圆满结项于 `2026-12-21`（`Step 2,800` / `1.47B tokens` / `val_loss = 2.9298` / `val_ppl = 18.72`）。*
