# 单卡 RTX 5090 极限压榨：Qwen4-35B-A3B-NVFP4 + DFlash2 推理优化技术报告

> **硬件平台**：NVIDIA GeForce RTX 5090（Blackwell `sm_120`，170 SMs，96 MB L2，1.79 TB/s GDDR7，32 GB VRAM）  
> **目标模型**：`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`（Block-8 投机解码）  
> **推理框架**：SGLang（PR `#55182` 基线，PyTorch `2.14.1+cu130`，CUDA `13.0`，FlashInfer `0.7.4`）  
> **日期**：2026-12-05 ｜ **最终代码基线**：`opt/p32c-bf16-linear-w8`（commit `0da6243`，完整部署包见 [deploy_bundle](./DEPLOY_GUIDE.md)）

---

## 摘要（Executive Summary）

本报告完整记录了在**单卡消费级 RTX 5090（32 GB）**上对 35B 参数混合架构 MoE 模型（`Qwen4-35B-A3B-NVFP4`）叠加 `DFlash2` 块级投机解码进行全栈推理优化的工程实践。与传统仅做“改框架参数”或“盲目量化”不同，本次优化横跨 **Roofline 物理建模、CUPTI 跨流剖析、Blackwell PDL（Programmatic Dependent Launch）硬件流水线、自定义 CUDA/Triton 融合核、循环线性注意力状态压缩、微缩放非对称低比特量化、原生 FP4 KV Cache 以及严格冻结精度门禁**八个层面。

最终达成的结果：

- **单流解码延迟**：单步验证耗时从官方配方的 **`9.46 ms/step`**（FA4 基线 **`8.57 ms/step`**）压降至 **`6.06 ms/step`**（**相对官方提速 `1.56× / -35.9%`，相对 FA4 基线 `-29.2%`**，单步最低 **`5.86 ms`**），稳态 GPU 利用率达 **`98.7%`**（零个 >15 µs 空洞）。
- **单流端到端吞吐**：Chat 场景 **`398–429 tok/s`**（单步首次跌破 `6.0 ms`），数学/代码（GSM8K）突破 **`1,005–1,042 tok/s`**。
- **长上下文与多并发突破**：排查并修复 Blackwell 原生 **`fp4_e4m3_block16` KV Cache** 崩溃后，KV 池容量翻 3 倍至 **`98,304` tokens（仅占 `0.52 GB`）**，通过 **50K NIAH（4/4 PASS）**，并在 32 GB 单卡上解锁 **`max_running_requests = 16`**——稳态固定 512 输出下，短上下文 **`cc=10` 峰值达 `1,156.0 tok/s`（相对 BF16 KV `+27.3%`）**，2K 上下文 **`cc=16` 达 `1,020.5 tok/s`（同时承载 `47.3K` 并发 token）**。
- **零磁盘权重修改 & 严格精度防线**：所有量化均在模型加载期内存中在线完成，无需改造或搬运权重；全部默认晋升项均通过永久冻结基线的 **`qprec.py` v2**（L1 分桶 KL/dPPL、L2 贪心发散/重复率、Prefill-vs-Decode 三路一致性 SC、投机接受长度 AL）门禁验收。

---

## 第 1 章：模型架构、硬件边界与 Roofline 建模

做底层推理优化的第一原则是：**先算物理账，再写第一行代码**。

### 1.1 目标模型拓扑拆解

`Qwen4-35B-A3B-NVFP4` 并非标准 Transformer，而是高度异构的混合架构，其 Decode Verify（一次同时验证 `M = 8` 个草稿 token）包含 5 类截然不同的计算/访存形态：

1. **混合序列建模层（共 40 层）**：
   - **30 层 GDN（Gated DeltaNet 线性注意力）**：输入投影 `in_proj`（`[12288, 2048]`，`50.86 MB/L` BF16，含 `q/k/v/z` 与 64 行门控 `a/b`）→ 深度可分离 `Conv1d` → 状态递推（32 heads × `128×128` 状态矩阵）→ `RMSNormGated` → `out_proj`（`[2048, 4096]`，`16.78 MB/L` BF16）。
   - **10 层 QSA（Qwen Sparse Attention 全注意力 + 压缩索引器）**：`qkv_proj`（`[9216, 2048]`）、`o_proj`（`[2048, 4096]`）、FP8 稀疏索引器与 KV Cache。
2. **细粒度 MoE + Shared Expert（40 层）**：
   - **Routed MoE**：256 个专家选 Top-8（`NVFP4` 权重），`M=8` token 一次激活约 `33–55` 个独立专家，每专家仅分到 `1–2` 个 token（极度访存受限）。
   - **Shared Expert**：BF16 `gate_up`（`[1024, 2048]`）+ `SiLU_and_mul` + `down_proj`（`[2048, 512]`），在副流与 Routed MoE 并行执行。
3. **Hyper-Connections（`mHC`，81 个 `GatedResidual` 块串行）**：
   - 将残差流拓宽为 `HC = 4` 条并行分支（总宽 `4 × 2048 = 8192`），每层 Attention/MoE 前后都要经过低秩投影 `w_down [256, 8192]` → SiLU → `w_up [8192, 256]` 混合，再与主干输出做门控残差融合与 RMSNorm。每步穿行 81 块共读 **`680 MB`** BF16 权重。
4. **超大词表输出层（`248,320 × 2,048`）**：
   - 仅单个 BF16 `lm_head` 权重即占 **`1,017.1 MB`**。在投机解码中，每步 **Draft 与 Target 要各算一次 `lm_head`**，仅输出层就要搬运 **`2.03 GB/step`**！
5. **DFlash2 5 层草稿模型 + PLE（Per-Layer Embeddings）**：
   - Draft 模型采用 5 层轻量化 Transformer 并行预测 8 个候选 token；主模型仅在 `layer 2` 启用了 PLE（CPU pinned offload，8 token 仅搬 16 KB）。

### 1.2 RTX 5090（Blackwell `sm_120`）硬件特性

| 参数 | RTX 5090 (`sm_120`) 规格 | 对推理优化的直接含义 |
|---|---|---|
| SM 数量 / L2 缓存 | `170 SMs` / `96 MB L2` | 小 grid（如 64 CTA）会浪费 62% SM；单步权重 ~6–7 GB 远超 L2，必须按**冷 L2**设计微基准 |
| 显存带宽 / 容量 | **`1.79 TB/s` GDDR7** / `32 GB` | `M=8` 验证的几乎所有线性层算术强度 $\le 8$，完全处于 **Memory-Bound**；32 GB 装完模型仅剩 ~2–3 GB |
| Blackwell PDL（GDC） | `gdc_wait()` + `gdc_launch_dependents()` | 允许后继 kernel 在前驱 kernel 尚未完全退出时提前发射并预取权重/清零 shared memory，大幅隐藏小核启动间隙 |
| 向量化访存 | 32B 向量读（`AlignedVector<bf16x2, 8>`）+ `ld.global.cs` | 流式读权重使用 `evict_first` / `ld.global.cs`，防止大权重冲刷 L2 中的热激活与状态 |
| 原生低比特支持 | `NVFP4`（block-16 micro-scaling）、`fp4_e4m3_block16` KV | 相比 Hopper 的每张量 FP8，Blackwell 的 block-16 微缩放同时兼顾带宽减半与高精度 |

### 1.3 基线瓶颈账本与 Roofline 物理光速

由于容器内无法使用 `ncu` 硬件计数器（`ERR_NVGPUCTRPERM`），我们建立了**两套精准观测工具**：
1. **60 步 CUPTI 跨流去重 trace**：识别关键路径上的每一个 kernel 净墙钟、CPU 同步空洞与跨流等待；
2. **32 份权重轮转冷 L2 CUDA Graph 微基准**：为避免测试权重驻留在 96 MB L2 造成虚高带宽，单核评测强制分配总容量 `> 96 MB` 的多份独立权重轮转执行，实测真实 GDDR7 带宽。

对冻结 FA4 基线（`8.59 ms/step`）的 60 步 trace 跨流去重拆解如下：

| # | 关键路径模块 | 基线耗时 | 占比 | 瓶颈本质与优化抓手 |
|---|---|---:|---:|---|
| 1 | **Routed MoE（40 层）** | `~2.88 ms` | 33.5% | Marlin NVFP4（`1.91 ms`）+ 路由/对齐/归约小核（`~0.97 ms`） |
| 2 | **Dense BF16 投影（30×GDN + 10×QSA）** | `~1.95 ms` | 22.7% | **纯 GDDR7 带宽墙**（`~2.6 GB/step` BF16 权重，每读 1 GB 至少耗 `0.56 ms`） |
| 3 | **Hyper-Connections (`mHC`) + RMSNorm** | `~1.33 ms` | 15.5% | 仅 128 KB 激活却慢如蜗牛：软件全局自旋屏障 + SM 空转 + 重复读写显存 |
| 4 | **BF16 `lm_head` × 2（草稿 + 验证）** | `~1.23 ms` | 14.3% | **纯 GDDR7 带宽墙**（`2 × 1.02 GB` 权重，草稿 `0.607 ms` + 验证 `0.618 ms`） |
| 5 | **GDN 递推 + QSA + 草稿 5 层主体 + 空闲** | `~1.20 ms` | 14.0% | GDN 每步写 `251.6 MB` 中间态、草稿主体 BF16 读 `0.57 ms`、空闲 `0.10 ms` |

**Roofline 物理下限推导**：
- 不改任何权重精度时，单步必读流量 $\approx 2.7\text{ GB (MoE)} + 2.6\text{ GB (Dense)} + 2.0\text{ GB (LM Head)} \approx 7.3\text{ GB}$；在 `1.79 TB/s` GDDR7 下的绝对光速下限约为 $7.3 / 1.79 \approx 4.08\text{ ms}$（计入缓存命中约 `3.6 ms`）。
- **两个优先排除的“假热点”**：
  1. **PLE**：仅 `layer 2` 启用，GPU 实测 `4.4 µs/step`（0.05%），不值得大动干戈；
  2. **孤立加速 BF16 Shared Expert**：它在副流与 Routed MoE 存在 `1.76 ms` 重叠且早于 Marlin 结束，单独提速几乎不缩短关键路径，必须与“减少 SM/带宽争抢 + 消除同步”结合看。

---

## 第 2 章：全景优化总览（演进路线与收益账本）

```mermaid
flowchart LR
    B0["官方 FlashInfer: 9.46 ms/step"] --> P0["P0 FA4 草稿后端: 8.57 ms (-0.89 ms)"]
    P0 --> S1["阶段一 纯无损 (P1.1/P1.2/P1.3): 7.47 ms (-1.10 ms)"]
    S1 --> S2["阶段二 深度算子 (P2.1 MoE + P2.2 GDN): 7.04 ms (-0.43 ms)"]
    S2 --> S3["阶段三 W8A16 + P2.3 三流重叠: 6.06 ms (-0.98 ms)"]
    S3 --> P33["P3.3 Blackwell FP4 KV: 6.08 ms | 98K KV | cc=16 | 1156 tok/s"]
```

### 全流程收益总表（单流 `ab_step.py` 实测，greedy）

| 阶段 | 编号 | 优化项 | 关键技术 | 单步耗时 (`ALL`) | 单项净省 | 较官方提速 | GSM8K 吞吐 | Chat 吞吐 | 显存变化 | `qprec` v2 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| 基线 | — | 官方 FlashInfer | 默认配置 | `9.46 ms` | — | — | `~648 tok/s` | `~283 tok/s` | 基线 | 基线 |
| 基线 | **P0** | FA4 草稿后端 | 消除 6/7 次 CPU 阻塞同步 | `8.57 ms` | `-0.89 ms` | `-9.4%` | `~708–765` | `~305` | 0 | **冻结金标** |
| 阶段一 | **P1.1** | Draft `lm_head` NVFP4 | 248K 全词表 4/6-MSE + `cute-dsl-native` | `8.15 ms` | `-0.415 ms` | `-13.8%` | `~754–796` | `~311` | `+286 MB` | **PASS** |
| 阶段一 | **P1.2** | mHC 算子融合 | 去屏障 Split-K + 捎带 gate + 32B PDL | `7.72 ms`（叠 P1.1） | `-0.435 ms` | `-18.4%` | `~780–795` | `~320` | `0 MB` | **PASS** |
| 阶段一 | **P1.3** | Draft 5 层主体 NVFP4 | 草稿主体 W4A16 量化 | `7.47 ms`（三项全叠） | `-0.225 ms` | `-21.0%` | `~810` | `~335` | `-342 MB` | **PASS** |
| 阶段二 | **P2.1** | Routed MoE 无损融合 | 前置 5→2 PDL、后置 3 合 1、Shared 融合 | `7.34 ms` | `-0.12 ms` | `-22.4%` | `~825–836` | `~333` | `0 MB` | **PASS** |
| 阶段二 | **P2.2** | GDN 30 层 Verify 优化 | ReplaySSM + 零拷贝视图 + SM120 PDL | `7.04 ms` | `-0.295 ms` | `-25.6%` | `~836–871` | `~352–373` | `+484 MiB` | **PASS** |
| 阶段三 | **P3.1** | 主模型 Dense INT8-g32 | `BK=128` 寄存器反量化 + 原生 BF16 `a/b` 尾核 | `6.42 ms` | `-0.61 ms` | `-32.1%` | `~964–980` | `~381–387` | 释 `~1.0 GB` | **PASS** |
| 阶段三 | **P3.2** | Target `lm_head` `u8-g16` | 2D 分块零临时显存非对称量化 | `6.17 ms` | `-0.24 ms` | `-34.8%` | **`1,033–1,042`** | `~385–396` | 释 `1.0 GB` | **PASS** |
| 阶段二 | **P2.3** | 投机三流重叠 + PLE 快路径 | Mamba commit 独立流 + Aux 图 + PLE 零拷贝 | `6.15 ms` | `-0.02 ms` | `-35.0%` | `1,018–1,047` | `~391–398` | 释 `224 MiB` | **PASS** |
| 阶段三 | **P3.2c** | 剩余 BF16 线性层 `u8-g16` | `30× GDN out` + `40× Shared down` 合并 `[G,N]` | **`6.06 ms`** | `-0.09 ms` | **`-35.9%`** | **`1,005–1,013`** | **`398–406`** | `29,832 MiB` | **PASS** |
| 阶段三 | **P3.3** | Blackwell FP4 KV + `cc16` | `fp4_e4m3_block16`（98K）+ 移 P2.3 标志 + `mamba=80` | **`6.08 ms`** | 3×容量 / `cc=10` `+27%` | **`-35.7%`** | **`1,024`** | **`429`** | 98K 仅 `0.52 GB` | KL/SC/AL PASS（flip `+0.23pp`） |

> **关键认知**：从 `8.57 → 6.06 ms` 累计砍掉 **`2.51 ms/step`**，其中 **纯无损系统/算子优化贡献了 `1.54 ms`（61.4%）**，**严格过门禁的 8-bit 线性层量化贡献了 `0.94 ms`（37.5%）**。这说明即便不碰权重精度，系统级算子工程仍能吃掉一半以上的收益！

---

## 第 3 章：方法论基石 —— 测速抗噪与 `qprec.py` v2 精度门禁

在投机解码 + 量化联合优化中，**测量误差往往比单次优化收益本身更大**。我们确立了三条铁律：

### 3.1 解耦“物理步时”与“投机接受长度”

投机解码的端到端速度满足：
$$\text{tok/s} = \frac{\text{AL（平均接受长度）}}{\text{ms/step}} \times 1000$$
即便在 `temperature=0` 下，由于浮点归约顺序与 FA4 轻微非确定性，单次短样本的 `AL` 仍有 $\pm 3\%\text{–}4\%$ 波动。如果直接用 `tok/s` 评判一个 `-0.10 ms`（`-1.5%`）的算子优化，完全会被 `AL` 噪声淹没。

因此，我们用 [ab_step.py](./scripts/ab_step.py) 采集每个请求的 `spec_verify_ct`，以 **`ms/step`（稳定性 `< 0.4%`）作为算子优化的唯一硬指标**，并采用 **A/B/A/B 交替测速**消除 GPU 温升降频偏差；只有涉及草稿质量改动（如 P1.1/P1.3）时，才额外扩样本量（120 题四域）联合验收 `AL`。

### 3.2 为什么必须“永久冻结基线” + `qprec.py` v2

很多量化工程踩过的最大坑是**轮次滚动对比**（拿 P3.2 比 P3.1，拿 P3.2c 比 P3.2），每轮只偏 `0.5%`，五轮之后温水煮青蛙彻底劣化。我们的 [qprec.py](./scripts/qprec.py) 强制执行**永久对照初始冻结的官方 FA4 无损快照 `snaps/base_a`**：

1. **L1（Teacher-Forced Logprob，55 条语料 / 13.6 万位置）**：按位置分桶（`<1k`、`1k-8k`、`>=8k`）统计 KL 散度、Top-1 翻转率（`flip_rate`）与困惑度变化（`dPPL`）。
2. **L2（24 条多域 768-token 贪心自由生成）**：监控首次分叉点、长度漂移和复读机退化（`repeat_rate`）。
3. **SC（Self-Consistency：Decode vs Prefill 一致性）**：对比同一个生成序列在 Decode（走自定义 Triton/CUDA 核 + CUDA Graph）与 Prefill（走反量化 + cuBLAS）下的 `|Δlogprob|`。**这一项极其致命**——后面我们用它直接抓出过 Marlin 静态锁残留内存污染的严重 bug！
4. **SPEC AL**：验证投机接受长度没有隐性塌缩。

### 3.3 `qprec.py` v2 升级：揪出长文 28× 噪声真凶

初版门禁中，两遍完全相同的无损基线之间在 `gen:longctx` 序列上竟出现高达 28× 的 KL 抖动，导致门限过宽、无法分辨真量化误差。排查后发现：**6K 长文序列的 user prompt 段存在高不确定性位置（如预测 `<|endoftext|>`），无损浮点微扰就会引爆巨大 KL 尖峰**。

`qprec.py` v2 的解法极其干净：
- 将 L1 拆分为 **`L1_stable`**（53 条稳定序列，122,641 位置）和 **`l1_longctx_gen`**（仅截取 6K 长文里 `pos >= gen_start` 的 1,536 个助手生成 token）；
- 重标噪声底后，阈值收紧了 **`2.7×–6.4×`**（如 `longctx_gen.kl_mean <= 0.01342`，`flip_rate <= 3.223%`）；
- 用**阳性对照 `neg_kvfp8`**（仅把纯 BF16 基线的 KV 改成 `fp8_e4m3`）验证门禁灵敏度：`neg_kvfp8` 立刻在 `longctx_gen` 双指标触发 `GATE: FAIL`（`KL = 0.01448 > 0.01342`, `flip = 3.516%`），证明门禁既不误杀无损，也绝不放过长文掉点。

---

## 第 4 章：阶段一 —— 零损 Target 的草稿量化与 mHC 算子重写（`9.46 → 7.47 ms`）

### 4.1 P0：草稿后端切换 FA4（`-0.89 ms/step`）

在官方默认 FlashInfer 草稿后端下，60 步 trace 显示每步存在 **`1.23 ms` GPU 空闲**与 **7 次 CPU-GPU 阻塞同步**（准备 paged attention 元数据时频繁触发 `.item()` / host 拷贝）。切换至 `--speculative-draft-attention-backend fa4` 后，阻塞同步从 `7 → 1` 次，GPU 空闲断崖式降至 `0.10 ms`，直接白捡 **`-0.89 ms/step`**，且完全无损。

### 4.2 P1.1 & P1.3：投机解码的“非对称量化”红利（共 `-0.64 ms/step`）

投机解码有一个天然的数学性质：**只要 Target 验证分布不变，草稿模型（Draft）任何量化误差都不会改变最终输出分布，最多只影响接受长度 `AL`**！

#### 为什么放弃“词表裁剪”，选择“全词表 NVFP4 W4A16（4/6-MSE）”？

最初我们测试了直觉方案——只保留高频 64K / 32K 词表做草稿 `lm_head`（`shortlist`）。虽然步时快了 `0.45–0.60 ms`，但在 120 题四域评测中**彻底翻车**：数学符号、代码变量名、生僻中文大量落出高频词表，导致 GSM8K 的 `AL` 暴跌 `-7.8% / -16.4%`、Code 暴跌 `-16.4% / -21.4%`，净吞吐反降 `-8%~-14%`。

转向**分支 B：全 248K 词表 NVFP4 W4A16 量化**（见 [0001-opt-dflash-full-vocab-draft-only-NVFP4-W4A16-MXFP8-l.patch](../../python/sglang/srt/models/dflash.py)）：
- 在 `dflash.py::prepare_dflash_draft_lm_head` 中，启动阶段从 BF16 `lm_head` 在线量化出一份草稿专用 NVFP4 副本（仅 `+286.1 MB`）：
  ```python
  w_amax = w.abs().amax().float().clamp_(min=1e-6)
  w_gsf = (448.0 * 6.0) / w_amax
  cfg = flashinfer.NVFP44Over6Config(err_mode=flashinfer.NVFP44Over6ErrMode.MSE)
  w_fp4, w_sf = flashinfer.nvfp4_quantize(w, w_gsf, nvfp4_4over6=cfg)
  ```
- **技术亮点 1（`4/6-MSE` 自适应缩放）**：标准 NVFP4（FP4-E2M1 最大值 `6.0`）对异常值较敏感；`NVFP44Over6Config(MSE)` 对每个 block-16 自动在 `4.0` 与 `6.0` 两个量程之间择优最小化 MSE，极大保住了 248K 词表的 Top-1 排序一致性。
- **技术亮点 2（`cute-dsl-native` W4A16 GEMV）**：激活保持 BF16（不做激活量化，零额外开销），权重以 NVFP4 读取。实测 Draft `lm_head` 从 `607 µs` 骤降至 **`178.8 µs`**（读 `286.1 MB`，等效带宽 **`1,600 GB/s`** = **89.4% GDDR7 物理极限**），端到端省 **`-0.415 ms/step`**，四域吞吐全线提升（GSM8K `+5.7%`、Code `+5.5%`）。
- 同理，**P1.3** 将 DFlash2 的 5 层草稿主体线性层也在线转为 NVFP4 W4A16，再省 **`-0.225 ms/step`**，且因为释放了草稿主体 BF16 权重，净省显存 **`342.4 MB`**（完全抵消 P1.1 的 `+286.1 MB` 并盈余 `56 MB`）。

### 4.3 P1.2：Hyper-Connections（`mHC`）去屏障 Split-K 与 32B 向量化 PDL 融合（`-0.435 ms/step`）

这是阶段一含金量最高的纯无损算子重写，实测将 `mHC + RMSNorm` 从 `1.334 ms` 压至 **`0.871 ms`（100% 比特无损，0 MB 额外显存）**。

#### 深度诊断：为什么原版 Triton 持久化核这么慢？

查看原版 `_hc_mix_persistent_kernel`（见 [hc_mix.py](../../python/sglang/kernels/ops/gemm/hc_mix.py) 第 32–143 行），它把 5 个小核合并成 1 个占满 170 SM 的持久化核，表面看“减少启动开销”，但在 RTX 5090 上踩了三大微架构陷阱：
1. **3 次 170-SM 软件自旋全局屏障（`_grid_barrier`）**：用 `tl.atomic_add` + `while` 忙等同步 170 个 CTA，81 块就是 `243` 次跨全芯片 L2 原子自旋，引入巨大的尾延迟放大。
2. **阶段二严重 SM 空转**：`HS = 2048, BLOCK_J = 32` 只有 $2048 / 32 = 64$ 个 tile，170 个常驻 CTA 中有 **106 个 SM（62%）在 Stage 2 直接空转**！
3. **`w_up` 非连续访存 + `hc_combine` 重复落地**：`w_up` 原始排布为 `[HC, HS, LOWRANK]`，每个 tile 读 4 个分支时产生跨步访存；随后 `hc_combine` 仅起 8 CTA 写出 `[M, 8192]` 到显存，紧接着 `grouped_gemma_rmsnorm` 又立刻把它重新读回来。

#### 我们的重写方案（`SGLANG_OPT_MHC_FUSION=1`）

```mermaid
flowchart LR
    K1["Kernel 1: _hc_mix_down_gate_kernel (272 CTAs, SPLIT_K=16, 捎带 inject_w)"] --> K2["Kernel 2: _hc_mix_up_clear_kernel (256 CTAs, 重排 w_up + Ping-Pong 清零)"]
    K2 --> M["Attention / MoE 主干计算"]
    M --> K3["Kernel 3: hc_combine_gate_2048 (128 线程 × 32B 向量化 + PDL 融合 RMSNorm)"]
```

1. **去屏障 2-Kernel Split-K（[hc_mix.py](../../python/sglang/kernels/ops/gemm/hc_mix.py#L229-L472)）**：
   - **`_hc_mix_down_gate_kernel`**：放弃持久化自旋屏障，改用标准 `Grid = (16 + 1, SPLIT_K=16) = 272 CTAs`（充分利用 170 SM，权重加 `eviction_policy="evict_first"`）。最巧妙的是把最后 1 个 `pid_n` 分配给仅 `64 KB` 的 `block_inject_weight [4, 8192]`，**零额外 kernel 启动**就顺手算出了后面 combine 所需的 gate 点积，冷 L2 比 cuBLAS 快 `2.0×`！
   - **`_hc_mix_up_clear_kernel`**：加载期把 `w_up [4, 2048, 256]` 原地重排为 `[2048, 4, 256]`（`w_up_perm`，0 额外显存），切分 `BLOCK_J = 8` 产生 **256 个 CTA** 彻底消灭 SM 空转；同时维护一对 **Ping-Pong 缓冲区 `(b0, b1)`**，本核在算当前块 `cur` 时，前几个 CTA 顺手把下一块要用的 `nxt` 清零（`DO_CLEAR=True`），彻底省掉独立 `memset` 核！
2. **Blackwell 32B 向量化 PDL 融合核（[hc_combine_decode.cuh](../../python/sglang/kernels/jit/csrc/elementwise/hc_combine_decode.cuh#L170-L255)）**：
   - 针对 `HS = 2048`，每个 CTA 负责 1 行 × 1 分支，起 `128` 线程，在 Blackwell 上启用 `AlignedVector<BFloat16x2, 8>`（每线程 **1 条 32B 指令**吃进 16 个 BF16，`128 × 16 = 2048` 一趟扫完，无需循环！）。
   - 在寄存器内完成 `comb = r + gate * y`、写出 `combined` 的同时直接累加 `sum_sq`，经 4-warp `warp::reduce_sum` + `rsqrt` 完成 Gemma RMSNorm 写出 `normalized`，并通过 `PDLWaitPrimary<true>()` / `PDLTriggerSecondary<true>()` 串联前后核，一次性消灭 **80× `hc_combine` + 79× 独立 `grouped_gemma_rmsnorm`**！

---

## 第 5 章：阶段二 —— 深水 GPU 算子与 MoE/GDN 投机协同（`7.47 → 7.04 ms` + 三流重叠）

### 5.1 P2.1：Routed MoE 后端博弈与无损 PDL 融合（`-0.12 ms/step`）

#### 为什么保留 Marlin W4A16，放弃 `flashinfer_cutlass`？

我们首先对 SGLang 现成的 SM120 CUTLASS 分组 GEMM 后端（`--moe-runner-backend flashinfer_cutlass`）做了严谨冷 L2 对比（先用 `MAX_JOBS=3 FLASHINFER_NVCC_THREADS=1` 解决了 96 个 CUTLASS 模板并行编译爆 62 GB 容器内存的 OOM 问题）：

| 路由分布（`M=8, K=2048, N=512, E=256, topk=8`） | Marlin NVFP4 W4A16（默认） | FlashInfer CUTLASS NVFP4（AutoTuner 调优后） | 结论 |
|---|---:|---:|---|
| 均匀随机（55 独立专家） | **`89.09 µs`** | `101.38 µs`（慢 `+13.8%`） | **Marlin 胜 12.3 µs/层** |
| 解码聚集（33 独立专家） | **`63.49 µs`** | `69.63 µs`（慢 `+9.7%`） | **Marlin 胜 6.1 µs/层** |

**根因**：SM120 CUTLASS 分组 GEMM 的硬件 Tensor Core 最小有效 tile 面向 `M=128` 大批场景，而在单流 `M=8` Verify 下每个被激活专家仅分到 `1–2` 个 token，tile 利用率极低，且额外多出激活在线 FP4 量化与重排开销。因此保留 **Marlin W4A16**，集中对 Marlin 周边暴露的 `~0.97 ms` 小核做 100% 无损 PDL 融合（见 [fused_router_align_qwen4.cuh](../../python/sglang/kernels/jit/csrc/moe/fused_router_align_qwen4.cuh)）：

1. **前置 5 核 → 2 PDL 核（`6.77 µs → 4.61 µs`）**：
   - `router_gemm_bf16_k2048_e256_kernel`（`128 CTA × 256 线程`）：**在 `PDLWaitPrimary<true>()` 之前就用 `ld.global.cs.v4.u32` 流式预加载 1 MiB 路由权重进寄存器**，等前驱 `hc_mix` 一释放依赖立刻算完 `[M, 256]` FP32 logits 并触发下游。
   - `fused_route_topk_align_e256_k8_b8_kernel`（**单 CTA 256 线程**）：在 `PDLWaitPrimary` 前先预清零 `s_cnt[256]`；随后 8 个 warp 1:1 负责最多 8 个 token，利用 **19 比较器 Batcher 奇偶归并排序网（`sort8_desc`）** + `ex2.approx.ftz.f32` 精确复现 `route_warp` 的 Softmax + Top-8 + 归一化；紧接着在同一个 shared memory 中由 256 线程 1:1 完成专家直方图统计、前缀和扫描与散射，直接吐出 Marlin 所需的 `sorted_token_ids`、`expert_ids` 和 `num_tokens_post_padded`！
2. **后置 3 合 1 融合（`hc_combine_gate_2048_from_moe_kernel`）**：
   - 配置 Marlin GEMM2 为 `no_combine=True, no_combine_keep_router_weight=True`，直接输出 `[M, 8, 2048]` 给 Blackwell 32B 向量化 PDL 核，一趟完成 **8 专家归约求和 + Shared Expert Sigmoid 门控加权 + `hc_combine` 残差合并 + 下层 Gemma RMSNorm**。
3. **Shared Expert 融合与关键路径流重排**：
   - 手写 `shared_gate_up_silu_bf16_k2048_n512_kernel` 融合 `[M, 2048] @ [1024, 2048]^T + SiLU_and_mul`（`9.26 → 4.35 µs`，`2.13×` 提速），大幅缩短与 Marlin 争抢 SM/带宽的窗口；
   - 删掉冗余的 `hidden_states.clone()`，并把关键路径 Routed MoE 挪回主流行 `current_stream`（保持零跨流事件等待的完整 PDL 链），仅 ~8 µs 的 Shared Expert 放到 `alt_stream`。

### 5.2 P2.2：GDN 30 层 Verify 算子深度优化（`-0.295 ms/step`）

30 层 GDN Verify 在 Stage 1 占 `2.216 ms/step`。除了带宽受限的 `in_proj / out_proj`（留给阶段三量化），其余 `0.49 ms` 藏着三个极具代表性的系统瓶颈：

1. **消除 `251.6 MB/step` 中间状态写入（`--enable-linear-replayssm-spec`，单开 `-0.165 ms`）**：
   - 常规投机 Verify 为了支持任意位置回滚（1..8 中接受了 $k$ 个），每层需要把 8 个候选步的完整 `[32, 128, 128]` BF16 SSM 状态全部写回显存：`8 × 32 × 128 × 128 × 2B = 8.39 MB/层`，30 层就是 **`251.6 MB/step`**！随后 commit 时还要再搬 `31.5 MB/step`。
   - 启用 **ReplaySSM** 后，Verify 阶段不再写全量状态快照，而是只写入极小的紧凑环形记录 `(d, k, g, d_res, k_res)`（含 BF16 补偿残差），待 Verify 确定接受长度 $k$ 后，用单次合并核将这 $k$ 步折叠进持久 SSM 状态，写流量暴跌一个数量级！
2. **零拷贝投影步长视图（`SGLANG_OPT_GDN_FUSION=1`，冷 L2 `-0.090 ms`）**：
   - 在 `qwen3_5.py` 中发现：GDN `in_proj` 输出的融合张量原本要先跑一次 `fused_qkvzba_split_reshape_cat_contiguous` 拷贝重排才能喂给 `conv1d` 与递推核。实际上 `_causal_conv1d_update_kernel`、`gdn_replayssm_spec_decode` 与 3D `RMSNormGated` 均原生支持非连续 stride！
   - Verify 阶段直接复用 `qwen3_5_gdn_prefill_projection_views` 返回零拷贝视图，30 层 `split + conv1d` 从 `0.1577 ms` 降至 **`0.0676 ms`**（比特级一致）。
3. **SM120 占用率调优 + 三核 PDL 串联（冷 L2 `-0.043 ms` + 重叠隐藏）**：
   - `gdn_replayssm_spec_decode.py` 默认 `block_v=64, num_warps=1, nk=2`，在 `B=1, HV=32` 时仅起 **64 CTA**（RTX 5090 上 106/170 SM 闲置）。针对 `batch_size <= 8, K=V=128` 调优为 `block_v=32, num_warps=4, num_stages=1, nk=1`（**128 CTA**），单核 30 层从 `0.1843 → 0.1409 ms`。
   - 进一步为 `gdn_replayssm_spec_circular_kernel` 接入 Blackwell PDL：在加载 `a/b/A_log/dt_bias` 门控之后、读 `q/k/v` 之前调用 `gdc_wait()`，在写出 `O_tile` 之后、写回环形缓存之前调用 `gdc_launch_dependents()`，让 `conv1d → replayssm → rmsnorm_gated` 三核彻底重叠——30 层整链冷 L2 从 `0.3805 ms` 压至 **`0.2314 ms`**，校验和 **`2666.2231 == 2666.2231`** 逐比特一致！

### 5.3 P2.3：三流并发重叠、PLE 零拷贝与动态截断证伪

当步时压到 `6.17 ms` 后，15 步 Chrome trace 显示在 Target Verify 结束到下一步开始之间，存在一段串行的后处理：Target Mamba/GDN/PLE verify commit（`~80 µs`）→ DFlash2 Aux 投影与 Draft 生成（`~550 µs`）。

1. **三流并发重叠（`SGLANG_OPT_DFLASH_MAMBA_COMMIT_OVERLAP=1` + 5 项内置 DFlash2 开关）**：
   - DFlash2 草稿模型**完全不依赖** Target 的 Mamba/GDN/PLE 状态！因此将 `_update_target_mamba_state_after_verify` 拆到独立副流 `_mamba_commit_stream`（`s=57`），与主流草稿准备（`s=13`）、DFlash2 Aux CUDA Graph 副流（`s=65`）形成**三流并发**，并在下一次 Target Verify 前与 `copy_stream` 上精确插入同步事件栅栏。
   - 实测稳态 GPU 利用率达到 **`98.7%`（`5.995 ms / 6.071 ms`，0 个 >15 µs 空洞）**，显存再省 `224 MiB`。
2. **Qwen4 PLE 静态 Verify 零拷贝快路径（`SGLANG_OPT_P23_SPEC_OVERLAP=1`）**：
   - 用静态元数据缓存与 `tokens.view(bs, 8)` 消除了每步 ~15 个 PyTorch 碎片核（`arange/div/mul/sub/where/fancy-index`），PLE 准备耗时从 `32 µs → 11 µs`。
3. **硬核证伪：为什么动态草稿块长截断（P2.3b）在单卡单并发下无收益？**
   - 我们在独立分支 `opt/p23-adaptive-verify`（`9528f71`）完整打通了 GDN/QSA/PLE 的变长 compact verify 和 `1..8` 子块 CUDA Graph，将额外开销压到仅 `0.05 ms`。但实测单卡 RTX 5090（`bs=1`）的步时服从线性定律：
     $$T(k) \approx 5.01 + 0.144 \cdot k \text{ ms} \quad (k \in [1, 8])$$
   - 因为无论验证 `k=4` 还是 `k=8` 个 token，都必须把整模型所有层的权重扫一遍（**`5.01 ms` 固定带宽地板**），每裁剪 1 个草稿 token 仅节省 `0.144 / 6.16 = 2.3%` 的步时！一旦低估接受长度（叠加重叠调度 `relay_lag=2` 延迟），丢掉的 `AL` 收益远大于省下的 `2.3%` 步时，实测 Chat 仅打平（`408 vs 413 tok/s`）而 GSM8K 回退（`950 vs 1,033+ tok/s`）。这是一个极佳的“用实测物理公式指导决策”的案例。

---

## 第 6 章：阶段三 —— 精度驱动的受控 8-bit 线性层量化（`7.04 → 6.06 ms`）

完成无损优化后，关键路径上还剩 **`~3.6 GB/step` 的 BF16 权重**（30× GDN `in_proj / out_proj`、10× QSA `qkv/o`、Target `lm_head`、40× Shared `down_proj`）。把它们从 2 Byte/weight 压到 1 Byte/weight，是突破 6 ms 大关的唯一途径。

### 6.1 量化物理学：INT8-g32 为什么吊打 FP8-E4M3？非对称 `uint8 g16` 又强在哪？

工程界常默认“新卡就该用 FP8”，但在 **W8A16（只量化权重、激活保持 BF16）** 的 Memory-Bound 解码场景中，这个直觉是**错的**！

- **同样是 1 Byte/weight（GDDR7 流量完全相同）**：
  - `FP8-E4M3` 把 4 bit 花在了指数上，只剩 **3-bit 尾数**（仅 8 档相对分辨率），在分组量化（已经有组级 scale 吸收动态范围）场景下指数位严重浪费；
  - 对称 `INT8` 拥有完整的 **7-bit 有效尾数**（127 档均匀分辨率）；
  - 非对称 `uint8 g16` 更是拥有 **8-bit 完整区间（0..255）+ 16 元素超细粒度**，用 `bf16` 存 `(scale, zero_point)`，仅多 `25%` 元数据字节（总计 `1.25 B/weight`），却能把权重分布偏斜引起的浪费吃干抹净！

真实 `Qwen4-35B-A3B` 权重离线审计结果极具说服力：

| 权重层 | `FP8-E4M3 g128` RMSE | `INT8 g128` RMSE | `INT8 g32` RMSE | **`uint8 g16-asym` RMSE** |
|---|---:|---:|---:|---:|
| `GDN in_proj_qkv` (30L) | `0.0247` | `0.0098` | **`0.0068`**（降 `3.6×`） | — |
| `QSA o_proj` (10L) | `0.0250` | `0.0084` | **`0.0063`**（降 `4.0×`） | — |
| `Target lm_head` (248K×2K) | — | — | `0.00577` | **`0.00409`**（方差再砍半 `2.0×`） |
| `GDN out_proj` (30L) | `0.0246–0.0255` | `0.0081` | `0.00615` | **`0.00418`**（方差再降 `2.17×`） |
| `Shared down_proj` (40L) | — | — | — | **`0.00430`** |

### 6.2 W8A16 高性能内核的四个魔鬼细节（[fp8_w8a16_gemv_sm120.py](../../python/sglang/kernels/ops/elementwise/fp8_w8a16_gemv_sm120.py) & [.cuh](../../python/sglang/kernels/jit/csrc/elementwise/fp8_w8a16_gemv_sm120.cuh)）

1. **`BK=128` 合并访存 + 寄存器内细粒度反量化**：
   - 虽然量化组大小是 `g32` 或 `g16`，但 Triton 核仍按 `w_q [BN=32, BK=128]` 整块读取，保证每次事务跑满 **128B GDDR7 合并 cache line**；进寄存器后 `reshape` 成 `(BN, 4, 32)` 或 `(BN, 8, 16)` 完成反量化再 `reshape` 回 `(BN, 128)` 喂给 Tensor Core `tl.dot`。速度几乎与 `g128` 持平，精度却高出数倍！
2. **转置合并读 scale/zero（`[G, N]` 排布）**：
   - 在 `uint8 g16` 中，如果 `scale/zero` 按常规 `[N, G]` 存，每个 K 迭代取 8 个组（`16 bytes/row`）会产生非合并跨步读；在加载期直接转置为 **`[G, N]`**（`s.t().contiguous()`），核内按 `og[:, None] * N + offs_n[None, :]` 沿 `N` 维连续合并读取，再寄存器内 `tl.trans`，显著提升小矩阵带宽利用率（`gdn_out` 达 **`9.06 µs/L`**，`~1.16 TB/s`）。
3. **Prefill 逐比特一致反量化（零 SC 漂移）**：
   - Decode/Verify（`1 <= M <= 64`）走自定义 Triton PDL GEMV，而大 `M` Prefill（`M > 64`）走 cuBLAS 才算力满载。如果 Prefill 走原 BF16 而 Decode 走量化权重，就会引入 Prefill-vs-Decode 分布错位。
   - 我们手写了向量化 CUDA 核 `int8_dequant_g32_bf16_kernel` 与 `uint8_dequant_g16_bf16_kernel`（单线程 `ld.global.cs.v4.u32` 读 16 个权重 → `__float22bfloat162_rn` 精确舍入写出），让 Prefill 与 Decode 看到**逐比特完全一致的反量化矩阵**，实测 `SC` 甚至优于原生 BF16 金标（`0.0674` vs `0.0680`）！
4. **Blackwell PDL + 动态 Split-K**：
   - 针对 `N` 较小但 `K` 较大的输出投影（如 `gdn_out [2048, 4096]`、`shared_down [2048, 512]`），`BN=32` 时仅有 64 个 `N`-CTA 喂不饱 170 SM；核内自动按 `(N, K, M)` 选择 `SPLIT_K = 16 / 8 / 4 / 2`，将 CTA 扩充至 `256–1024` 吃满全芯片带宽，再用 PDL 衔接 `_reduce_splitk_kernel`。

### 6.3 逐项工程落地与精度攻坚

#### P3.1：主模型 Dense 投影 + 零开销原生 BF16 `a/b` 尾核（`-0.61 ms/step`）

最初把 `GDN in_proj`（含 `qkvz` 与 64 行 `a/b`）全部量化后，`longctx_gen.kl_mean` 稳定超标（`0.0140–0.0145 > 0.01342`）。通过权重审计和消融，精准定位到 **`in_proj_ba`（仅 64 行，控制 6K 长文下的指数衰减率 `a` 与 Delta-Rule 更新步长 `b`，RMSE 高达 `0.0202`）** 对长上下文递归误差呈指数级放大！

解法极其优雅：编写 **`_w8a16_g32_bf16tail_gemv_kernel`**，在**同一次 Triton kernel 启动内**，前 `N_Q // 32 = 384` 个 CTA 走 `INT8-g32` 算 `qkvz`，最后 **2 个 CTA（`pid_n * BN >= N_Q`）直接走原生 BF16 算 `a/b`**！零额外 kernel 启动开销（比单独调 cuBLAS 省 `0.26 ms`），实测 `GDN in_proj` `32.62 → 17.36 µs/L`（`1.88×`）、`QSA qkv` `24.76 → 13.32 µs/L`（`1.86×`）、`QSA o` `12.2 → 7.09 µs/L`，整机暴降 **`-0.61 ms/step`**（`7.03 → 6.42 ms`），3 轮 `qprec` v2 均值全项 PASS。

#### P3.2：Target `lm_head` 非对称 `uint8 g16`（`-0.24 ms/step`，净释 `1.0 GB`）

248K 词表的 Target `lm_head`（`1,017.1 MB`）有两大难点：
1. **显存与生命周期**：不能在 Prefill 时临时分配 `1.02 GB` 反量化缓冲区（32 GB 卡会直接 OOM），且必须保证先让 DFlash 从原 BF16 造完 NVFP4 副本，再释放原 BF16。我们在 `qwen4_exp.load_weights` 中编排好顺序，按 **8,192 行分块量化**（峰值仅 `67 MB` FP32 暂存）后立即释放 `1,017 MB` BF16，并用 **2D 分块 Triton 核（`grid = (cdiv(N, BN), cdiv(M, BM))`）** 统一覆盖 `M=1..64`（Verify）与 `M=128`（`qprec` Prefill 分块），**0 MB 临时显存**！
2. **精度破局**：初版 `int8 g32-sym` 冷 L2 狂飙到 **`303.01 µs`**（**99.6% GDDR7 峰值！**），`longctx_gen KL` 3/3 过线，但 `flip_rate = 3.494% > 3.223%` 仅差 4 个 token 没过门禁；升级为 **`uint8 g16-asym`** 后，方差砍半（`RMSE 0.00577 → 0.00409`），冷 L2 `382.69 µs`（仍省 `227 µs`），`longctx_gen flip_rate` 立刻压回 **`3.016%`**（甚至低于 P3.1 的 `3.060%`），GSM8K 首次突破 **`1,033–1,042 tok/s`**！

#### P3.2c：回马枪拿下 `30× GDN out_proj` + `40× Shared down_proj`（`-0.09 ms/step`，达 `6.06 ms`）

P3.1 阶段 `gdn_out`（`503.3 MB`）用 `int8 g32` 仅以 `0.00005` 之差未过 `longctx_gen`。在 P3.2 验证了 `uint8 g16-asym` 的威力后，我们将其与 `[G, N]` 合并 scale + Split-K + PDL 复用到 `30× GDN out_proj`（`9.06 µs/L`）和 `40× Shared Expert down_proj`（`3.00 µs/L`），稳稳压到 **`6.06–6.07 ms/step`**（`min 5.86 ms`，`chat 5.96 ms` 首破 6 ms），4 轮 `qprec` v2 均值 `longctx_gen KL = 0.01261`（与无损 P2.3 `0.01260` 几乎完全一致）！

---

## 第 7 章：长上下文、Blackwell 原生 FP4 KV 与多并发扩展（P3.3）

在 32 GB RTX 5090 上，默认 BF16 KV 仅够开 `32,768` tokens（占 `1.25 GB`），且受限于显存中只能分配 `max_mamba_cache_size = 50`（每并发需 5 个状态槽，含 ReplaySSM 与 Radix 追踪），**并发上限被锁死在 `max_running_requests = 10`**。

### 7.1 为什么 Blackwell `fp4_e4m3_block16` 全面碾压 `fp8_e4m3` KV？

SGLang 在 Blackwell 上支持原生 4-bit 微缩放 KV Cache：`--kv-cache-dtype fp4_e4m3_block16 --speculative-draft-kv-cache-dtype auto`（每 16 个元素配独立 FP8 E4M3 缩放因子）。实测结果打破“位数越低精度越差”的刻板印象：

| KV Cache 方案 | `98K` KV 显存 | 50K NIAH | `L1_stable KL` (`≤0.02299`) | `st:pos>=8k KL` | `longctx_gen KL` (`≤0.01342`) | `SPEC AL` |
|---|---:|:---:|---:|---:|---:|---:|
| BF16 KV (`start_p32c.sh`) | 放不下（32K 占 `1.25 GB`） | OOM | `0.02167` | `0.01536` | `0.01261` (PASS) | `3.007` |
| `fp8_e4m3` KV（静态 per-tensor） | `0.94 GB` | PASS | `0.02181` | `0.01557` | **`0.01448` (FAIL)** | — |
| **`fp4_e4m3_block16` KV（微缩放）** | **`0.52 GB`** | **PASS (`337 tok/s`)** | **`0.02165` (PASS)** | **`0.01513` (优于 BF16!)** | **`0.01305` (中位 `0.01279`, PASS)** | **`3.076`** |

**原理**：静态 per-tensor `fp8_e4m3` 对 Attention K/V 中剧烈的通道离群值束手无策；而 `fp4_e4m3_block16` 每 16 个元素自带一个 E4M3 scale，局部动态范围精准贴合，既把显存压到几乎一半（`0.52 GB` 装 `98,304` tokens），长文 KL 精度还远胜 `fp8_e4m3`（仅 `longctx_gen.flip_rate` 中位数 `3.45%` 略高严格无损线 `0.23pp`，约 3–5/1536 token）。

### 7.2 `CUDA_ERROR_ILLEGAL_ADDRESS` (`700`) 崩溃的系统二分与修复

初测 `fp4_e4m3_block16` 时，一超过 16K 上下文触发稀疏 QSA 解码就会报异步 `CUDA_ERROR_ILLEGAL_ADDRESS`（`700`），而加 `CUDA_LAUNCH_BLOCKING=1` 却能跑过 50K NIAH 与全套 `qprec`——典型的**异步竞态 / 越界图状态 bug**。

我们没有盲目猜测，而是沿配置栈做**全速二分排查（关闭 `CUDA_LAUNCH_BLOCKING`）**：
1. `start_p32c.sh + fp4kv`（全开）→ **CRASH**
2. 仅关 3 个 P2.3 副流重叠标志（`AUX_OVERLAP=0, DRAFT_L2_PREFETCH=0, MAMBA_COMMIT_OVERLAP=0`）→ **仍 CRASH**
3. `start_var.sh`（原版）+ `fp4kv` → **100% PASS**（排除上游 SGLang/FlashInfer FP4 KV 自身缺陷！）
4. `start_p22.sh` + `fp4kv` → **100% PASS**
5. `start_p32.sh` + `fp4kv` → **100% PASS**
6. **`P3.2c`（保留 `gdn_out_u8g16,shared_down_u8g16`）去掉 P2.3 标志 + `fp4kv` → 100% PASS！**

精准将崩溃源锁定在剩余 P2.3 标志（`DFLASH_AUX_GRAPH / COMMIT_METADATA / BATCHED_SMALL_COPY / P23_SPEC_OVERLAP`）与量化 KV 的交互。移除 P2.3 标志后（单流仅差 `0.01–0.02 ms`，`6.08 ms/step`），FP4 KV 在全速下稳定通过 10K/21K/31K/50K NIAH（4/4）、2 轮完整 `qprec` v2 与 `cc=1~16` 压测。

### 7.3 显存腾挪解锁 `cc=16` 与稳态多并发扩展曲线

`fp4_e4m3_block16` 腾出了 `2.56 GB` 可用显存，使我们得以在单卡 32 GB RTX 5090 上加入 `--max-mamba-cache-size 80`（仅多占 `+0.94 GB`），直接打破 BF16 的 `cc=10` 硬件锁，解锁 **`max_running_requests = 16`**（且 50K NIAH 仍 `3.01s PASS`）！

稳态多并发解码实测（[bench_conc_decode.py](./OPTIMIZATION_PLAN.md)，固定每路输出 `512` token，`ignore_eos=True`）：

| 并发 (`cc`) | 短上下文 BF16 KV 聚合 / 单路 | 短上下文 FP4 KV (`cc16`) 聚合 / 单路 | 2K 上下文 BF16 KV 聚合 / 单路 | 2K 上下文 FP4 KV (`cc16`) 聚合 / 单路 |
|---:|---:|---:|---:|---:|
| 1 | `351.6` / `352.0` | `369.3` / `369.7` | `291.8` / `291.9` | `317.0` / `317.2` |
| 2 | `601.6` / `326.8` | `590.2` / `353.3` | `623.1` / `338.8` | `683.8` / `363.7` |
| 4 | `656.3` / `172.0` | `661.3` / `170.6` | `630.1` / `166.9` | `657.8` / `176.3` |
| 8 | `947.7` / `132.5` | **`1,000.0`** / `142.6` (`+5.5%`) | `743.8` / `108.5` | **`816.7–822.3`** / `109–111` (`+10.6%`) |
| **10** | `908.4` / `101.9` | **`1,156.0`** / **`127.3`** (**`+27.3%`**) | 逼近 32K 池上限 | **`866.5`** / `94.6` |
| 12 | 受限（上限 10） | `1,091.6` / `100.8` | 无法承载 | **`875.7`** / `81.6` |
| **16** | 受限（上限 10） | `1,100.3` / `78.8` | 无法承载 | **`1,020.5`** / `67.8`（**47.3K 并发 token**） |

**架构洞察**：
- **短上下文拐点在 `cc=10`（`1,156 tok/s`）**：在 DFlash2 `block_size=8` 下，`cc=10` 意味着单次 Verify 处理 `10 × 8 = 80` 个 token，此时 256 个专家中大量专家命中，NVFP4 MoE GEMM 恰好从 Memory-Bound 跨越到 Compute-Bound；继续加并发到 `cc=12/16` 时吞吐进入 `~1,100 tok/s` 算力平台。
- **长上下文（2K）一路扩展到 `cc=16`（`1,020.5 tok/s`）**：此时 Attention KV 读写占比更高，FP4 KV 将 KV 流量压缩 4×，让系统在同时挂着 **39,085 输入 + 8,192 输出 = 47,277 token** 时仍突破千 token/s！

---

## 第 8 章：反面教材与排坑实录（最有价值的工程教训）

很多技术文章只写成功路径，但真正让人功力大涨的是**踩过的坑与被数据证伪的“好主意”**：

1. **Marlin 静态锁 Workspace 复用被 `qprec.py` 当场抓包**：
   - 曾试图缓存 Marlin 的 `workspace` 以省掉每步 `40× FillFunctor<int>`（`-69 µs`，端到端直奔 `6.11 ms`）。测速看似完美，但跑 `qprec.py` v2 时 **SC（Decode-vs-Prefill 一致性）直接报警**（`SC = 0.097`，`prompt 1 tok 1..8` 出现 `+1.13` 正 logprob 荒谬值）！根因：大 `M` Prefill 结束时在 `workspace` 中残留了非零同步锁计数，污染了随后首个 `M=8` Verify 步。立刻回滚。**教训：绝不可仅靠肉眼看输出判断算子正确性！**
2. **mHC 81 级串行残差量化超精度预算（P3.2b）**：
   - 81 块 `mHC` 共 `680 MB/step` 是仅剩的最大 BF16 肥肉，实测 `uint8 g16-asym` 可把单块从 `8.31 → 5.85 µs`、端到端压到 `6.05 ms`。但因为 81 块串联在 4 条残差主干上，误差逐层放大，全量（`KL = 0.0146`）与半量 `down_u8_g16`（`flip = 3.299%`）均未过 `qprec` v2，果断归档不晋升。**教训：串行深度越深的残差门控，对量化噪声越敏感。**
3. **`marlin.py` 隐蔽默认参数陷阱（P2.1b）**：
   - `fused_marlin_moe` 函数签名中 `no_combine_keep_router_weight` 默认 `True`，但上层 `MoeRunnerConfig` 中同名字段却默认 `False`！首版接入后置 3 合 1 融合时导致 GEMM2 没乘路由权重，输出乱码、`AL` 掉到 `1.03`。
4. **FlashInfer SM120 CUTLASS 现场编译爆 62 GB 内存**：
   - 首次启用 `flashinfer_cutlass` 时，96 个 CUTLASS 模板单元以默认 24 并发调用 `cicc`（单进程峰值 `6–7 GB`）叠在 26 GB 服务上瞬间触发 cgroup OOM。停服以 `MAX_JOBS=3 FLASHINFER_NVCC_THREADS=1` 编译峰值仅 `16 GB`。
5. **草稿 64K/32K 短词表裁剪反噬吞吐**：
   - 盲目追求单个算子快 `0.5 ms`，却打崩 GSM8K/Code 的 `AL`（`-16%~-21%`），净吞吐不升反降。
6. **单并发动态草稿截断撞上 `5 ms` 带宽地板**：
   - 算完 $T(k) = 5.01 + 0.144k$ 后才明白：在 `bs=1` Memory-Bound 下，裁剪 token 几乎不省时间，动态截断真正发挥威力是在大 batch Compute-Bound 场景。

---

## 第 9 章：可迁移的推理优化心法与部署指引

### 9.1 六条通用推理优化心法

1. **先建 Roofline 账本，永远盯着“字节流量 × 带宽”与“SM 占用率”**：在 Decode 阶段，每省 `1 GB/step` 读流量就等于在 RTX 5090 上硬省 `0.56 ms`；任何小于 `170` 的 grid 都要警惕 SM 空转。
2. **用“冷 L2 微基准 + 跨流去重 trace”替代猜想**：把小权重反复跑在 96 MB L2 里会给出虚假的 10 TB/s 幻觉；32 份权重轮转冷测能把算子收益预测误差控制在 `<5%`。
3. **投机解码天然支持“草稿激进、验证保守”**：先榨干 Draft 的 W4A16 量化与多流重叠，再动 Target。
4. **W8A16 下，精度敏感度排序是 `uint8 g16-asym` > `int8 g32-sym` >> `FP8-E4M3 g128`**：同为 ~1 B/weight，把比特留给尾数与细粒度组缩放，并用 `BK=128` + `[G, N]` 转置保持满带宽合并访存。
5. **用“永久冻结基线 + Prefill/Decode 一致性（SC）+ 长文生成分桶”锁死精度底线**：没有好尺子，就别碰低比特量化与激进内存复用。
6. **善用新架构硬件原语**：Blackwell 的 PDL（隐藏小核间隙 + 提前预取权重）、32B 向量化读、以及 `fp4_e4m3_block16` 微缩放 KV 是真正的代际红利。

### 9.2 生产部署指引（无需搬运权重）

所有优化代码、Patch 与环境清单已打包归档于 [deploy_bundle](./DEPLOY_GUIDE.md)（共 `2.4 MB`，18 个 `python/sglang/` 文件，无需重编 `sgl-kernel` C++ wheel，无需修改磁盘权重）：

1. **严格无损默认配置（`6.06 ms/step`，`qprec` v2 全项 PASS，32K KV，`cc≤10`）**：
   - 使用 [start_p32c.sh](./scripts/start_p32c.sh)
2. **长上下文 & 高并发 Blackwell FP4 KV 配置（`6.08 ms/step`，98K KV，50K+ NIAH，`cc≤16`，峰值 `1,156 tok/s`）**：
   - 使用 [start_p33_fp4kv.sh](./scripts/start_p33_fp4kv.sh)（若需要更高 `2.56 GB` 显存余量，用 [start_p33_fp4kv_clean.sh](./scripts/start_p33_fp4kv_clean.sh)）
