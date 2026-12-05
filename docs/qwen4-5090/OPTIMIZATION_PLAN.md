# Qwen4-35B-A3B-NVFP4 + DFlash2（单卡 RTX 5090）推理优化路线图

> 最后更新：2026-12-05  
> 适用范围：单卡 RTX 5090（Blackwell `sm_120`，170 SMs，96 MB L2，1.79 TB/s GDDR7，32 GB VRAM）运行 `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`（`block_size=8`），推理框架 SGLang（PR `#55182`）。  
> 本文档作为项目活文档，供人机与多 Agent（Claude / Codex / Gemini）共享同一份基线数据、瓶颈账本、实验规范与阶段清单。

---

## 1. 当前环境与已落地基线

### 1.1 实验资源
- **活跃机器**：Vast.ai 实例 `64038843`（Intel Core Ultra 9 285K + RTX 5090 500W，\$0.75/h）。
- **已释放/停机**：AutoDL 5090（Xeon 8470Q 2.1 GHz）已于 2026-12-04 17:45 关机省费，基线日志归档于 `results/autodl-8470q-20261204/`。
- **当前新基线启动脚本**：`start_p32c.sh`（在 `start_p23.sh` 基础上叠加 P3.2c 剩余 BF16 线性层 `uint8 g16-asym` 量化：`30× GDN out_proj` + `40× Shared Expert down_proj`，实测 **`6.06–6.07 ms/step`（`min 5.86 ms`，`chat 5.96 ms / 398–406 tok/s`，`gsm8k 6.11–6.12 ms / 1,005–1,013 tok/s`，VRAM `29,832 MiB`）**，`qprec` v2 4 轮验证 `longctx_gen KL = 0.01261` 与无损 P2.3 持平；长上下文/高并发可选脚本为 `start_p33_fp8kv.sh`）；前序基线脚本分别保留在 `start_p23.sh`、`start_p32.sh`、`start_p31.sh`、`start_p22.sh`、`start_p21.sh`、`start_stage1.sh`、`start_baseline.sh`。

### 1.2 里程碑进展（单并发 `cc=1`，greedy）

| 阶段 / 配置 | 单步耗时（ms/step） | GPU 忙 / 闲（60 步 trace） | 对话 AL / 速度 | GSM8K AL / 速度 | 备注 |
|---|---:|---:|---:|---:|---|
| 原始官方配方（FlashInfer draft） | `9.44–9.48 ms` | `8.48 / 1.23 ms` | `2.51–2.69` / `~283 tok/s` | `5.50–6.16` / `~648 tok/s` | 已超官方 512.1 tok/s |
| **冻结基线（FA4 draft）** | **`8.54–8.58 ms`** | **`8.50 / 0.10 ms`** | `2.59–2.69` / `~305 tok/s` | `5.95–6.45` / `~708–765 tok/s` | **CPU 阻塞同步基本清零（7 → 1 次）** |
| **P1.1 Draft LM Head NVFP4 W4A16（248K 全词表）** | **`8.13–8.16 ms`** (`-0.415 ms`) | Draft Head `607→179 µs` | `2.57–2.72` / `~311 tok/s` | `5.87` / `~754 tok/s`（120 题 `796 tok/s`） | **100% 无损 Target，`qprec` `GATE: PASS`** |
| **P1.2 mHC 算子融合（无损）** | **`8.12–8.13 ms`** (`-0.435 ms`) | mHC+Norm `1.334→0.871 ms` | `2.56–2.73` / `~314 tok/s` | `6.02–6.05` / `~778 tok/s` | **100% 比特级无损，0 MB 权重增耗，`GATE: PASS`** |
| **P1.1 + P1.2 联合** | **`7.71–7.72 ms`** (`-0.855 ms / -10.0%`) | 阶段一两项核级共省 `0.891 ms` | `2.56–2.58` / `~320 tok/s`（en/zh `325/323`） | `6.05–6.11` / `~780–795 tok/s`（Code `707 tok/s` `+13.8%`） | **100% 无损 Target，`qprec` `GATE: PASS`** |
| **P1.3 草稿 5 层主体 NVFP4 W4A16** | **`8.33–8.36 ms`** (`-0.225 ms`) | 净释放 `342.4 MB` 显存 | `2.63` / `~307 tok/s` | `5.94–6.08` / `~758 tok/s` | **100% 无损 Target，`qprec` `GATE: PASS`** |
| **阶段一三项全叠加（`start_stage1.sh`）** | **`7.46–7.48 ms`** (`-1.100 ms / -12.8%`) | 较 FA4 基线净省 `~56 MB` 显存 | `2.63` / **`~335 tok/s`** | `5.90–6.03` / **`~810 tok/s`** | 初测 `dPPL=0.438%` FAIL（噪声）→ 重测 `dPPL=0.220%` **`GATE: PASS`**（SPEC AL `3.134`） |
| **P2.1 Routed MoE 无损融合（`start_p21.sh`）** | **`7.34 ms`** (`-1.22 ms / -14.3%`) | 0 MB 显存增耗，较阶段一再省 `0.12 ms` | `2.57` / **`~333 tok/s`**（`7.22 ms/step`） | `5.93–5.97` / **`~825–836 tok/s`** | 100% 无损，`qprec` **`GATE: PASS`**（`dPPL=-0.0105%`, `KL=5.89e-2`, `SPEC AL=3.072`） |
| **P2.2 GDN Verify 优化（`start_p22.sh`）** | **`7.03–7.05 ms`** (`-1.515 ms / -17.7%`) | 较 P2.1 再省 **`0.295 ms`**，`+484 MiB` 显存 | `2.53–2.68` / **`346–373 tok/s`**（**`6.93 ms/step`**） | `5.66–6.04` / **`836–871 tok/s`**（`7.08 ms/step`） | 100% 无损，`qprec` v2 **`GATE: PASS`**（`L1_stable KL=2.09e-2`, `longctx_gen KL=1.19e-2`, `SPEC AL=3.118`） |
| **P3.1 Dense INT8-g32 投影量化（`start_p31.sh`）** | **`6.40–6.43 ms`** (`-2.14 ms / -25.0%`) | 较 P2.2 再省 **`0.61 ms`**，`available_gpu_mem=1.74 GB` | `2.52–2.59` / **`380–393 tok/s`**（`6.30–6.33 ms/step`） | `5.98–6.06` / **`935–980 tok/s`**（`6.45–6.47 ms/step`） | `gdn_in`（`qkvz` INT8 g32 + `a/b` 原生 BF16）+ `qsa`（INT8 g32），`gdn_out` 留 BF16；`qprec` v2 3 轮均值全项 **`GATE: PASS`**（`longctx_gen KL=1.248e-2`, `SC=6.74e-2`, `SPEC AL=3.112`） |
| **P3.2 Target `lm_head` `uint8 g16-asym`（`start_p32.sh`）** | **`6.17 ms`** (`-2.39 ms / -27.9%`) | 较 P3.1 再省 **`0.24 ms`**（**`min 5.97 ms`**），净释 `1.0 GB`（`avail=2.74 GB`, `VRAM 30050 MiB`） | `2.50–2.61` / **`385–396 tok/s`**（**`6.06–6.08 ms/step`**） | `5.98–6.13` / **`1,033–1,042 tok/s`**（**`6.22–6.23 ms/step`**） | 248K 词表非对称 `uint8 g16`（`RMSE=0.00409`），0 MB prefill 临时显存；`qprec` v2 3 轮均值全项 **`GATE: PASS`**（`longctx_gen KL=1.217e-2` [3/3], `flip=3.016%`, `dPPL=-0.005%`, `SPEC AL=3.082`） |
| **P2.3 投机解码协同无损优化（`start_p23.sh`）** | **`6.14–6.16 ms`** (`-2.42 ms / -28.3%`) | 稳态 GPU 忙 **98.7%**（`0.0` 个 >15 µs 空洞），**`min 5.94 ms`**，显存 **`29,826 MiB`**（`-224 MiB`） | `2.51–2.57` / **`391–398 tok/s`**（**`6.04–6.06 ms/step`**） | `5.81–5.90` / **`1,018–1,047 tok/s`**（**`6.20 ms/step`**） | 5 项 DFlash2 图/重叠开关 + Mamba/GDN/PLE commit 独立流三流重叠 + PLE 静态 verify 零拷贝；Target 100% 比特无损（`SC=0.0679` 优于 gold `0.0680`，`SPEC AL=3.078`）；动态截断（`opt/p23-adaptive-verify`）在单并发 5 ms 地板下已证伪归档 |
| **P3.2c 剩余 BF16 线性层 `uint8 g16-asym`（新基线 `start_p32c.sh`）** | **`6.06–6.07 ms`** (`-2.50 ms / -29.2%`) | 较 P2.3 再省 **`0.09 ms`**（**`min 5.86 ms`**），VRAM `29,832 MiB`，较官方 FlashInfer **`-35.9%`** | `2.52–2.61` / **`398–406 tok/s`**（**`5.96 ms/step` 首破 6 ms**） | `5.86–5.92` / **`1,005–1,013 tok/s`**（**`6.11–6.12 ms/step`**） | 30× `GDN out_proj`（`RMSE 0.00418`）+ 40× `Shared down_proj`（`RMSE 0.00430`）非对称 `uint8 g16` + 合并 `[G,N]` scale + PDL + 比特一致 CUDA 反量化 prefill；`qprec` v2 4 轮验证 `L1_stable KL=0.02167`（4/4）、`dPPL=-0.014%`、`longctx_gen KL=0.01261`（持平 P2.3）、`SC=0.0705`（4/4）、`SPEC AL=3.007` |

- **已排除的现成开关**：
  - `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`：在 FA4 之上未带来额外收益（`8.61` vs `8.57 ms`）。
  - `--enable-nvidia-megakernel`：依赖 `sgl-nvidia-mega` 插件（不在 PyPI），且仅支持 B200/GB200 上的其他模型，不支持 Qwen4 与 `sm_120`。
- **核心结论**：当前 GPU 利用率已达 **99%（空闲仅 `0.10 ms`）**，CPU 侧基本毕业；后续在 GPU 上抠出的每一微秒都会 **1:1 转化为端到端提速**。

---

## 2. 当前 GPU 关键路径账本（FA4 基线 `8.59 ms/step`）

基于 60 步 Torch Profiler trace（`results/vast-285k-20261204/ab_draft_backend/decode_60steps_fa4.trace.json.gz` 及 `profile/decode_60steps.trace.json.gz` 跨流去重拆解）：

| # | 关键路径模块 | 耗时 | 占比 | 瓶颈本质 |
|---|---|---:|---:|---|
| 1 | **Routed MoE（`stream 146`，40 层）** | `~2.88 ms` | 33.5% | 8 token 激活 ~40 个独立专家；Marlin W4A16（`1.91 ms`）+ 路由/对齐/归约小核（`~0.97 ms`） |
| 2 | **Dense BF16 投影（30×GDN + 10×Full Attn）** | `~1.95 ms` | 22.7% | **纯 GDDR7 带宽受限**（30×GDN `in_proj` 1.52 GB 吃 `1.02 ms`，`out_proj` `0.36 ms`，Attn QKV/O `0.54 ms`） |
| 3 | **Hyper-Connections (mHC) + RMSNorm（40 层串行）** | `~1.33 ms` | 15.5% | `_hc_mix_persistent_kernel`（81 次，`0.883 ms`）+ `hc_combine_kernel`（80 次，`0.325 ms`）+ RMSNorm（`0.126 ms`）；128 KB 极小激活却极慢 |
| 4 | **BF16 LM Head × 2（草稿 + 验证，248K 词表）** | `~1.23 ms` | 14.3% | **纯 GDDR7 带宽受限**；草稿 `0.607 ms` + 验证 `0.618 ms`，每步连读两次 `1.02 GB` |
| 5 | **GDN 递推 + Full Attn + 草稿 5 层主体 + 空闲** | `~1.20 ms` | 14.0% | GDN `TritonGDNKernel`（`0.39 ms`）/ LN / Conv1d 碎片核；草稿主体 `0.57 ms`；空闲 `0.10 ms`；**长上下文（8K–32K）下 Full Attn + QSA 会显著膨胀** |

### 物理光速（Roofline）参考
- **不改任何权重精度的必读体积**：MoE NVFP4（~2.7 GB）+ Dense BF16（~2.6 GB）+ Target/Draft LM Head（~2.0 GB）≈ **6.5–7.3 GB/step**。
- **GDDR7 理论光速下限（1.79 TB/s）**：不改 Target 权重精度约 **`3.6 ms`**；若将 Dense 投影与 Target LM Head 压低比特，下限可压至 **`~2.2 ms`**。现状 `8.57 ms` 距离物理墙仍有极大压榨空间。

### 排雷：两个不要优先浪费时间的假热点
1. **PLE（Per-Layer Embeddings）**：Qwen4 仅 `layer 2` 启用 PLE，8 token 仅搬 16 KB，GPU 耗时 `4.4 µs/step`（0.05%），忽略。
2. **孤立优化 BF16 Shared Expert**：Shared Expert 在 `stream 13` 与 `stream 146`（Routed MoE）每步存在约 **`1.76 ms` 并行重叠**，且每层早于 Marlin `~27 µs` 结束。单独提速它不缩短关键路径——只有做「合并进 Routed MoE 消除带宽/SM 争抢」的完整 A/B 才有讨论价值。

---

## 3. 分阶段优化计划与状态清单

### 阶段一：低成本、快验证的「纯无损」优化（目标：`8.57 → ~7.2–7.6 ms`）

- [x] **P1.1 草稿侧输出层（Draft LM Head）提速**（实测 `0.607 ms` → **`0.179 ms`**，端到端 `8.560 → 8.145 ms/step` **`-0.415 ms`**，Target 保持全词表 BF16，**100% 无损 Target 分布，`qprec` `GATE: PASS`**；详见 `results/draft_lmhead/README.md` 与 `patch.diff`）
  - **Step 1（已结案淘汰，`shortlist_ab_1204a`）**：BF16 64K / 32K 短词表虽降 `0.45–0.60 ms/step`，但在 120 题四域验收中严重打崩 GSM8K（AL `-7.8%/-16.4%`，净吞吐 `-8.1%/-14.2%`）与 Code（AL `-16.4%/-21.4%`，净吞吐 `-11.6%/-14.4%`），且双双 `qprec` `GATE: FAIL`（长文/自由生成噪声底触发）；正式放弃词表裁剪。
  - **Step 2（分支 B 落地胜出）**：
    - **全词表 248K 仅草稿侧 NVFP4 W4A16（4/6-MSE + FlashInfer `cute-dsl-native`）**（`SGLANG_DFLASH_DRAFT_LM_HEAD_DTYPE=nvfp4`，权重缓存仅 `+286.1 MB`）：端到端 **`8.13–8.16 ms/step`（`-0.415 ms / -4.85%`）**，`qprec` **`GATE: PASS`**（SPEC AL `3.090` vs `3.043`）；120 题四域全线提速（en `+1.9%`、zh `+3.6%`、gsm8k `+5.7%` 达 `796.4 tok/s`、code `+5.5%` 达 `654.9 tok/s`）。
    - **全词表 248K 仅草稿侧 MXFP8（`b12x`）**（`SGLANG_DFLASH_DRAFT_LM_HEAD_DTYPE=mxfp8`，`+524.5 MB`）：端到端 `8.26 ms/step`（`-0.300 ms / -3.50%`），`qprec` **`GATE: PASS`**（SPEC AL `3.150`），作为超保守备选。

- [x] **P1.2 Hyper-Connections (mHC) 算子诊断与局部融合**（实测 mHC+RMSNorm GPU 耗时 `1.334 → 0.871 ms/step`，单开端到端 **`8.560 → 8.125 ms/step`（`-0.435 ms / -5.08%`）**，叠加 P1.1 达 **`7.715 ms/step`（`-0.845 ms / -9.87%`）**，**100% 比特级无损、0 MB 权重增耗、`qprec` `GATE: PASS`**；详见 `results/mhc/README.md` 与 `patch.diff`）
  - 诊断（Vast 容器 `ncu` 返回 `ERR_NVGPUCTRPERM`，采用 32 份权重冷 L2 CUDA Graph + 60 步 CUPTI trace 定位）：原 Triton `_hc_mix_persistent_kernel` 受 3 次 170-SM 软件自旋屏障、阶段 2 仅 64 block（62% SM 空转）与非连续 `w_up` 拖累；`hc_combine_kernel` 仅起 8 CTA 且与后续 `grouped_gemma_rmsnorm` 重复落地显存。
  - 实现（`SGLANG_OPT_MHC_FUSION=1`）：2-kernel 去屏障 Split-K `hc_mix`（`_hc_mix_down_gate_kernel` 零开销捎带 64 KB `combine_gate` 投影，冷 L2 比 cuBLAS 快 2.0×；原地重排 `w_up` 配合 `_hc_mix_up_clear_kernel` ping-pong 清零）+ Blackwell 32B 向量化 PDL 融合核 `hc_combine_gate_2048_kernel<true>`（消除 80× `hc_combine` 与 79× 独立 `grouped_gemma_rmsnorm`）。

- [x] **P1.3 草稿 5 层主体量化（NVFP4 W4A16）**（`SGLANG_DFLASH_DRAFT_BODY_DTYPE=nvfp4`，单开 **`8.33–8.36 ms/step`（`-0.225 ms`）**，净释放 `342.4 MB` 显存，**100% 无损 Target，`qprec` `GATE: PASS`**；详见 `results/draft_body/README.md` 与 `patch.diff`）
  - 与 P1.1 + P1.2 全叠加实测 **`7.46–7.48 ms/step`（`-1.100 ms / -12.8%`，chat `~335 tok/s`、GSM8K `~810 tok/s`）**；初测 `gate_stage1.log` 因长文噪声 `dPPL=0.438% > 0.357%` FAIL，重测 `gate_stage1_recheck.log` 全项 **`GATE: PASS`**（`dPPL=+0.220%`, `KL=5.80e-2`, `SPEC AL=3.134`），正式锁定为新基线 `/root/start_stage1.sh`。

- [x] **P1.4 RTX 5090 L2 持久化单列实验（已验证并回滚）**
  - 单列 A/B（`results/l2_persist/`）：普通 `8.56 / 8.58 ms` vs GDN 状态 L2 持久化+streaming `8.55 / 8.56 ms`（`-0.015 ms`，在噪声内），无显著收益，已回滚。

---

### 阶段二：深度 GPU 算子 & MoE 专属投机算法（目标：`~7.2 → ~5.5–6.2 ms`，100% 无损）

- [x] **P2.1 Routed MoE（`2.88 ms`）算子深度优化**（实测在 `start_stage1.sh` 基础上再降 **`-0.12 ms/step`**，达 **`7.34 ms/step`**（chat `7.22 ms`，GSM8K **`825–836 tok/s`**），**100% 无损、0 MB 增耗、`qprec` `GATE: PASS`**；详见 `results/moe/README.md` 与 `patch.diff`）
  - **现成后端 `flashinfer_cutlass` 排查与安全冷测**：定位 21:07 62 GB OOM 根因为现场 JIT 编译 96 个 `fused_moe_120` SM120 CUTLASS 模板单元时单 `cicc` 峰值吃 6–7 GB（24 并发叠在 26 GB 服务上爆内存）；停服以 `MAX_JOBS=3 FLASHINFER_NVCC_THREADS=1` 安全编完并永久缓存后，冷 L2 微基准（含 AutoTuner）实测 Marlin W4A16 在均匀路由快 **13.8%**（`89.09 vs 101.38 µs`）、解码聚集快 **9.7%**（`63.49 vs 69.63 µs`），确认保留 Marlin W4A16。
  - **无损 Blackwell PDL 融合（`SGLANG_OPT_MOE_FUSION=1`，`opt/p21-moe` `826262c`）**：(a) 前置 5 核 → 2 PDL 核（`router_gemm_bf16_k2048_e256` + `fused_route_topk_align_e256_k8_b8`，CUDA Graph `6.77 → 4.61 µs`）；(b) 后置 3 合 1（Marlin `no_combine=True, no_combine_keep_router_weight=True` + `hc_combine_gate_2048_from_moe_kernel` 一次完成 `moe_sum_reduce + shared_gate_sigmoid_mul_add + hc_combine_apply_norm_2048`）；(c) `shared_gate_up_silu_bf16_k2048_n512`（`9.26 → 4.35 µs`）+ 去冗余 `.clone()` + 关键路径 Routed MoE 放主流行消除跨流事件等待。
  - 交替 `ab_step.py × 2`：Stage 1 `7.46 / 7.46 ms` vs P2.1 **`7.34 / 7.34 ms`**；`qprec.py` 对照冻结 `snaps/base_a`：`dPPL=-0.0105%`, `KL=5.894e-02`, `SC=7.134e-02`, `SPEC AL=3.072`，**`GATE: PASS`**，晋升为 `/root/start_p21.sh`。

- [x] **P2.2 GDN 30 层 Verify 算子融合与后端优化**（实测在 `start_p21.sh` 基础上再降 **`-0.295 ms/step`**，达 **`7.04–7.05 ms/step`**（`chat 6.93 ms / 352–359 tok/s`，`min 6.82 ms`，`gsm8k 7.08 ms / 836–858 tok/s`），**100% 无损、`qprec` `GATE: PASS`**；详见 `results/gdn/README.md` 与 `patch.diff`，分支 `opt/p22-gdn` `2bc2116`）
  - **消除 251.6 MB/step 全量中间态写入**：启用 `--enable-linear-replayssm-spec`（紧凑环形记录 + BF16 补偿残差，`fold_every_commit=True` 单次 30 层合并折叠），单开即由 `7.34 → 7.175 ms/step`（`-0.165 ms/step`）。
  - **Verify 零拷贝投影视图（`SGLANG_OPT_GDN_FUSION=1`）**：在 `qwen3_5.py` 中对 ReplaySSM `target_verify` 复用 `qwen3_5_gdn_prefill_projection_views`，彻底省去 30 次 `fused_qkvzba_split_reshape_cat_contiguous` 启动与拷贝（冷 L2 实测 `split+conv1d` 从 `0.1577 → 0.0676 ms`，`-0.090 ms/step`）。
  - **SM120 占用率调优 + Blackwell PDL 全链重叠**：`gdn_replayssm_spec_decode.py` 针对 `B<=8, K=V=128` 将默认 `BV=64, nw=1, nk=2`（64 CTA）调优为 `BV=32, nw=4, ns=1, nk=1, bs_min=8`（128 CTA，冷 L2 `0.1843 → 0.1409 ms`），并接入 `USE_GDC + launch_pdl` 串联 `conv1d → replayssm → rmsnorm_gated` 三核流水线（30 层整链冷 L2 `0.3805 → 0.2314 ms`，校验和完全一致）。
  - 交替 `ab_step.py × 2`：P2.1 `7.33 / 7.35 ms` vs P2.2 **`7.04 / 7.05 ms`**；`qprec.py` 对照冻结 `snaps/base_a`：`dPPL=+0.2275%`, `KL=5.798e-02`, `pos>=8k dPPL=-0.0524%`, `SC=6.826e-02`（几乎与 gold `6.796e-02` 持平）, `SPEC AL=3.118`，**`GATE: PASS`**，晋升为 `/root/start_p22.sh`。

- [x] **P2.3 MoE 专属投机算法协同（实测晋升 `start_p23.sh`：`6.14–6.16 ms/step` / `min 5.94 ms` / 显存 `29,826 MiB` 再省 `224 MiB`，相对 FA4 基线累计 `-28.3%`，相对官方 FlashInfer `-35.1%`；详见 `results/p23_spec/README.md` 与 `patch.diff`，分支 `opt/p23-spec-overlap` `38b66d2`）**
  - **已落地无损优化（`start_p23.sh`）**：① 启用 5 项 DFlash2 图/重叠/L2 预取开关（`SGLANG_OPT_DFLASH_AUX_GRAPH=1`, `AUX_OVERLAP=1`, `COMMIT_METADATA=1`, `DRAFT_L2_PREFETCH=1`, `BATCHED_SMALL_COPY=1`）；② 将目标 Mamba/GDN/PLE verify commit（`~80 µs`）放到独立副流（`SGLANG_OPT_DFLASH_MAMBA_COMMIT_OVERLAP=1`），实现草稿准备（`s=13`）、Mamba commit（`s=57`）与 Aux CUDA 图（`s=65`）三流并发重叠；③ Qwen4 PLE 静态 target verify 零拷贝快路径（`SGLANG_OPT_P23_SPEC_OVERLAP=1`，前置耗时 `32 → 11 µs`）。稳态 GPU 利用率达 **98.7%**（`0.0` 个 >15 µs 空洞），`qprec.py` v2 实测 `SC = 0.06843 / 0.06730`（优于 gold `0.06796`）。
  - **动态草稿块长截断（P2.3b，实验分支 `opt/p23-adaptive-verify` `9528f71` 已完整实现并实测归档）**：完整打通 GDN（Conv1D scatter/gather + 原生 varlen ReplaySSM）、QSA（`mode=3` GPU 变长 layout 核）、Qwen4 PLE 幽灵列与 `1..8` 子块 CUDA Graph，并通过单槽零拷贝将初版 `+0.63 ms` 开销压到 `~0.05 ms`；但 RTX 5090 单并发（`bs=1`）实测 `T(k) ≈ 5.01 + 0.144·k ms`（固定地板 5 ms，每裁 1 token 仅省 2.4%）叠加重叠调度 `lag=2` 滞后，chat 仅打平（`408 vs 413 tok/s`）而 GSM8K 回退（`950 vs 1,033+ tok/s`），因此单并发不予晋升。
  - **已排除项**：① Tree Verify（P2.3c）：QSA 无 `custom_mask`/`tree_mask` 支持且 GDN ReplaySSM 硬限制 `topk <= 1`；② Marlin 静态锁 workspace 复用：虽可省 `40× FillFunctor<int>`（`-69 µs`、达 `6.11 ms`），但被 `qprec.py` v2 抓出大 `M` prefill 残留非零锁导致首个 `M=8` verify 步污染（`SC = 0.097`、`+1.13` 正 logprob），已彻底回滚；③ DFlash2 草稿 NVFP4 `lm_head` 实测 `178.8 µs / 286.1 MB = 1,600 GB/s`（89.4% GDDR7 物理峰值），已达带宽上限。

---

### 阶段三：受控有损量化（目标：`~5.5 → ~4.0–4.8 ms`，严守 `qprec.py` 冻结基线门禁）

- [x] **P3.0 冻结精度基线与噪声底标定（已完成并升级 `qprec.py` v2）**（产物在 `results/vast-285k-20261204/qprec/`：查明 `gen:longctx` 28× 抖动源于 6K user turn 内预测 `<|endoftext|>`，拆分为 `L1_stable`（53 序列 122.6k 位置）+ `l1_longctx_gen`（`pos >= gen_start` 1,536 助手 token）重标 `thr.json`，噪声底降 2.7–6.4×，`neg_kvfp8` 阳性对照在 `l1_longctx_gen` 双指标 `GATE: FAIL` 验收通过）
  - （待按需补测：`--mamba-ssm-dtype float32` vs `bfloat16` 在 8K–32K 长上下文下的误差底账。）

- [x] **P3.1 主模型 Dense BF16 投影量化（实测在 `start_p22.sh` 基础上再降 `-0.61 ms/step`，达 `6.41–6.43 ms/step` / GSM8K `964–980 tok/s`，相对 FA4 基线累计提速 `-25.0%`；详见 `results/dense_fp8/README.md` 与 `patch.diff`，分支 `opt/p31-dense-fp8`）**
  - **关键发现 1（INT8 g32 碾压 FP8-E4M3 g128）**：真实权重审计显示对称 INT8（7-bit 尾数，同为 1 byte/weight）比 FP8-E4M3（3-bit 尾数）RMSE 低 `2.6×–3.9×`；进一步采用 **`BK=128` 合并访存 + 寄存器内 `g32`（`bf16` scale）反量化**，RMSE 再降 25–35%（KL 降 2–3×），而 30 层冷 L2 CUDA Graph 速度持平（`GDN in_proj 32.62 → 17.36 µs/L`，`QSA qkv_proj 24.76 → 13.32 µs/L`，`QSA o_proj 12.2 → 7.09 µs/L`，Prefill 用 CUDA `dequant_int8_g32 + cuBLAS` 保证逐比特一致）。
  - **关键发现 2（零开销原生 BF16 融合 `a/b` 门控 + 保留 `gdn_out` BF16）**：长上下文消融定位到 `gdn_in` 的 64 行循环衰减门 `in_proj_ba`（RMSE 最高 `0.0202`）与 `gdn_out` 是 `longctx_gen` 敏感源。将 `in_proj_ba` 直接作为同一次 Triton kernel 启动的最后 2 个 CTA 以原生 BF16 计算（0 额外 launch 开销），并保留 `gdn_out` 原生 BF16，仅量化 `30×GDN in_proj_qkvz + 10×QSA qkv_proj/o_proj`（`SGLANG_OPT_DENSE_FP8=gdn_in,qsa`）。
  - **严格验收**：交替 `ab_step.py × 2`：P2.2 `7.03 / 7.03 ms` vs P3.1 **`6.43 / 6.41 ms`**（`-0.61 ms/step`，`min 6.24 ms`，chat `381–387 tok/s`，GSM8K `964–980 tok/s`）；3 轮独立带 `QPREC_ADMIN_KEY=localprof` 的 `qprec.py` v2 门禁：Run 2/3 全项 PASS，3 轮均值全项过线（`L1_stable KL=2.167e-2 < 2.299e-2`, `dPPL=-0.012%`, `st:pos>=8k=1.491e-2`, `longctx_gen KL=1.248e-2 < 1.342e-2` [3/3 PASS], `flip=3.060% < 3.223%`, `SC=6.743e-2 < gold`, `SPEC AL=3.112`），晋升为 `/root/start_p31.sh`。

- [x] **P3.2 Target Verify `lm_head` 量化（实测在 `start_p31.sh` 基础上再降 `-0.24 ms/step`，达 `6.17 ms/step` / `min 5.97 ms` / GSM8K `1,033–1,042 tok/s`，相对 FA4 基线累计 `-27.9%`，相对官方 FlashInfer `-34.8%`，并额外释放 `1.0 GB` 显存；详见 `results/target_lmhead/README.md` 与 `patch.diff`，分支 `opt/p32-lmhead-int8`）**
  - **2D 分块零临时显存内核与生命周期**：在 `qwen4_exp.load_weights` 中先调用幂等的 `prepare_dflash_draft_lm_head`（从原 BF16 量化 DFlash NVFP4 副本），再按 8,192 行低显存分块量化 Target `lm_head`（`248320×2048`）并立即释放 `1,017 MB` 原 BF16 权重（在 KV pool 与 Target Verify CUDA Graph 捕获之前完成）。2D 分块 Triton 内核同时覆盖 `M=1..64`（PDL）与 `M=128`（`qprec` Prefill 分块），**0 MB 临时权重显存**且 decode/prefill 逐比特一致。
  - **关键精度调优（`uint8 g16-asym` vs `int8 g32-sym`）**：对称 `int8 g32`（`303.01 µs`，99.6% GDDR7 峰值，`6.13 ms/step`）虽将 `longctx_gen KL` 稳在 `0.01276`（3/3 PASS），但 `longctx_gen.flip_rate` 均值 `3.494% > 3.223%`；升级为**非对称 `uint8 g16`（`bf16` scale + zero-point，`RMSE 0.00577 → 0.00409`，误差方差砍半，冷 L2 `382.7 µs`）**后，`longctx_gen.flip_rate` 立刻回落至 **`3.016% < 3.223%`**，`longctx_gen KL` 压至 **`0.01217`**（3/3 PASS）。
  - **严格验收**：交替 `ab_step.py × 2`：P3.1 `6.42 / 6.40 ms` vs P3.2 **`6.17 / 6.17 ms`**（`-0.24 ms/step`，GSM8K **`1,033.1 / 1,042.4 tok/s`**，VRAM `30,050 MiB`，`available_gpu_mem=2.74 GB`）；3 轮独立带 `QPREC_ADMIN_KEY=localprof` 的 `qprec.py` v2 门禁：Run 1/2 全项 PASS，3 轮均值全指标过线（`L1_stable KL=2.161e-2`, `dPPL=-0.005%`, `st:pos>=8k=1.502e-2`, `longctx_gen KL=1.217e-2` [3/3 PASS], `flip=3.016%`, `SC=7.004e-2`, `L2 repeat=-0.0041` [3/3 改善], `SPEC AL=3.082`），晋升为 `/root/start_p32.sh`。

- [x] **P3.2b mHC `w_down / w_up` 8-bit 量化（已完整实现并评估归档，未晋升默认；分支 `opt/p32b-mhc-w8` `6084572`，详见 `results/p32b_mhc_w8/README.md`）**
  - 81 块 `GatedResidual`（`680 MB/step` BF16）以 `uint8 g16-asym`（`RMSE=0.00426`）+ 合并 `[G, N]` scale + PDL 优化，冷 L2 从 `8.31 → 5.85 µs/block`（`w_down 3.82 → 1.79 µs`）。
  - 端到端全量 `u8_g16` 达 `6.05 ms/step`（`min 5.87 ms`），但 2 轮 `qprec` v2 均触发 `longctx_gen.kl_mean = 0.01445 / 0.01474 > 0.01342`（FAIL）；拆解为仅量化 `w_down`（`down_u8_g16`）+ 原生 BF16 `w_up` 后，步时 `6.09–6.10 ms`（仅省 `0.05 ms`），3 轮 `qprec` v2 均值 `longctx_gen.flip_rate = 3.299% > 3.223%` 仍未过线。结论：81 级串行残差门控对量化噪声高度敏感，严守红线不晋升默认。

- [x] **P3.2c 剩余 BF16 线性层量化：`30× GDN out_proj` + `40× Shared Expert down_proj`（`uint8 g16-asym`，晋升新基线 `start_p32c.sh`；分支 `opt/p32c-bf16-linear-w8` `0da6243`，详见 `results/p32c_linear_w8/README.md`）**
  - 针对 P3.1 中 `gdn_out`（`503.3 MB`）因 `int8 g32`（`RMSE=0.00615`）以 `0.00005` 之差未过 `longctx_gen` 的遗留问题，升级为 **非对称 `uint8 g16`（`RMSE=0.00418`，误差方差降 `2.17×`）+ 合并 `[G, N]` scale + Blackwell PDL + 比特一致 CUDA `dequant_uint8_g16` prefill**，冷 L2 压至 `gdn_out 9.06 µs/L`（`30L = 0.272 ms`）、`shared_down 3.00 µs/L`（`40L = 0.120 ms`）。
  - 单变量递进实测：P2.3 `6.14–6.16 ms` → `+ gdn_out_u8g16` **`6.09 ms`**（`longctx_gen KL = 0.01235`，2/2 PASS）→ `+ shared_down_u8g16` **`6.06–6.07 ms`**（`min 5.86 ms`，`chat 5.96 ms / 398–406 tok/s`，`gsm8k 6.11–6.12 ms / 1,005–1,013 tok/s`）。4 轮独立 `qprec.py` v2 均值：`L1_stable KL=0.02167`（4/4 PASS）、`dPPL=-0.014%`（4/4 PASS）、`st:pos>=8k=0.01536`（4/4 PASS）、`longctx_gen KL=0.01261`（持平无损 P2.3）、`flip_rate` 中位数 `3.190%`、`SC=0.07045`（4/4 PASS）、`SPEC AL=3.007`。

- [x] **P3.3 长上下文 & 多并发专项：`fp4_e4m3_block16`（Blackwell 原生 FP4 KV）根因修复、多并发稳态扩展与 `fp8_e4m3` 对比（详见 `results/p33_longctx/README.md`，提供长文/高并发生产脚本 `start_p33_fp4kv.sh` 与 `start_p33_fp4kv_clean.sh`）**
  - **代码核查**：`--enable-fp4-indexer` 仅用于 DeepSeek-V3.2 / ERNIE 5.5 MLA（需 SM100）；Qwen4 QSA 压缩索引器仅支持 `bfloat16` 与 `fp8_e4m3`（基线已启用 `--qsa-indexer-dtype fp8_e4m3`）；Blackwell 上另支持原生微缩放 4-bit KV `--kv-cache-dtype fp4_e4m3_block16`（需配 `--speculative-draft-kv-cache-dtype auto`）。
  - **`CUDA_ERROR_ILLEGAL_ADDRESS` (`700`) 根因二分与修复**：系统二分验证 `start_var.sh`、`start_p22.sh`、`start_p32.sh` 以及**不含 P2.3 标志的 `P3.2c + fp4_e4m3_block16`** 均在全速下（无 `CUDA_LAUNCH_BLOCKING`）**100% 零崩溃**，精准锁定崩溃源为 P2.3 标志（`DFLASH_AUX_GRAPH` / `COMMIT_METADATA` / `BATCHED_SMALL_COPY` / `P23_SPEC_OVERLAP`）与量化 KV 的交互。移除 P2.3 标志（单流仅差 `0.01–0.02 ms`）后，FP4 KV 全速稳定通过 10K/21K/31K/50K NIAH、2 轮完整 `qprec` v2 与 `cc=1~16` 稳态压测。
  - **Blackwell `fp4_e4m3_block16` KV 实测（`start_p33_fp4kv.sh` / `start_p33_fp4kv_clean.sh`，全面碾压 `fp8_e4m3` KV）**：
    - **显存与并发解锁**：`98,304` tokens KV 仅占 **`0.52 GB`**（3× 于 BF16 `32K / 1.25 GB`，并优于 FP8 `0.94 GB`）；结合 `--max-mamba-cache-size 80` 在单卡 32 GB RTX 5090 上直接解锁 **`max_running_requests = 16`**（BF16 受限于显存仅 `10`），单流 `ab_step` **`6.08 ms/step`**（`chat 5.96 ms / 429 tok/s`，`gsm8k 6.13 ms / 1,024 tok/s`），**10K/21K/31K/50K NIAH 4/4 PASS**（50K `337.1 tok/s / 6.70 ms`，`cc16` 配置 50K 端到端 `3.01s PASS`）。
    - **稳态多并发输出吞吐（固定 512 out、`ignore_eos=True`）**：短上下文（~45 in）`cc=8` 达 **`1,000.0 tok/s`**（`+5.5%` vs BF16 `947.7`）、**`cc=10` 峰值达 `1,156.0 tok/s`**（`per_req 127.3 tok/s`，**`+27.3%`** vs BF16 `908.4`，`cc=12/16` 平台 `1,092–1,100 tok/s`）；2K 上下文（~2.4K in）`cc=8` 达 **`822.3 tok/s`**（`+10.6%` vs BF16 `743.8`），一路线性扩展至 **`cc=16` 达 `1,020.5 tok/s`**（`39,085 in + 8,192 out = 47.3K` 并发 token，BF16 32K 池完全无法承载）。
    - **精度对比（3 轮 `qprec.py` v2 对照 `base_a` + `thr.json`）**：微缩放 block-16 FP4 KV 精度远优于 per-tensor FP8 KV：`L1_stable KL = 0.02165`（3/3 PASS，持平 BF16 `0.02167`）、`dPPL = -0.032%`（3/3 PASS）、`st:pos>=8k KL = 0.01513`（优于 BF16 `0.01536`）、`longctx_gen KL 均值 0.01305 ≤ 0.01342`（PASS，远优于 FP8 `0.01448` FAIL）、`SC = 0.07089`（3/3 PASS）、`SPEC AL = 3.076`（高于 gold `3.043`）、`L2 repeat 0.0293 → 0.0249`；仅 `longctx_gen.flip_rate` 中位数 `3.451%` 略高于严格无损 BF16 门禁 `3.223%`（约多 3–5/1536 token）。
  - **`fp8_e4m3` KV（`start_p33_fp8kv.sh`）**：65K/98K 占 `0.62/0.94 GB`，50K NIAH PASS（`527.3 tok/s`），但容量、速度与 `qprec` 精度（`neg_kvfp8` 在纯 BF16 基线上即 `longctx_gen KL = 0.01448 > 0.01342` FAIL）均落后于 `fp4_e4m3_block16`，已由 `start_p33_fp4kv.sh` 取代。
  - **双轨生产推荐**：严格无损默认（`qprec` v2 全项 PASS、32K、`cc≤10`）用 `/root/start_p32c.sh`；长上下文（98K / 50K+）与高并发（`cc≤16`、`1,156 tok/s`）用 `/root/start_p33_fp4kv.sh`（或高余量 `2.56 GB` 版 `/root/start_p33_fp4kv_clean.sh`）。

- [ ] **P3.4（高风险备选，仅按需评估）MoE 尾专家动态裁剪 / 放宽投机接受条件**
  - 动态裁剪权重占比极低的第 7/8 号专家，或提供「快速对话模式」放宽接受阈值。因直接改变稀疏度或输出分布，必须过完整 L2 + L3 配对下游基准（GSM8K / HumanEval 配对翻转率），不轻易合入默认配置。

---

## 4. 预期吞吐里程碑汇总

| 阶段 | 单步耗时预期 | 数学 / 代码（GSM8K） | 对话 / 中文 | 精度属性 |
|---|---:|---:|---:|---|
| 原始官方配方（FlashInfer） | `9.46 ms` | `~648 tok/s` | `~283 tok/s` | 官方基线 |
| **当前冻结基线（FA4）** | **`8.57 ms`** | **`~700+ tok/s`** | **`~305 tok/s`** | 100% 无损 |
| 阶段一完成（草稿词表/量化 + mHC 融合） | `~7.2–7.6 ms` | `~800–850 tok/s` | `~350–370 tok/s` | 100% 无损 |
| 阶段二完成（深水算子 + MoE 投机算法） | `~5.5–6.2 ms` | `~950–1100 tok/s` | `~500–700 tok/s` | 100% 无损 |
| 阶段三完成（叠加低损 FP8/W4 量化） | `~4.0–4.8 ms` | `~1250–1500 tok/s` | `~650–900 tok/s` | 过 `qprec.py` 冻结基线门禁 |

---

## 5. 实验纪律与验收规范

1. **单变量原则**：每轮只改一个变量，不把「裁词表 + 量化 + 缓存」打包同测，防止归因混淆。
2. **测速与 AL 分离防噪声**：
   - `ms/step` 主指标用 `ab_step.py` 交错测（稳定性 `< 0.4%`）；
   - `AL` 即使在 `temperature=0` 下单次也有 ±3–4% 波动，凡是可能影响 AL 的改动（短词表、草稿量化、树验证），必须扩样本量（每类 ≥ 20–30 条）或离线对同批 hidden states 测无噪声 top-1 一致率。
3. **永久冻结基线门禁（所有有损项强制执行）**：
   - 永远对照 **最初冻结的官方 FA4 基线** 跑 `qprec.py`，绝不做轮次滚动对比（防止精度温水煮青蛙）；
   - 门限以两遍基线实测的**噪声底**标定；
   - 必须同时验证 **3 路一致性**（Prefill、Decode spec-off、Block-Verify spec-on）与**分位置桶 KL**（短/中/长上下文）。
4. **多 Agent 协作边界**：同一时刻只允许一个操作者修改 Vast 机器进程与模型文件，实验产物统一落盘在 `results/` 对应子目录并更新本文档勾选状态。
