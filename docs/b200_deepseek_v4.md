# B200 DeepSeek V4 MoE 执行路径

本机 vLLM 0.32.0 对 V4-Flash EP64、V4-Pro EP64 和 V4-Flash EP8 都走 `DeepseekV4FP8Config → Mxfp4MoEMethod → TrtLlmMxfp4ExpertsModular`。专家权重为 MXFP4，激活为 MXFP8。权重转换沿用 vLLM 的 TRTLLM SwiGLU interleave、权重重排和 scale interleave。运行时的专家接口为 FlashInfer `trtllm_fp4_block_scale_routed_moe`。两段投影的 trace 都出现了 `MxE2m1MxE4m3` CUDA kernel。

| 模型和部署参数 | 矩阵 H / I | 全局专家 | 本地专家 | 全局 top-k |
|---|---|---:|---:|---:|
| V4-Flash EP64 | 4096 / 2048 | 256 | 4 | 6 |
| V4-Pro EP64 | 7168 / 3072 | 384 | 6 | 6 |
| V4-Flash EP8 | 4096 / 2048 | 256 | 32 | 6 |

此处审计的是 `moe_backend=auto` 和 `allgather_reducescatter`。原生 `deep_gemm_mega_moe` 属于显式 backend，V4 路径要求启用 EP、FP4 专家、`sqrtsoftplus` 和归一化路由权重。FlashInfer 的显式 MoE-EP 后端通过 `passthrough` 接入，在内核内完成 dispatch 和 combine。它们各自需要独立的耗时采集。

## 计时边界

- **单 rank 专家基线**采用合成 MXFP4 权重，覆盖 1、16、64、256、1024、4096 个本地输入 token，以及均衡和偏斜路由。每 token 保留六个全局路由 ID，其中两个命中本地专家，其余四个在远端。单独测 BF16 到 MXFP8 的量化，专家调用从已量化的输入和 top-k 到本地加权输出，包含专家排序、W13、W2 和本地合并。rank 0 和 rank 1 的平移路由检查覆盖专家偏移。
- **真实 EP8 对照**在八张 B200 上运行 V4-Flash 的一层路由专家。使用 vLLM 的 DeepSeek V4 路由函数生成全局 top-k，计时从已取得的 top-k 开始，经本地量化、NCCL all-gather、专家计算和 NCCL reduce-scatter，到路由专家输出结束。输入为每 rank 8 或 128 token。用独立 all-gather 和本地专家部分和校验分布式结果。
- **通信计时**采用 CUDA event 标记 vLLM 的 dispatch 和 combine 调用区间，数值包含各 rank 的等待。CUDA Graph profiler trace 用于确认 NCCL kernel 及投影签名。带通信 event 的 Graph 和端到端计时 Graph 分别采集。

## 单 rank 实测

36 条配置均完成 CUDA Graph 计时。下表是同一张 B200 上以均衡路由获得的本地专家调用中位时延，激活量化独立计时。

| 模型和本地专家数 | 1 token | 64 token | 1024 token |
|---|---:|---:|---:|
| V4-Flash，4 | 22.93 µs | 33.92 µs | 86.56 µs |
| V4-Pro，6 | 28.38 µs | 67.89 µs | 149.54 µs |
| V4-Flash，32 | 22.96 µs | 83.92 µs | 218.51 µs |

三组配置的 rank 0 和 rank 1 平移路由输出均通过校验，将两个局部专家贡献分别计算后相加，输出相对 L2 差异均小于 0.23%。以 64 token 的 Flash EP64 为例，激活量化为 6.96 µs，W13 和 W2 的 profiler 时间分别为 15.87 和 11.07 µs。

## EP8 实测

| 每 rank 输入 token | 完整路径最慢 rank 中位数 | 对应本地专家最慢 rank 中位数 | dispatch 跨 rank 中位数 | combine 跨 rank 中位数 |
|---:|---:|---:|---:|---:|
| 8 | 166.58 µs | 95.23 µs | 47.46 µs | 28.73 µs |
| 128 | 372.54 µs | 260.22 µs | 58.50 µs | 56.82 µs |

两档在全部八个 rank 上的 W13、W2 签名均与同输入的单 rank 探针一致。8-token 档每 rank 本地专家分配为 32 至 64 次，128-token 档则均为 768 次。各列来自不同统计量及计时 Graph，分别描述完整路径、专家计算与 collective 区间。

[逐配置汇总](../reports/b200_deepseek_v4.json)

## 仿真与实测

MXFP4×MXFP8 本地专家模型用独立的 144 条原语校准。校准矩阵尺寸为 3584/1536、5120/2560 和 6144/2816，覆盖 4、6、16、32 个本地专家。7 组 Nsight Compute 对照覆盖 M tile 8、16、32、64、192，14 个投影的实发 Tensor 指令数有 13 个与模型一致。L2 计数器统计全部读 sector，模型字节数描述权重和激活请求，报告保留两者用于诊断。

模型给 MXFP4 权重和 MXFP8 激活分别计算载荷与 32 元素一组的 scale，按 kernel 签名降低 W13/W2 的物理 tile。它复用 SM100 的 L2、HBM 和 TMA 原语，两段投影共享从独立分项耗时标定的资源服务系数。路由准备、输入量化和本地合并分别使用启动项与数据量项。Graph 重叠取自原语时间线。运行参数来自 [固化 MXFP4 profile](../moe_sim/profiles/b200/mxfp4_mxfp8.json)。

| 留出范围 | 样例数 | 本地专家调用 P50 / P90 |
|---|---:|---:|
| V4-Flash EP64，4 专家 | 12 | 11.25% / 20.14% |
| V4-Pro EP64，6 专家 | 12 | 9.70% / 25.94% |
| V4-Flash EP8，32 专家 | 12 | 7.49% / 13.61% |
| **合计** | **36** | **8.74% / 23.47%** |
| 真实 EP8 的匹配单 rank 回放 | 16 | 10.59% / 18.90% |

36 条独立留出样例和 16 条匹配 EP8 样例均通过 P50 < 15%、P90 < 30% 的门槛。输入量化的单独误差为 4.82% / 23.91%。完整 EP 通信耗时使用上节的实测。 [仿真逐配置误差](../reports/b200_mxfp4_validation.json)

### W13 尾块等待

固定 1,024 个输入 token、32 个本地专家和全局 top-k=6，扫每专家 16 到 192 行。以打散顺序为例，24 行时 W13 为 188.19 µs，192 行时为 105.89 µs。两个样例的 kernel 签名、实发 tile 数和 Tensor 指令数一致。独立的 Nsight 对照中，少行样例的 L2 与 HBM 读量更低，但 long scoreboard 等待比例由 56.15% 升至 84.77%。三组独立校准几何都复现了这一方向。

模型给 192 行、2 CTA、3-stage 的融合 W13 增加一个等待项，只用于每个活跃专家发射一个 M tile 的负载。该项按空行数、N tile 数和 K 步数增长，再除以可驻留 cluster 数。72 对同签名的尾块与满块校准给出共享系数 0.00345 µs。原语系数来自 W13 分项时延差，Nsight 数据用于核对发射量、访存和等待方向。

真实 EP8 本地调用的 P50 / P90 从 26.29% / 35.64% 降到 10.59% / 18.90%，W13 分项 P90 从 41.42% 降到 7.23%。两组新几何共 48 条盲验，整体误差为 12.28% / 20.83%。例如每 rank 输入 128 token 的 rank 2，W13 实测 186.27 µs，预测从 109.97 µs 改善到 174.15 µs。 [尾块对照与验收](../reports/b200_mxfp4_tail.json)

## 复现

在工程根目录执行。重新采集需要本机 vLLM 和 FlashInfer，并读取同级 aiconfigurator 保存的官方配置。单卡实验生成合成权重，分布式对照同样只实例化一层专家。

```bash
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 python microbench/library_moe/deepseek_v4.py \
  audit --out outputs/deepseek_v4/audit.json
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 python microbench/library_moe/deepseek_v4.py \
  local --out outputs/deepseek_v4/local.json
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  torchrun --standalone --nproc-per-node=8 microbench/library_moe/deepseek_v4.py \
  ep8 --out outputs/deepseek_v4/ep8
python -m experiments.within_device.b200_deepseek_v4 --out outputs/b200_deepseek_v4.json
```

最后一条命令读取 `datasets/raw/b200/production/validation/mxfp4/deepseek_v4/` 下的实测和 `datasets/raw/b200/production/routes/deepseek_v4/audit.json` 的选核记录。以下命令用保留的校准原语和盲验数据复算发布参数、尾块验收和逐配置误差。

```bash
python -m experiments.within_device.b200_mxfp4 reproduce --out-dir outputs/mxfp4
```

重新采集校准数据时，用上述采集器的 `primitive --geometry-index 0`、`1`、`2` 分别获得三组矩阵。CPU 复算默认读取保留的原语和 Nsight 数据，位于 `datasets/raw/b200/production/calibration/mxfp4/`。

尾块对照使用同一采集器的 `tail --tail-split diagnostic`，校准使用 `tail --tail-split calibration --geometry-index 0`、`1`、`2`，盲验使用 `tail --tail-split holdout --geometry-index 0`、`1`。Nsight 对照使用 `--case flash8 --counter-rows 24 64 192`。在 `datasets/raw/b200/production/` 下，尾块校准、诊断和盲验分别位于 `calibration/mxfp4/tail/`、`diagnostics/mxfp4_tail/` 和 `validation/mxfp4/tail/`。

在线预测仍使用 `moe-sim replay-production`，通过 `--profile moe_sim/profiles/b200/mxfp4_mxfp8.json` 选择本模型。workload 的 `boundary` 使用 `prepared_mxfp8_to_local_combined_tokens`，`case.precision` 使用 `mxfp4_mxfp8`。在 `case` 中提供 `hidden_size`、`inter_size`、`num_tokens`、本地 `num_experts`、`global_num_experts`、`expert_offset` 和全局 `topk`。每组本地 `histograms` 对应同口径的 `kernel_names`。返回的 `time_us` 为本地专家调用，`input_quantization_us` 单独给出。
