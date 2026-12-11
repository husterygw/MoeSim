# B200 NVFP4 MoE 生产验收

以 B200 上的 vLLM 0.32 自动选择的 FlashInfer TRTLLM 为执行依据。计时从准备好的 router logits 开始，到加权合并后的 token 输出结束。NVFP4 每个固定路由种子各捕获一张 CUDA Graph，按种子等权汇总 CUDA event 样本。归档由 `ops_simu` 提供 shape 和分布，耗时来自本地重新采集。

| 验证范围 | 样例数 | P50 | P90 |
|---|---:|---:|---:|
| NVFP4 归档全量 | 1,296 | **5.84%** | **19.61%** |
| 新矩阵尺寸命中宽 M W13 的完整 MoE | 80 | **4.75%** | **10.35%** |
| 新矩阵尺寸宽 M W13 分项 | 80 | 3.01% | 12.15% |
| 新矩阵尺寸 M64 W13 分项 | 32 | 8.90% | 26.25% |

留出的宽 M 盲验使用 `(H,I)=(6144,6656)` 和 `(6656,5120)`。实际命中目标模板的 80 条配置中，E≤64 有 44 条，E>64 有 36 条。完整 MoE 和 W13 分项各自按对应计时边界评分。

## 为什么调整 Graph 计时口径

三组原有均匀/幂律配对加上两组新几何的配对，均核对了 FlashInfer 通过 `routing_replay_out` 写回的实际 top-k ID，以及原生路由的有效行、token 重排和 CTA 到专家映射。固定实际输入，打乱 token、交换 expert 与其权重、改用预计算路由时，匹配 W13/W2 kernel 和输出的对照没有重现几倍的 W13 变化。

在 H=4608、I=3584、E=64、top-k=1、T=16384 的幂律配对中，单调用 Graph 的 W13 为 2,571.0 µs，同一张 Graph 内重复相同路由约 2,570 µs，将五种不同路由放进一张 Graph 时首个 W13 为 624.6 µs。保留各调用输出和关闭 PDL 后，该组合仍分别为 652.7 µs 和 622.0 µs。均匀路由的单调用和重复调用均约 2,280 µs。单调用 Graph 的 logits 缓冲区可以在 replay 前更新，首个幂律种子的 W13 仍处于约 2.7 ms 的量级。这个差异由实测 Graph 组合复现，具体硬件等待点仍未辨识。

归档时延以无诊断写入的 GPU event 计分。分项取相同 payload 的 CUPTI trace。NVFP4 有 59 条超过两种计时的差异阈值，已逐条同口径重测，其中 50 条仍有 trace 与 event 的差异。初测和复测 GPU event 的绝对相对变化中位数为 2.38%，最大为 10.99%。验收采用重测 GPU event，分项保留用于定位误差。

## 模型如何估计 W13

- **192 行、3-stage、2 CTA 的 NVFP4 W13。** 保留满块的 Tensor、L2、HBM 和流水线需求，给驻留 cluster 每轮服务增加 9.75 µs 的下界。短 K 的正交对照表明，尾块额外耗时随 K 步增加，到约 17 个 K tile 后趋于饱和。尾块项按每个 N 条带中的空行数和每轮可驻留的 cluster 数计算，再扣去可与正常流水线重叠的部分。
- **64 行、4-stage、2 CTA 的 NVFP4 W13。** 计数器在等实发 tile 对照中显示，即使有效行减少，仍要为物理 gather 槽位计入激活流量。用满块测量标定正常服务，用相同实发 tile 的尾块对照标定按 K 步增长的额外开销。这个修正匹配观测到的 unroll-2 签名。
- 校准输入来自 216 条独立短 K 和 M64 配置以及此前的满块实验。补采的 16 个 Nsight 对照中，实发 Tensor 指令与计数器全部一致。另用独立尺寸做分项复验，80 条宽 W13 为 3.01% / 12.15%，32 条 M64 W13 为 8.90% / 26.25%。M64 分项仍是剩余长尾来源。生产验收门槛应用于完整 MoE 调用。

推理框架继续提供每个路由的 expert histogram 和实际 kernel 签名，模型用目标设备的 SM 数推导驻留 cluster 数。正常回放读取已固化的参数。上述精度是在 B200 实测获得的。

## 复现

全量归档和校准命令见 [复现入口](../README.md#复现)。在工程根目录可单独复验 NVFP4 独立几何。

```bash
raw=datasets/raw/b200/production/validation/nvfp4
profile=moe_sim/profiles/b200/production_vllm032.json
previous=datasets/profiles/b200/references/nvfp4_full_tile.json

moe-sim validate-wide-nvfp4 --suite routing_reserve \
  --raw "$raw"/routing_reserve_*.jsonl \
  --base "$previous" --profile "$profile" --out outputs/nvfp4_wide_validation.json

moe-sim validate-nvfp4-tiles --raw "$raw"/short_heldout_*.jsonl \
  --profile "$profile" --out outputs/nvfp4_stage_validation.json
```

本地采集用 `microbench/library_moe/archive_run.py --precision nvfp4 --per-route-graph`，指定归档或独立 suite 和原 `aiconfigurator/collector/helper.py`。原生路由及 Graph 干预用 `microbench/library_moe/nvfp4_routing_probe.py`，对应输入和结果在 `datasets/raw/b200/production/diagnostics/nvfp4_routing/`。Nsight 计数器用 `microbench/library_moe/nvfp4_counter.py` 的 `--service-suite` 或 `--short-suite` 采集。

[归档验收汇总](../reports/b200_moe_compact_summary.json) · [80 条宽 M 盲验](../reports/b200_nvfp4_wide_validation.json) · [独立分项盲验](../reports/b200_nvfp4_stage_validation.json) · [固化的生产参数](../moe_sim/profiles/b200/production_vllm032.json)
