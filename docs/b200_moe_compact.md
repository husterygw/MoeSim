# B200 MoE 生产参数精简

生产 profile 以各精度的共享设备 Tensor 速率计算 W13、W2 的实发计算下界。移除了 27 个逐投影 Tensor 乘数的存储位置，其中 26 个原先带有非 1 修正。Graph 的独立非零时间系数由 9 个减为 7 个。保留已有的 L2、HBM、普通流水线与 NVFP4 尾块服务，硬件参数组成和输入 workload 保持兼容。旧 profile 仍可回放。

| 精度 | 全量回归条数 | 原全量 P50 / P90 | 新全量 P50 / P90 | 新独立盲验 P50 / P90 |
|---|---:|---:|---:|---:|
| BF16 | 1,215 | 9.75% / 17.89% | **9.96% / 18.73%** | 6.81% / 13.50% |
| 静态 FP8 | 1,134 | 8.33% / 16.29% | **8.65% / 17.82%** | 7.26% / 16.42% |
| Block FP8 | 1,377 | 5.66% / 10.77% | **5.66% / 10.76%** | 3.98% / 8.81% |
| NVFP4 | 1,296 | 5.73% / 19.32% | **5.84% / 19.61%** | 5.64% / 17.01% |

全量与盲验均使用本地 vLLM 0.32 的 B200 CUDA Graph 实测。最终候选冻结后，才读取独立保留几何 `(2816,1280)、(4096,2688)、(6144,4608)` 的耗时。四种精度各 60 条，其中小 token 为 24 条，大 token 为 36 条。旧的 80 条 NVFP4 宽 M 独立数据另作回归，结果为 4.75% / 10.35%。5,022 条归档 shape 只用于回归计分。

## 共享硬件速率与 Graph 重叠

- **Tensor 时间下界**由实发 tile FLOPs 除以参与执行的 SM 所提供的名义速率。BF16 沿用独立 B200 MMA 探针的证据。本轮复测 FP8 的 2 CTA MMA，以 128 与 512 个 K 步的差分消除启动成本，观察到 N=32、64、128 时的总速率分别为 0.445、0.897、3.518 PFLOP/s。名义速率用于算计算下界，测得的各宽度服务速率包含指令形状及等待影响。最终阶段时间仍由计算、访存和流水线需求共同约束。Block FP8 与 NVFP4 继续使用各自精度的名义资源速率和现有的独立访存/尾块证据。
- **Graph 重叠**用实际生产调用切换 PDL 对照。150 条对照中有 148 条在两种开关下匹配输出、阶段序列与 W13/W2 kernel 签名。匹配样例中，`routing→W13`、`routing→routing`、`W13→W2` 的 PDL 实测前移量归一化中位数分别为 7.22%、6.44%、4.84%。三条边共用一个独立校准的 6.34% 系数，乘以相邻两阶段中较短的时延。其他阶段按照各自实测的依赖服务计时。
- 首轮用固定的绝对前移时间替代多个依赖系数。该方案的 FP8 新盲验 P90 为 21.03%，NVFP4 全量回归 P90 为 21.78%。小 token 的短 kernel 被扣掉过多时间，大尺寸的部分重叠又被低估。补采 T=1、4、16、64、8192 的对照后，采用三条依赖共享比例的方案。保留几何和全量回归均达到 P50≤10%、P90≤20%。

## 同模板迁移检查

B300 配置与 B200 的 SM 数、L2 容量和名义 Tensor 速率相同，HBM 名义带宽由 7.70 提高至 7.75 TB/s。保持 kernel 签名、TMA 服务及 Graph 依赖规则，按目标 HBM 名义带宽缩放 HBM 服务曲线。对 5,022 条相同 workload，按精度统计的时延中位变化为：BF16 降 0.63%，静态 FP8 降 0.58%，Block FP8 降 0.13%，NVFP4 降 0.11%。这些结果是同模板的条件预测，B300 实测验收尚待同口径数据。

```bash
moe-sim replay-production --workload workload.json --target configs/devices/b300.json
python -m experiments.cross_device.b200_to_b300 --out outputs/b200_to_b300.json
```

## 复验

全量复验入口见 [B200 MoE 归档 Shape 验收](b200_archive_replay.md)。单独复验保留几何可运行以下命令。

```bash
moe-sim validate-compact-production --suite compact_reserve \
  --raw datasets/raw/b200/production/validation/blind/compact_reserve_*.jsonl \
  --profile moe_sim/profiles/b200/production_vllm032.json \
  --out outputs/moe_compact_reserve.json
```

PDL 配对数据位于 `datasets/raw/b200/production/calibration/compact/`，精简前的生产参数位于 [校准参考 profile](../datasets/profiles/b200/references/pre_compact_production.json)。[汇总](../reports/b200_moe_compact_summary.json) 中的 `compact_heldout_*` 哈希对应首轮对照数据，最终验收使用 `compact_reserve_*`。

[精简前后汇总与证据哈希](../reports/b200_moe_compact_summary.json) · [保留几何逐配置结果](../reports/b200_moe_compact_blind.json) · [默认生产参数](../moe_sim/profiles/b200/production_vllm032.json)
