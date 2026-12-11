# B200 MoE 归档 Shape 验收

使用 ops_simu 的 B200 vLLM 0.24 归档确定 shape 和分布，在本机 vLLM 0.32 复跑。范围为 TP1/EP1 的 BF16、静态 per-tensor FP8、Block FP8 和 NVFP4，共 5,022 条。每条保留归档的 token 数、hidden size、intermediate size、专家数、top-k 和分布。时延验收使用本机 B200 的 CUDA Graph GPU event 数据。


## 验收结果

5,022 条配置均取得本机实测和仿真结果。整体 P50/P90 为 **7.34% / 16.90%**。以下为各精度完整本地 MoE 的误差，按 10% / 20% 门槛判断。

| 精度 | 配置数 | P50 | P90 | 结果 |
|---|---:|---:|---:|---|
| BF16 | 1,215 | 9.96% | 18.73% | 通过 |
| 静态 per-tensor FP8 | 1,134 | 8.65% | 17.82% | 通过 |
| Block FP8 | 1,377 | 5.66% | 10.76% | 通过 |
| NVFP4 | 1,296 | 5.84% | 19.61% | 通过 |

NVFP4 的小 token 档（T≤64）为 6.50% / 19.52%，大 token 档为 5.69% / 19.60%。两个 W13 模板的尾块参数来自独立阶段探针。共享 Tensor 与 Graph 系数也通过新几何盲验。[NVFP4 计时口径](b200_nvfp4_routing.md) · [最新精简模型](b200_moe_compact.md)

按统一计时一致性规则，217 条配置完成复测。55 条的 GPU event 和 profiler 时间跨度仍超过差异阈值，评分使用重测 GPU event。NVFP4 的 59 条复测中，GPU event 中位数相对初测的绝对变化中位数为 2.38%。

## 采集和配对

- 归档没有逐 token 路由和随机状态。采集器调用 aiconfigurator 的 balanced 和 power-law logits 生成逻辑，重建实际输入。每条 power-law 配置用五组固定种子，保存五个独立 histogram。B200 vLLM 的 top-k 产生实际路由，monolithic 调用保留入选专家的原分数。NVFP4 每个种子独立捕获 CUDA Graph，按种子等权汇总。
- 同一几何复用一次已转换的权重，权重转换、路由输入生成和 JIT 位于计时之外。计时从已准备的 router logits 开始，到本地加权合并输出结束。记录实际 Graph 上的 W13、W2、量化、激活及合并 kernel。
- 外部 CUDA event 节点在本机 CUPTI 工具链下会影响 profiler 的 Graph 再注入。采集以含计时 event 的 Graph 测量延迟，同时用相同输入、权重和运算序列构造不含计时节点的 Graph 获取 kernel trace。归档批次初测的 GPU event 计时只有在后补 Graph trace 的 case、路由、权重 seed、backend 与 kernel 序列一致时才能复用。
- 对 GPU event 中位数与后补 trace 时间跨度相差超过 max(5 µs, trace 跨度的 20%) 的配置，按相同输入重测。评分统一采用重测的 GPU event 中位数，保留初测值和重测证据。trace 中的单 kernel 时间用于分项诊断。

## 生产路径建模

输入为 case、每组实际 histogram、计时边界和 CUDA kernel 签名。回放把签名解析为物理 tile、cluster、K 步、流水深度和融合方式。W13/W2 的服务时间由实发计算、L2 读写、HBM 权重流量和流水等待估计，量化、routing、激活及 combine 由对应的工作量估计。相邻 kernel 的重叠来自独立探针的 Graph 时间线。

四种精度共用 B200 设备与内存原语。生产服务参数使用独立探针的逐 kernel 时延和 Graph 邻接时间。NVFP4 的 192 行和 64 行 W13 另用满块和尾块配对探针标定。生产回放使用已经观测到的 kernel 签名，结果适用于该签名和计时边界。

Nsight Compute 另采 BF16 和 NVFP4 两个独立 Graph Probe，记录投影 kernel 的 DRAM、L2 sector 和 Tensor 指令。见 [counter 记录](../datasets/raw/b200/production/calibration/services/counters/production_counters.json)。

## 复现

在工程根目录，用包含 PyArrow 的 Python 环境执行下列命令。默认从同级 `ops_simu` 读取原始 Parquet，其他位置通过 `--archive` 指定。逐配置报告写入 `outputs/validation/b200_production_archive.json`。

```bash
python -m experiments.within_device.b200 validate --out-dir outputs/validation
```

本机实测位于 `datasets/raw/b200/production/validation/archive/`，同口径重测位于其同级 `rechecks/`。[当前验收汇总](../reports/b200_moe_compact_summary.json) 记录归档回归、盲验与迁移统计。
