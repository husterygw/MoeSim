# MoE-Sim

MoE-Sim 在 CPU 上预测单个 GPU rank 执行专家计算的耗时，输出 GPU 时间（µs）、各阶段工作量和资源诊断。校准和验证以 B200 上的 CUDA Graph 为准。生产回放需要提供实际选择的内核和各专家收到的行数。跨卡分发、All-to-All、跨卡归并及其与计算的重叠在模型范围之外。

## 开始使用

在工程根目录使用 Python 3.10 或更高版本。普通预测只需安装 NumPy，所有校准参数已经固化。

```bash
python -m pip install -e '.[test]'
moe-sim resource export-plan --workload configs/workloads/bf16_residency.json --out outputs/plan.json
moe-sim resource predict --plan outputs/plan.json --sensitivity --out outputs/fixed.json
moe-sim resource replay-production --workload configs/workloads/bf16_observed.json --out outputs/worker.json
moe-sim resource replay-production --workload configs/workloads/low_precision/fp8.json --out outputs/fp8.json
moe-sim resource migrate --workload configs/workloads/low_precision/nvfp4.json \
  --target configs/devices/b300_148.json --sensitivity --out outputs/target.json
```

省略 `--out` 可直接查看 JSON。预测和生产回放支持 `--trace outputs/events.jsonl`。固定模板的 trace 记录事件，低精度记录阶段或波次。默认运行 Python 参考解。需要批量运行时可以编译[可选 C++ 后端](docs/fast.md)，再指定 `--solver resource_fast`。

| 输入 | 计算范围 | 选择方式 |
|---|---|---|
| [固定 BF16](configs/workloads/bf16_residency.json) | 已分配的专家行 → W13 → SwiGLU → W2，输出尚未合并 | 先导出计划，默认启用事务与跨调用驻留。单投影可指定 `--boundary prepared_w13` 或 `prepared_w2` |
| [生产 BF16](configs/workloads/bf16_observed.json) | 已准备的路由 logits 到合并后的 token | 按观测签名重放持久化 worker |
| [FP8、Block FP8、NVFP4](configs/workloads/low_precision/) | 已准备的 logits 和 BF16 激活到合并后的 token，含路径内量化 | 自动选择 FP8 / NVFP4 的分块服务模型或 Block FP8 的流水模型 |
| [MXFP4 × MXFP8](configs/workloads/low_precision/mxfp4_mxfp8.json) | 已量化的 MXFP8 输入到本地合并输出 | 流水模型。输入量化在计时边界外 |

[建模原理与参数](docs/model.md)说明如何从专家行数得到资源需求。使用 [B300、DV100P 和 DV105 规格](docs/ported.md)时，迁移结果以相同内核机制为前提。目标机精度尚未验证。

## 离线验证

```bash
python -m pytest -q
python -m experiments.within_device.calibrate --out outputs/profiles
moe-sim resource validate --jobs 8 --out outputs/validation.json
python -m experiments.within_device.auxiliary_validation --jobs 8 --out outputs/auxiliary.json
python -m experiments.within_device.residency_validation --jobs 8 --out outputs/residency
```

校准命令从已有测量重建 7 组参数与签名，逐项核对固化值，输出写入指定目录。日常预测直接读取包内参数。验证命令核对 [5,535 条 B200 基准预测](reports/ported/manifest.json)，另列 240 条独立留出。辅助阶段报告按精度、专家数和内核签名统计 5,703 条低精度请求，并检查干预方向。最后一条命令单独检查 BF16 缓存与调度干预，耗时较长。

| [本地实测汇总](reports/fast/parity.json) | 请求数 | P50 | P90 |
|---|---:|---:|---:|
| 固定 BF16 投影 | 48 | 4.28% | 12.38% |
| 生产 BF16 | 24 | 2.31% | 4.06% |
| FP8 | 1,518 | 6.02% | 14.33% |
| Block FP8 | 1,581 | 5.48% | 11.06% |
| NVFP4 | 1,964 | 5.80% | 14.40% |
| MXFP4×MXFP8 | 400 | 6.69% | 15.81% |

表中合并了不同用途的样本。生产数据来自本地 vLLM 0.32 路径，包含按 ops_simu 形状重测的数据。没有把归档版本的时延当作本地测量。**固定 BF16 投影 P90 超过 10% 门槛**。资源敏感度用于定位待验证的瓶颈。

### 辅助阶段独立验证

下表为两组未进入校准的矩阵几何，在 B200 使用本地 vLLM 0.32 另测 240 个 CUDA Graph 请求。参数范围统计全部 5,703 条低精度请求，包含 17 项共享存储参数。

| 精度 | 新样本 | P50 | P90 | 单次参数数 |
|---|---:|---:|---:|---:|
| FP8 | 64 | 3.25% | 11.86% | 30–31 |
| Block FP8 | 64 | 3.97% | 11.70% | 31–33 |
| NVFP4 | 64 | 5.02% | 11.34% | 30–33 |
| MXFP4×MXFP8 | 48 | 4.50% | 14.79% | 26–28 |

[辅助阶段报告](reports/auxiliary/validation.json)给出了逐组误差、各阶段的绝对误差和干预结果。[建模说明](docs/model.md#适用限制)列出未达到的验收项。

## 目录

| 位置 | 用途 |
|---|---|
| `configs/workloads`、`configs/devices` | 输入样例与硬件快照 |
| `moe_sim/workload`、`kernel`、`ir`、`geometry`、`lowering` | 工作负载、签名识别、执行计划与资源需求 |
| `moe_sim/microarch`、`resources`、`scheduler`、`engine` | 缓存、共享带宽、任务调度与时间求解 |
| `moe_sim/profiles`、`calibration`、`migration` | 固定参数、离线校准与硬件映射 |
| `moe_sim/diagnostics`、`analysis`、`fast` | 预测入口、误差统计与可选加速 |
| `microbench/primitives`、`fixed_grouped`、`library_moe` | CUDA 原语、固定模板和生产采集 |
| `experiments/within_device`、`cross_device` | 本机校准验证与跨芯片外推 |
| `datasets`、`reports`、`tests` | 原始证据与划分、验证报告、回归测试 |

[固化配置](moe_sim/profiles/)仅支持 B200 校准的 SM100 机制。`hopper` 和 `ampere` 预留给各自的实测参数与签名，当前不能用于预测。
