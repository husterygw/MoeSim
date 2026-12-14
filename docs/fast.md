# 可选的 CPU 加速求解器

`resource_fast` 缩短运行仿真所需的 CPU 时间。输入仍是固定计划或实测的生产内核序列、逐专家行数和硬件 profile。输出的 `time_us` 是预测的 GPU 时间。默认求解器为 `resource_ref`，加速模式新增校准参数 0 个。

## 编译和调用

在工程根目录使用同一个 Python 环境。Linux 下编译需要 C++17 编译器、Python 开发头文件和 pybind11。无需 GPU、CUDA 或微基准工程。先安装依赖并单独编译一次。

```bash
python -m pip install -e '.[fast]'
python -m moe_sim.fast.build
```

扩展生成在 `moe_sim/fast/`，按当前 Python ABI 命名。切换 Python 或修改 C++ 源文件后请重新编译，在新进程中加载。可以用 `CXX` 指定编译器。以下示例依次运行固定 BF16、生产 BF16、低精度和跨芯片迁移。

```bash
python -m moe_sim.cli resource export-plan \
  --workload configs/workloads/bf16_residency.json --out outputs/plan.json
python -m moe_sim.cli resource predict --plan outputs/plan.json \
  --solver resource_fast \
  --out outputs/fixed.json
python -m moe_sim.cli resource replay-production \
  --workload configs/workloads/bf16_observed.json --solver resource_fast \
  --out outputs/worker.json
python -m moe_sim.cli resource replay-production \
  --workload configs/workloads/low_precision/fp8.json \
  --solver resource_fast \
  --out outputs/tiles.json
python -m moe_sim.cli resource migrate \
  --workload configs/workloads/low_precision/nvfp4.json \
  --target configs/devices/dv100p.json --sensitivity --solver resource_fast \
  --out outputs/target.json
```

指定加速时，`requested_solver` 记录请求，`solver` 记录实际执行者。扩展缺失、无法加载、接口不匹配、请求 `--trace` 或选择未经加速后端验证的 profile 时，自动改用 Python 并写入 `fallback_reason`。生产签名不匹配、非法计划、目标芯片缺少精度支持仍由原来的检查处理。求解器内部的流量守恒错误会直接报错。

## 两个求解器如何保持一致

- Python 保留计划生成、资源合法性、Graph 编排、目标映射及敏感度分析。加速模块在私有命名空间内绑定冻结函数的依赖，不修改全局函数和冻结文件。参考实现改变时需重新核对绑定与下述回归。
- 固定 BF16 和生产 worker 共享 C++ 事件队列。相同时刻先完成 HBM，再完成 L2，随后按插入顺序处理事件。每个 worker 持有有限的流水槽，只有 MMA 释放后才能复用。链路每次到达、完成时按当前并发度重算剩余服务。
- 缓存保留面板物理身份、未完成填充的依赖、LRU 顺序和脏回写。固定 Graph 仅在整个周期前后有序条目、大小和脏状态完全相等时复用结果。SwiGLU 产出的 W2 输入参与下一次读。固定 BF16 默认启用事务与跨调用驻留。
- 低精度共用波次与 Graph 求解流程。只跨请求缓存不可变内核描述和硬件曲线插值，键包括曲线内容和并发度。每条路由重新统计有效专家、行数、M 块和尾块，保留专家顺序、分裂 K 的最后一轮、量化和 Graph 交接。每组波次按 K 步逐槽求解。没有 shape 到时延的查表。
- 迁移的 compact 输出复用启动时已校验的源 profile，跳过中间结果中不会导出的摘要。外部迁移结果保留源和目标指纹。目标性能仍属于同机制条件预测。

## 验证与测速

```bash
python -m pytest -q
python -m experiments.cross_device.fast_check --jobs 40 --out reports/fast/parity.json
python -m experiments.within_device.fast_bench --repeat 3 --out reports/fast/bench.json
```

后两个命令需要编译好的扩展和本地数据。验证先校验冻结输入和预测文件的哈希，再逐字段比较 Python 归档和本次计算。5,535 条 B200 结果同时检查自迁移。5,463 条低精度请求额外比较完整路由输出。B300 两种规格各 5,535 条、DV100P 和 DV105 各 5,135 条支持结果，包含压力场景、资源敏感度、瓶颈、流量和指令数，全部与参考解相等。另有两组各 400 条 MXFP4 请求保留相同的不支持原因。

[一致性报告](../reports/fast/parity.json)中的 B200 误差使用工程已有实测，与参考解一致。汇总包含不同数据划分，不能作为新增独立盲验。新增的 240 条 B200 样本单列于[辅助验证](../reports/auxiliary/validation.json)，目标芯片实测精度尚未验证。

[计时报告](../reports/fast/bench.json)记录 Intel Xeon 6960P、Python 3.13.18 同进程单线程的三轮交替批量耗时。每组预热一次，表中为各自批次中位数。计时调用源端 compact 预测，包含执行计划生成、Python 与 C++ 数据交换、求解和汇总。读取数据、启动进程、编译、完整 trace 和跨芯片多轮敏感度不计入加速比。

| 路径 | 请求数 | Python 毫秒 | 加速后毫秒 | 倍数 |
|---|---:|---:|---:|---:|
| 固定 BF16 | 8 | 2526.98 | 157.93 | 16.00 |
| 生产 BF16 | 3 | 2083.16 | 154.87 | 13.45 |
| FP8 | 1518 | 1610.01 | 853.79 | 1.89 |
| Block FP8 | 1581 | 1777.28 | 890.05 | 2.00 |
| NVFP4 | 1964 | 1968.45 | 1062.50 | 1.85 |
| MXFP4×MXFP8 | 400 | 116.48 | 56.48 | 2.06 |

BF16 为抽样测速，固定组覆盖冷热、轮换权重、直接和常驻调度，生产组包含单路由与多路由。样本 ID 见计时报告。低精度使用全部请求。内部逐事件验证另取两组首个投影，固定 BF16 的 53,856 条和生产 BF16 的 174,080 条时间线记录逐项相同。单测额外覆盖跨调用驻留、共享权重、脏逐出和低精度时间线。

本机加载加速后端约 4.5 毫秒。两套求解器共用进程，生成 trace 前进程峰值约 198 MiB，含已加载数据。报告也给出各路径首样本的模块自耗时。单次命令行调用还要支付解释器、导入和 JSON 读写开销，短任务的实际收益可能更小。
