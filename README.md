# MoE-Sim

独立的本地 MoE 微架构仿真工程。输入包括 rank 内逐 expert 的有效行数、存储容量和权重对象。输出包括 W13、SwiGLU、W2 的时间、逻辑与实发工作量以及资源敏感度。CPU 预测加载已固化的 B200 profile。

| 范围 | B200 实测 | 当前状态 |
|---|---:|---|
| 固定 BF16 Grouped GEMM | 48 个留出配置 | P50 10.43%，P90 20.15%，放行指标为 5% / 10% |
| Tensor 指令与 worker 映射 | 7 个 Nsight 样例，3 个 CTA trace | 指令计数和映射全部一致 |
| vLLM 生产路径 | 5,022 条 B200 归档 shape | 四种精度均达到 P50≤10%、P90≤20%，NVFP4 为 5.84% / 19.61% |
| B300 | 冻结 B200 源 profile 加目标规格 | 可计算同机制迁移场景，当前无同边界 B300 实测进行验收 |

详见 [B200 实验说明](docs/b200.md)、[固定模板报告](reports/b200_fixed_validation.json) 、[vLLM 路径报告](reports/b200_vllm_library.json) 和 [归档 shape 验收](docs/b200_archive_replay.md)。

共享 Tensor 服务率、Graph 参数与最新盲验见 [生产参数精简](docs/b200_moe_compact.md)。NVFP4 尾块校准见 [NVFP4 验收](docs/b200_nvfp4_routing.md)。

每 rank 4、6、32 个专家的单卡外推结果见 [B200 小专家数验证](docs/b200_small_experts.md)。

DeepSeek V4 的 MXFP4×MXFP8 本地专家仿真、留出误差与 8 卡 EP 实测见 [B200 DeepSeek V4 MoE 执行路径](docs/b200_deepseek_v4.md)。

## 预测

```bash
python -m pip install -e .
moe-sim predict --workload configs/workloads/bf16_example.json
moe-sim migrate --workload configs/workloads/bf16_example.json \
  --target configs/devices/b300.json
python -m pytest -q
```

输入支持 histogram、逐项 experts 或显式种子的合成分布。每个 expert 可提供 id、rows、capacity 和 weight。schedule 可选 direct 或 static_strided。BF16、FP8、Block FP8 和 NVFP4 都可查询逻辑存储和 scale。通用 predict 入口使用固定 BF16 模板。生产路径用 `replay-production --workload` 接收实际 kernel 签名和 histogram，并直接加载固化的 B200 生产 profile。可用 `--profile` 指定其他生产参数。缺少对应模板会返回 unsupported。

```mermaid
flowchart LR
    H[逐 expert 有效行与权重对象] --> G[W13 和 W2 tile]
    G --> S[CTA 分配与任务队列]
    S --> A[A / B 物理面板]
    A --> L[L2 和 HBM]
    L --> T[TMA 搬入 SMEM 双缓冲]
    T --> M[tcgen05 MMA 累加到 TMEM]
    M --> E[TMEM 读出和写回]
    E --> P[时延、实发工作量、资源敏感度]
```

## 工程目录

```text
configs/{architectures,devices,kernels,workloads}/  设备规格、模板和示例输入
moe_sim/                                          仿真、校准、迁移与 CLI
  profiles/b200/                                  随 Python 包发布的固定 BF16、生产路径和 MXFP4 参数
microbench/{fixed_grouped,library_moe}/             固定模板和实际 vLLM 路径探针
datasets/
  raw/b200/fixed_grouped/                          固定模板、计数器和 SwiGLU 数据
  raw/b200/production/{routes,calibration,validation,diagnostics}/
    routes/deepseek_v4/                            V4 选核记录
    calibration/mxfp4/                            基础原语、计数器和尾块校准
    validation/mxfp4/{deepseek_v4,tail}/            V4 与 EP8 实测、尾块独立盲验
    diagnostics/mxfp4_tail/                       固定签名的尾块对照
  processed/                                      B200、B300 归档 shape 清单
  profiles/b200/references/                        参数复算所用的参考快照
experiments/{within_device,cross_device}/           B200 校准与验收、B200→B300 同模板回放
tests/{unit,geometry,solver,integration,regression}/
reports/                                          验收报告与来源记录
docs/                                             实测范围、计时边界和复现命令
```

固定模板的调度和权重局部性探针实现在 `microbench/fixed_grouped/grouped.cu`。低精度、PDL 和实际选核采集集中在 `microbench/library_moe/`。GEMM 公共原语通过 `import-gemm-profile` 导入。

新增架构将规格放在 `configs/architectures/`，每款设备的规格放在 `configs/devices/`。测量数据和参考快照按设备放在 `datasets/`，可发布的默认参数按设备放在 `moe_sim/profiles/`，并在打包配置中登记。

## 复现

在工程根目录执行。校准需要同级 `gemm-sim` 的 B200 微基准 profile，验收需要 PyArrow 及同级 `ops_simu` 的归档 Parquet。可通过 `--gemm-sim` 和 `--archive` 指定其他位置。

```bash
python -m pip install -e '.[archive,test]'
python -m experiments.within_device.b200 calibrate --out-dir outputs/calibration
python -m experiments.within_device.b200 validate --out-dir outputs/validation
python -m experiments.within_device.b200_mxfp4 reproduce --out-dir outputs/mxfp4
python -m experiments.cross_device.b200_to_b300 --out outputs/b200_to_b300.json
```

验收读取保留的本机 B200 实测数据，可在 CPU 上复算。重新采集固定模板和生产数据的入口见 [B200 实验说明](docs/b200.md) 与 [NVFP4 验收](docs/b200_nvfp4_routing.md)。
