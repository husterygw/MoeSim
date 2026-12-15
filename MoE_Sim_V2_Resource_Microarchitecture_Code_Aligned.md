# MoE-Sim V2 — 资源化微架构仿真系统：源码对齐版

> Microbenchmark-driven, expert-aware, resource-based local MoE simulation

<div class="meta-strip"><span>V2 · 实现说明与后续演进</span>　<span>2026-12-15</span>　<span>单 GPU rank · 本地专家计算</span></div>

**依据与口径**：本版以 `MoeSim(1).rar` 的实际源码、固化 profile、原始数据清单、验证报告和 README 为准，取代原《MoE-Sim V2：资源化微架构仿真升级方案》中的未来式实现描述。包版本仍为 `0.1.0`；V2 是本文的建模版本，不是 Python 包的发布版本。路径均以 `MoeSim/` 为根。未修改用户上传源码、未在 GPU 上重新采样；文中 GPU 实测及精度均为归档证据。本次另作 CPU 回归，并在第 4 章记录原始 CRLF 字节问题及临时 LF 副本结果。

**核心结论**：新版已不再是 V1.2 的 stage-service 升级提案。固定 BF16 与受限生产 BF16 已使用动态共享 L2/HBM 的事件 ring；固定 BF16 默认包含事务放大、in-flight fill、dirty cache、跨调用驻留。四种低精度生产预测已经切换到受真实签名约束的 grouped work + 压缩波次 + K-step slot 求解，辅助 kernel 由工作量及服务上界估计。两者并非完全同粒度的通用资源引擎：BF16 是逐任务事件路径，低精度仍含聚合、复合服务和 Graph 交接校准；后者不能输出真实逐 CTA cache 轨迹。C++ Fast Backend 已有独立一致性验证，跨芯片已支持条件重算，但目标真机精度尚未验证。

**阅读导引**：第 1 章说明真实范围和架构；第 2 章说明实际输入/IR/profile/API；第 3 章逐一推导 BF16、低精度、辅助与 Fast Solver；第 4 章整理采集、验证和限制；第 5 章说明目标设备映射与统一工程建议。文中“已实现”仅指本归档，“建议”不等于已通过验收。所有手算时序明确标为人工示例。

# 1. 研究定位、实现现状与总体架构

## 1.1 当前版本相对原升级方案的变化

| 原 V2 设想 | 本次源码真实位置 | 当前结论 |
|---|---|---|
| `core_v2/`、`lowering_v2/`、`resources_v2/`、`engine_v2/` | `ir/`、`lowering/`、`resources/`、`engine/` | 已落地为实际包目录，旧文目录名不再成立 |
| 固定 BF16 先兼容 M3，再 native | `engine/ring.py::execute`、`resources/Link`、`engine/residency.py::sequence` | 已支持动态 FIFO、跨调用 LRU 与事务；当前 CLI 不再提供旧 m0/m2/m3 |
| 一条生产 BF16 native | `lowering/production.py::production`、`engine/__init__.py::replay` | 仅经过签名与布局验证的 TRTLLM BF16 代理，persistent 一个 worker/SM、六槽 |
| FP8、Block FP8、NVFP4、MXFP4 后续实现 | `engine/precision.py`、`engine/flow.py`、`engine/tiles.py`、`lowering/precision.py` | 已实现低精度共用波次与分块服务；不是 BF16 事件 ring 的完全等价实例 |
| 独立 auxiliary / Graph DAG | `lowering/auxiliary.py`、`engine/auxiliary.py`、`tiles.schedule` | 已实现工作量驱动的阶段模型与相邻重叠近似；无任意多 kernel 共享资源图 |
| Fast Solver | `fast/` 的 Python/C++ | 已有可选 pybind11 C++17 加速及自动回退；没有新增校准值 |
| 跨设备重求解 | `migration/resources.py`、`migration/ported.py` | 同机制条件预测，检查部分目标资源/精度，提供敏感度；尚无目标 GPU 验证 |

不要继续按原计划重新建设一套 V2。应优先复用已经完成的 BF16 event ring、真实低精度签名和辅助阶段证据，后续完善通用化契约、低精度逐任务资源化与目标验证。

## 1.2 数学模型、计时边界与支持矩阵

MoE 的主要输入是 rank-local 专家实际接收的行数 $m_e$、隐藏维度 H、中间维度 I、权重身份、精度、真实 kernel 序列（生产场景）。局部 assignment 数 $A=\sum_e m_e$；EP、TP 只是分布信息，不能用全局 token 数再次平分已知局部 histogram。全局 top-k 与本地专家 ID/offset 应保留，特别是 MXFP4。

本地专家计算：W13 将 $(m_e,H)$ 投影至 $(m_e,2I)$，SwiGLU 将其变为 $(m_e,I)$，W2 输出 $(m_e,H)$；实际生产路径可能融合激活/量化/输出。模型不包含跨卡分发、All-to-All、跨卡归并及通信与计算重叠，不等于完整 MoE layer 或模型推理时间。

| 入口 / boundary | 源码支持 | 不计入 |
|---|---|---|
| 固定 `prepared_local_experts_to_uncombined_rows` | BF16 pointer_array，W13→SwiGLU→W2 | 路由、合并、网络 |
| `prepared_w13` / `prepared_w2` | 独立 BF16 投影；允许单独 stage shape | 另一投影、激活、通信 |
| 生产 `prepared_router_logits_to_combined_tokens` | 观测签名，BF16 或已支持低精度；路由、准备、量化（依模板）、本地合并 | 上游 logits 计算、EP 通信 |
| MX `prepared_mxfp8_to_local_combined_tokens` | 已量化输入，本地 histogram 和 kernel 序列 | 输入量化单列在边界外；全局归并 |

`Workload.parse`、`lowering.precision.normalize`、`lowering.demand.check_local_workload` 和 `kernel.production` 分别执行格式与签名约束。未验证签名不应替换成近似 kernel 仍声称等价。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="真实的两类在线求解路径" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>真实的两类在线求解路径</title><defs><marker id="moe1a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">真实的两类在线求解路径</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">固定 BF16 workload</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">专家行、weight ID、cache、调度</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">生产 trace workload</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">case + histograms + kernel_names</text><rect x="24.0" y="149" width="449.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="248.5" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">固定/生产 BF16 lowering</text><text x="248.5" y="192" text-anchor="middle" font-size="12" fill="#43586a">Plan + Geometry + Template</text><rect x="487.0" y="149" width="449.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="711.5" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">低精度 production lowering</text><text x="711.5" y="192" text-anchor="middle" font-size="12" fill="#43586a">signature + layout + work + waves</text><path d="M248.5 117 V133 H248.5 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe1a)"/><path d="M711.5 117 V133 H711.5 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe1a)"/><rect x="24.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="248.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">BF16 event ring</text><text x="248.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">动态 L2/HBM FIFO、slot、cache</text><rect x="487.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="711.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">低精度 flow / tiles</text><text x="711.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">分块服务、K-step credit、尾波</text><path d="M248.5 217 V233 H248.5 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe1a)"/><path d="M711.5 217 V233 H711.5 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe1a)"/><rect x="24.0" y="349" width="449.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="248.5" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">BF16 序列/生产回放</text><text x="248.5" y="392" text-anchor="middle" font-size="12" fill="#43586a">SwiGLU、routing、combine</text><rect x="487.0" y="349" width="449.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="711.5" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Graph 阶段编排</text><text x="711.5" y="392" text-anchor="middle" font-size="12" fill="#43586a">auxiliary service + overlap</text><path d="M248.5 317 V333 H248.5 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe1a)"/><path d="M711.5 317 V333 H711.5 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe1a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">time_us / stages / resources / trace</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">resource_ref 或可选 resource_fast</text><path d="M248.5 417 V433 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 417 V433 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe1a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">两个分支共享部分 profile 与工作量语义，尚非任意算子共享的通用事件引擎。</text></svg>
<figcaption>图 1　真实的两类在线求解路径</figcaption>
</figure>

## 1.3 技术研究定位（保留原文脉络）

Roofline 提供计算/访存上限；Accel-Sim、Habitat、NeuSight、TileSight 等为通用预测对照；MegaBlocks、ScatterMoE、DA-MoE、SonicMoE、MonoMoE 与 DeepGEMM/CUTLASS/FlashInfer 适合作为不规则专家执行、grouped GEMM 与低精度融合的研究背景。以上沿用原设计的检索线索，未重新查新或核对专利权利要求。

本工程的研究问题不是提出一种新的 grouped GEMM 算法，而是能否由真实专家分布、可观测 kernel 几何与共享资源机制预测不同分布、缓存状态及硬件失配的延迟。当前最有价值的机制有：物理 weight bank/activation identity；并发 service 重算；有效与实发工作量区分；低精度尾块与 scale 路径；在源设备外推时重算目标资源和合法性。这些是可验证的技术方向，不是已经证明的专利新颖性。精度、干预方向和资源建模粒度应分别验收。

# 2. 实际工程结构、输入与执行契约

## 2.1 代码组织与依赖方向

| 实际目录 | 主要职责 | 不负责 |
|---|---|---|
| `workload/`、`geometry/` | 本地专家、精度、物理权重身份、tile 与 valid/issued 计数 | 动态带宽、完成时间 |
| `kernel/`、`lowering/` | 固定模板、观测生产签名、packing、投影与辅助工作量 | 运行时 cache 生命周期 |
| `ir/` | BF16 不可变 Plan、Execution、EventSpec 模板、导出及 hash | 通用任意 op DAG（未实现） |
| `resources/`、`microarch/` | profile、Placement、Link、Cache/Residency、Transactions、原有曲线 | 生产选核预测 |
| `engine/` | ring、residency、precision/flow/tiles、auxiliary | 网络、服务级 scheduler |
| `fast/` | C++ ring/wave/cache 及 Python 绑定 | 重新拟合时间 |
| `migration/`、`diagnostics/` | 目标合法性和条件映射、CLI、敏感度 | 目标实机真实性保证 |
| `experiments/within_device`、`cross_device` | 离线校准、实测回放、目标情景、独立验证 | 在线重新训练 |
| `datasets/`、`reports/`、`tests/` | raw、split、manifest、冻结预测、验证与回归 | 不能从文件存在推断所有机制已达标 |

在线路径由 `cli.main → diagnostics.dispatch → fixed/restore 或 production/precision.lower → engine → result` 构成。固定与生产共享部分类型，但低精度计划由 `engine.precision.lower` 单独生成。当前实现不是把所有算法统一转成同一个 `ResourceDemand`/`AccessDemand` 后再执行；这正是未来统一的接口工作。

## 2.2 BF16 Plan 的实际字段和导出

以下字段摘录自 `moe_sim/ir/__init__.py` 与 `ir/execution.py`（简化展示，非新增类）：

```python
@dataclass(frozen=True)
class EventSpec:
    name: str
    scope: str
    unit: str
    after: tuple[str, ...] = ()

@dataclass(frozen=True)
class Plan:
    workload: Workload
    template: Template
    projections: tuple[Geometry, ...]
    boundary: str
    order: str = "expert"
    mapping: str = "lookup"
    symbols: tuple[str, ...] = ()
    execution: Execution | None = None
```

`EventSpec` 的 RING 定义 admission、visit、copy_a、copy_b、ready、mma、readout、store、retire 的概念依赖。真实求解 `ring.execute` 按 tile/K-step 运行状态机动态生成事件；`copy_a`/`copy_b` 在模板中分列，而实际 ring 可合并到同一 `Packet`。导出不会将数百万个事件全部展开。`Plan.export()` 包含 schema_version=2、workload/template、projections、events、capacity、access、task_hash、workload_hash 和 plan_hash，内部单位 µs。`restore()` 依据原 workload 重建并比较 digest；修改 geometry、units、event 描述或哈希都不会被默默接受。

`Execution` 是 Graph 调用协议而非硬件资源类型：`warmup_cycles`、`repeats`、`weight_sequence`、`reuse_activation`。cycle 必须完整；cold 要求一次 post-eviction 调用且无 warmup。可显式传入 `order=expert/interleaved`、`mapping=lookup/indexed`，interleaved 需要 indexed。固定模板要求 BF16、pointer_array、N/K 对齐至 8 的倍数；`workers` 仅用于 static_strided。

## 2.3 固定几何与生产签名

`kernel.fixed_template` 的固定模板为 BM128、BN64、BK64、2 stages、cluster=(1,1,1)、instruction_k=16。`geometry.lower` 按 expert/M/N 生成 tile，空专家不生成；$Q=q_n\sum_e q_{m,e}$，其中 $q_n=\lceil N/B_N\rceil$、$q_{m,e}=\lceil m_e/B_M\rceil$，$S=\lceil K/B_K\rceil$。有效与发射工作分别为

$$F_{valid}=2ANK,\quad F_{issued}=2QB_MB_NB_KS,\quad I_{mma}=QS(B_K/16).$$

标准无额外 TP 形状 W13/W2 合计 $6HIA$ FLOP。例（人工复算）：H=4096、I=1536，hist=[1,7,16,31,64,100,128,165]，A=512，BM128 的 M tiles=9，padded rows=1152。W13 432 output tiles、64 K-step、110592 MMA；W2 576 tiles、24 K-step、55296 MMA；有效 19.327 GFLOP，实发 43.487 GFLOP，几何有效率 44.44%。这不是延迟预测，也不表示所有低精度 template 采用相同 M padding。

生产 BF16 的 `production()` 检查 `signature_hashes` 及阶段序列 `routing,w13,w2,weighted_combine`；两个投影必须符合 `(8,128,128)` tile、`(1,1,1)` cluster、6 stages、指令 `(128,8,16)`、persistent，W13 融合激活、W2 不融合。`Template("trtllm_bf16_transposed",...)` 用 static_strided 近似真实 visitor，W13 输出字节减半。不能据此宣称所有 TRTLLM BF16 或任意实际 worker 映射已支持。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-label="专家几何与实际调度" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>专家几何与实际调度</title><defs><marker id="moe2a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="508" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">专家几何与实际调度</text><rect x="24.0" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="171.3" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Expert 0</text><text x="171.3" y="92" text-anchor="middle" font-size="12" fill="#43586a">m₀ rows → ceil(m₀/BM) tiles</text><rect x="332.7" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Expert 1</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">m₁ rows → ceil(m₁/BM) tiles</text><rect x="641.3" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="788.7" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Expert E−1</text><text x="788.7" y="92" text-anchor="middle" font-size="12" fill="#43586a">独立 weight ID / bank</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">M×N tiles / K-step</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">valid rows 与 issued padding 分开；固定 expert 或 interleaved order</text><path d="M171.3 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe2a)"/><rect x="24.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="248.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">direct</text><text x="248.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">空闲 worker 领取下一 tile</text><rect x="487.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="711.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">static_strided</text><text x="711.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">worker p 依次访问 p,p+P,…</text><path d="M480.0 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H248.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe2a)"/><path d="M480 233 H711.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe2a)"/><rect x="24.0" y="349" width="449.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="248.5" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">CTA admission / resident worker</text><text x="248.5" y="392" text-anchor="middle" font-size="12" fill="#43586a">每 SM 一个已验证槽；生产是代理</text><rect x="487.0" y="349" width="449.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="711.5" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">动态退休和尾波</text><text x="711.5" y="392" text-anchor="middle" font-size="12" fill="#43586a">最后的完成时刻决定 makespan</text><path d="M248.5 317 V333 H248.5 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe2a)"/><path d="M711.5 317 V333 H711.5 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe2a)"/><text x="480" y="493" text-anchor="middle" font-size="12" fill="#526879">固定 BF16 与生产 BF16 共享 ring，但 footprint、stage 深度、visitor 和边界不同。</text></svg>
<figcaption>图 2　专家几何与实际调度</figcaption>
</figure>

## 2.4 Profile 的真实组成与证据语义

| 文件 `moe_sim/profiles/b200/` | 当前数据 | 解释 |
|---|---|---|
| `resource_bf16.json` | schema=2，148 SM、132644864 B L2、BF16 2.25e15 FLOP/s、HBM 7.70e12 B/s；曲线、14 fixed 标量等 | 基础 BF16 graph primitive profile，非通用 target profile |
| `transactions.json` | `base_sha256`、4 个事务参数、替换 store setup | fixed transaction overlay |
| `residency.json` | `base_sha256`、`l2_fraction=0.7330281`、`graph_us=5.8901333` | fixed 默认 overlay，约 92.73 MiB 有效 L2，非硬件物理容量改变 |
| `signatures.json` | 低精度生产观测 kernel catalog | 决定合法签名/融合及 tile |
| `low_precision.json` | MX Tensor 倍率、local overlap、边界外量化等 | 低精度预测设置 |
| `flow.json` | startup、L2/HBM/ready 系数、部分 static_ready/mask、drain | 由独立投影与波次校准；是复合服务，不是每条 ISA 的独立常数 |
| `tiles.json` | `mask_span_k=4096`、`mask_us≈0.04112455` | NVFP4 受限模板 masked gather 服务 |
| `auxiliary.json` | 11 项辅助参数，另复用 MX overlap | launch、每 SM rates、依赖、stream factor |

三层 BF16 文件由 `resources.profile_for` 检查 scope/schema 和原始字节 SHA 链并合成，固定默认从 residency 加载，production 使用 base。以冻结模型为例，bandwidth 轴 `blocks=[0,1,32,148,444]`，L2 在 148 blocks 为 8.508 TB/s、444 为 18.209 TB/s，HBM 分别为 6.514 和 7.424 TB/s。注意 `rates` 将测得的 blocks 曲线插值至当前 packet depth，属于**并发代理映射**，不是独立测得的每一种 outstanding 请求曲线。`store` 另有曲线。单位 B/µs × 1e6 = B/s；1e6 B/µs = 1 TB/s。

当前 evidence 保存来源文件摘要；并未实现原方案中每个 primitive 独立的 `clock_domain`, `evidence_grade`, `validity`, `capacity lifetime` 标准 schema。后续可补这些元数据，不需要重写已经可用的数值数据。

## 2.5 公共入口与真实可执行 CLI

```bash
# 源码根目录；Python >=3.10，普通预测使用 NumPy
python -m pip install -e '.[test]'
moe-sim resource export-plan --workload configs/workloads/bf16_residency.json --out outputs/plan.json
moe-sim resource predict --plan outputs/plan.json --sensitivity --out outputs/fixed.json
moe-sim resource predict --plan outputs/plan.json --trace outputs/events.jsonl
moe-sim resource replay-production --workload configs/workloads/bf16_observed.json
moe-sim resource replay-production --workload configs/workloads/low_precision/fp8.json
moe-sim resource migrate --workload configs/workloads/low_precision/nvfp4.json \
    --target configs/devices/b300_148.json --sensitivity
```

实际 CLI `resource` 子命令由 `diagnostics.register` 注册，`--solver` 为 `resource_ref/resource_fast`。`predict` 输入 export-plan，生产 replay 输入 case/histograms/kernel_names/boundary；不得将固定 `export-plan` 强行用于任意低精度生产 workload。结果读取 `time_us`（不是 Attention-Sim 的 `latency_us`）；`diagnostic` 与 `unsupported` 应区分，遇到 `None` 不是零。固定 sequence 的 `stages` 是计时调用均值，`calls` 有逐调用详情，`first_call` 单列；生产有 `routes`，按路由时长均值汇总。`--trace` 输出 JSONL，固定与生产 BF16 记录真实模型事件，低精度为 wave/stage 级事件。trace 的范围与计数口径必须保留。

# 3. 核心建模机制与求解器

## 3.1 BF16：CTA/worker 放置与有限流水槽

`resources.Placement` 明确验证 fixed 单 resident CTA、128 threads、49280 B SMEM、40 registers/thread、64 TMEM columns 及 1 CTA cluster。容量为目标 `sm_count` 个槽。不能把这个已验证的固定 footprint 推广为任意 BF16/FP8 多 CTA 的 occupancy solver。`scheduler.queues` 决定活跃 worker 数及 direct/static_strided 任务路径。direct 每次退役后释放 placement、再领取任务；persistent 直到 worker 的最后一个 tile 才释放。expert_switches 按真实模型访问序列计数，不按活跃专家数减一。

`engine.ring.Task` 记录 index、worker、free、step、running、ready bitset、credits；`Packet` 记录 task、step、earliest、wait 和 fills。每 worker 初次 admission 支付 CTA setup，visit 支付 task lookup，direct 再入场还有 readmit。只有 ready bit set 且前一个 MMA 完成才能发射下一步。copy 可以提前填多个 slot；slot 的生命周期到 MMA 完成结束。短 K 时 setup、首包与 epilogue 相对占比上升，这也是现有固定投影留出仍需改善的重点。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 710" role="img" aria-label="BF16 ring：每个 worker 的状态推进" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>BF16 ring：每个 worker 的状态推进</title><defs><marker id="moe3a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="708" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">BF16 ring：每个 worker 的状态推进</text><rect x="24.0" y="49" width="912.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">admit / visit</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">固定或 persistent 模板；worker 拿到 tile</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">copy K-step</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">slot credit + panel cache lookup</text><path d="M480.0 117 V133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe3a)"/><rect x="24.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="248.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">L2 FIFO</text><text x="248.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">payload/sector，动态请求并发</text><rect x="487.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="711.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">HBM FIFO</text><text x="711.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">miss fill / dirty writeback</text><path d="M480.0 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H248.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe3a)"/><path d="M480 233 H711.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe3a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">ready join</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">L2、HBM、shared fill、TMA latency floor</text><path d="M248.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe3a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">MMA + sync</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">消费当前 step；release credit，补 refill</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe3a)"/><rect x="24.0" y="549" width="912.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="573" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">TMEM readout / conversion / store</text><text x="480.0" y="592" text-anchor="middle" font-size="12" fill="#43586a">有效 M/N 写回共享 L2；retire / 下一 tile</text><path d="M480.0 517 V533 H480.0 V549" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe3a)"/><text x="480" y="693" text-anchor="middle" font-size="12" fill="#526879">实际事件：setup/copy/ready/mma_done/refilled/convert/scalar_store/store/retire。</text></svg>
<figcaption>图 3　BF16 ring：每个 worker 的状态推进</figcaption>
</figure>

## 3.2 动态共享服务：Link 的 FIFO，而不是公平流分享

`resources.Link` 不是每条请求同分峰值。它保存 `queue`（累计目标字节、store 标志、callback packet）、`served/submitted`、`last/rate/due`、`busy/peak`。每次 push/pop 先 `_advance(now)`，将已过去的时间乘旧速率累计到 served；再 `_reschedule()` 按队列长度选择插值曲线，队首为 store 时可切换 store rate。下一完成时间为：

$$t_{due}=t+\frac{\max(0,G_{head}-S(t))}{\mu(n,kind)}.$$

这里 $G_{head}$ 是累计字节目标，$S(t)$ 是已完成服务量。若另一 packet 加入，队首未完成部分按新 aggregate rate 继续，而不是固定最初的 completion。FIFO 假设是近似；多请求的真实仲裁可能不同。`ring.execute` 在 HBM、L2 due 和普通事件 heap 之间选最早，时间相等时 HBM 优先、再 L2、再稳定 heap 次序。对 production HBM 另施加 profile 的 cap。

**人工例**：A=40 MB，t=0 到达，单请求速率 6 MB/µs；B=20 MB，t=1 到达，队列深度 2 时 10 MB/µs。A 剩 34 MB，3.4 µs 后 t=4.4 完成。B 独自剩 20 MB，以 6 MB/µs 再运行 3.333 µs，t≈7.733 完成。动态曲线对队首生效，B 不是在 t=1 起公平获得 5 MB/µs。该例说明原 V2 文档的 processor-sharing 算例不能当现有 MoE Link 的真实算法。

## 3.3 K-step pipeline：copy / MMA / sync / ready floor

`transfer()` 先占 credit，查询 cache，形成 payload、DRAM miss bytes、miss fraction，再发 L2/HBM packet。就绪下界由 `tma_latency_us + miss*tma_dram_extra_us` 给出；补槽时扣除已计 producer refill 部分。其含义是 latency floor 与传输重叠，而非每一级传输之后再机械相加。可概括为

$$r_i=\max(t_{L2,i},t_{HBM,i},t_{shared\ fill,i},t_{earliest,i}),$$
$$b_i=\max(r_i,t_{previous\ MMA/refill}),\quad c_i=b_i+t_{tensor}+t_{sync}.$$

`release(packet)` 减 wait 计数，只有全部依赖消失才发布 ready。HBM 完成时通知共享 fill follower；L2 完成不意味着 HBM miss 已就绪。`mma_done` 释放一个 credit；有 refill service 时先经过 `refilled`，否则立即安排下一次 copy 和下一 MMA。Tensor 和 sync 当前仍是同一时间段中的校准分量，不是可独立争用的多级 issue 模拟。

人工示例：2 slots、4 steps、copy 3 µs、MMA+sync 4 µs、无共享竞争且无 refill overhead。K0/K1 t=0 发起，t=3 ready；K0 MMA [3,7] 后补 K2（[7,10]），K1 MMA [7,11] 后补 K3（[11,14]），最后 MMA 到 t=19。实际 ring 时间须另计 setup/readout/store 以及 FIFO 竞争，不能直接套用 19 µs。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 239" role="img" aria-label="双槽 pipeline（人工参数，非 B200 实测）" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>双槽 pipeline（人工参数，非 B200 实测）</title><rect x="1" y="1" width="958" height="237" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="28" font-size="19" font-weight="700" fill="#18384a">双槽 pipeline（人工参数，非 B200 实测）</text><path d="M186.0 49 V197" stroke="#e1e8ee"/><text x="186.0" y="43" text-anchor="middle" font-size="11" fill="#526879">0</text><path d="M224.9 49 V197" stroke="#e1e8ee"/><text x="224.9" y="43" text-anchor="middle" font-size="11" fill="#526879">1</text><path d="M263.9 49 V197" stroke="#e1e8ee"/><text x="263.9" y="43" text-anchor="middle" font-size="11" fill="#526879">2</text><path d="M302.8 49 V197" stroke="#e1e8ee"/><text x="302.8" y="43" text-anchor="middle" font-size="11" fill="#526879">3</text><path d="M341.8 49 V197" stroke="#e1e8ee"/><text x="341.8" y="43" text-anchor="middle" font-size="11" fill="#526879">4</text><path d="M380.7 49 V197" stroke="#e1e8ee"/><text x="380.7" y="43" text-anchor="middle" font-size="11" fill="#526879">5</text><path d="M419.7 49 V197" stroke="#e1e8ee"/><text x="419.7" y="43" text-anchor="middle" font-size="11" fill="#526879">6</text><path d="M458.6 49 V197" stroke="#e1e8ee"/><text x="458.6" y="43" text-anchor="middle" font-size="11" fill="#526879">7</text><path d="M497.6 49 V197" stroke="#e1e8ee"/><text x="497.6" y="43" text-anchor="middle" font-size="11" fill="#526879">8</text><path d="M536.5 49 V197" stroke="#e1e8ee"/><text x="536.5" y="43" text-anchor="middle" font-size="11" fill="#526879">9</text><path d="M575.5 49 V197" stroke="#e1e8ee"/><text x="575.5" y="43" text-anchor="middle" font-size="11" fill="#526879">10</text><path d="M614.4 49 V197" stroke="#e1e8ee"/><text x="614.4" y="43" text-anchor="middle" font-size="11" fill="#526879">11</text><path d="M653.4 49 V197" stroke="#e1e8ee"/><text x="653.4" y="43" text-anchor="middle" font-size="11" fill="#526879">12</text><path d="M692.3 49 V197" stroke="#e1e8ee"/><text x="692.3" y="43" text-anchor="middle" font-size="11" fill="#526879">13</text><path d="M731.3 49 V197" stroke="#e1e8ee"/><text x="731.3" y="43" text-anchor="middle" font-size="11" fill="#526879">14</text><path d="M770.2 49 V197" stroke="#e1e8ee"/><text x="770.2" y="43" text-anchor="middle" font-size="11" fill="#526879">15</text><path d="M809.2 49 V197" stroke="#e1e8ee"/><text x="809.2" y="43" text-anchor="middle" font-size="11" fill="#526879">16</text><path d="M848.1 49 V197" stroke="#e1e8ee"/><text x="848.1" y="43" text-anchor="middle" font-size="11" fill="#526879">17</text><path d="M887.1 49 V197" stroke="#e1e8ee"/><text x="887.1" y="43" text-anchor="middle" font-size="11" fill="#526879">18</text><path d="M926.0 49 V197" stroke="#e1e8ee"/><text x="926.0" y="43" text-anchor="middle" font-size="11" fill="#526879">19</text><text x="18" y="79" font-size="14" font-weight="650" fill="#18384a">copy slot 0</text><rect x="186.0" y="58" width="116.8" height="30" rx="4" fill="#a9c8ea" stroke="#667b90"/><text x="244.4" y="77" text-anchor="middle" font-size="12" fill="#18384a">K0</text><rect x="458.6" y="58" width="116.8" height="30" rx="4" fill="#a9c8ea" stroke="#667b90"/><text x="517.1" y="77" text-anchor="middle" font-size="12" fill="#18384a">K2</text><text x="18" y="126" font-size="14" font-weight="650" fill="#18384a">copy slot 1</text><rect x="186.0" y="105" width="116.8" height="30" rx="4" fill="#a9c8ea" stroke="#667b90"/><text x="244.4" y="124" text-anchor="middle" font-size="12" fill="#18384a">K1</text><rect x="614.4" y="105" width="116.8" height="30" rx="4" fill="#a9c8ea" stroke="#667b90"/><text x="672.8" y="124" text-anchor="middle" font-size="12" fill="#18384a">K3</text><text x="18" y="173" font-size="14" font-weight="650" fill="#18384a">MMA + sync</text><rect x="302.8" y="152" width="155.8" height="30" rx="4" fill="#9ed5d3" stroke="#667b90"/><text x="380.7" y="171" text-anchor="middle" font-size="12" fill="#18384a">K0</text><rect x="458.6" y="152" width="155.8" height="30" rx="4" fill="#9ed5d3" stroke="#667b90"/><text x="536.5" y="171" text-anchor="middle" font-size="12" fill="#18384a">K1</text><rect x="614.4" y="152" width="155.8" height="30" rx="4" fill="#9ed5d3" stroke="#667b90"/><text x="692.3" y="171" text-anchor="middle" font-size="12" fill="#18384a">K2</text><rect x="770.2" y="152" width="155.8" height="30" rx="4" fill="#9ed5d3" stroke="#667b90"/><text x="848.1" y="171" text-anchor="middle" font-size="12" fill="#18384a">K3</text><text x="480" y="224" text-anchor="middle" font-size="12" fill="#526879">时间单位 µs；只示意 slot 在 consumer 完成后复用，实际 ready 由共享链路决定。</text></svg>
<figcaption>图 4　双槽 pipeline（人工参数，非 B200 实测）</figcaption>
</figure>

## 3.4 Cache、transaction 与 dirty writeback

`microarch.cache.Panels` 给出 panel 身份；`resources.cache.Cache` 扩展 pending fill、hits/merges/refills、dirty 字节与 writeback。A panel 由 expert/M/K-step 确定，B 由物理 weight/N/K-step 确定，故共享权重不会因 expert ID 不同而重复作为独立权重。`Residency` 进一步加入 role、stage、bank/activation allocation；W13 和 W2 即使同一权重 bank 也不共享同一权重 panel。相同 panel 若 fill 在途，后续 packet 等待其 completion，而不是再次 HBM read。

固定默认事务模型把逻辑 payload 与真实链路 service bytes 分开。`resources.transactions.Transactions` 估计 TMA sector 放大、局部 read/write、合并、全局 scalar store 和每 SM scatter issue；`store_fraction` 表示写入保留相关的校准比例；`replace_store_setup_us` 替换旧 setup，避免旧/新重复计费。TMEM readout、convert、scalar_store、L2 write、dirty eviction 具有各自事件。`ring.execute` 通过 `l2.served == expected` 及 `hbm.served + dirty + rewritten == hbm_read + output + dirty_start`（浮点容差）检查服务和脏回写守恒。跨 kernel 的最终 dirty 允许留在 L2，不把写回延后当永久节省。

| 字段 | 含义 |
|---|---|
| `l2_read_bytes` / `l2_input_payload_bytes` | panel 输入逻辑请求计数 |
| `l2_service_bytes` / `l2_write_bytes` | 事务模型计费及写服务，不能和 logical 重复相加 |
| `hbm_read_bytes` / `weight_hbm_bytes` | 模型 miss 读及权重子集 |
| `hbm_write_bytes` / `dirty_resident_bytes` | 本边界实际服务与未写回状态 |
| `merged_reads`、`cache_hits`、`refills` | panel 粒度、近似 cache 统计 |
| `first_ready_wait_us`、`refill_wait_us`、`store_wait_us` | 累计 worker 等待；不是直接等于 wall time |

单 panel 容量的人工例：E0,E0,E1,E1 发生 2 miss，而 E0,E1,E0,E1 发生 4 miss（初始 cold、串行 fill、等大小 panel）。实际并发下顺序由事件推进决定，不能仅依据 expert histogram 静态推导真实命中。当前有效容量与 merge 等均为已校准近似，并非真实 L2 set-associativity/partition 模拟。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="面板 cache 与事务路径" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>面板 cache 与事务路径</title><defs><marker id="moe5a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">面板 cache 与事务路径</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">A activation panel</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">expert / m / k；activation bank</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">B weight panel</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">physical weight / n / k；weight bank</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Panel lookup + pending fill</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">阶段、allocation、panel；共享 fill follower</text><path d="M248.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe5a)"/><rect x="24.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="248.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Hit / L2 request</text><text x="248.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">sector 放大与请求合并</text><rect x="487.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="711.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Miss / HBM fill</text><text x="711.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">pending → resident；LRU eviction</text><path d="M480.0 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H248.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe5a)"/><path d="M480 233 H711.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe5a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">MMA / TMEM readout</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">数据 ready；有效 M/N 写回</text><path d="M248.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe5a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Dirty output</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">L2 store；SwiGLU producer；后续 writeback</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe5a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">逻辑 payload、L2 service bytes、HBM fill/writeback、dirty bytes 分开核算。</text></svg>
<figcaption>图 5　面板 cache 与事务路径</figcaption>
</figure>

## 3.5 跨调用 residency 与 Graph 重复执行

`engine.residency.sequence` 创建一个 `Residency`，按实际 weight_sequence 与 activation reuse 执行 warmup、timed calls。每个 invocation 先 W13，再用 `Residency.swiglu` 模拟 W13 输出读、W2 输入 panel 产出，然后 W2。SwiGLU 的 latency 用已校准启动+elements/rate；其 traffic 通过 cache producer 更新，但不再次加入 ring 时延。对于 stage 本地独立投影不存在额外激活。

有效 L2 为 $\lfloor C_{L2} f_{eff}\rfloor$，默认 $f_{eff}=0.7330281$。Graph 启动修正 `shared*(1/repeats-1/8)`，因为 base 启动来自 8-node graph，cold 不使用该修正。每一完整周期前后 `signature()`（有序 entries、size、dirty keys）完全一致时才可复用，trace 模式不跳过；首调用、计时段均值与稳定周期分开返回。该模式不假定所有 invocation 永远 hot，也不把 cache state 自动传递给不同 workload。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="固定 Graph 序列与驻留" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>固定 Graph 序列与驻留</title><defs><marker id="moe6a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">固定 Graph 序列与驻留</text><rect x="24.0" y="49" width="912.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">初始 L2 状态</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">按 cold/hot/rotating 协议</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">warmup cycles</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">执行 bank 序列，不计入 timed mean</text><path d="M480.0 117 V133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe6a)"/><rect x="24.0" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="171.3" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">W13</text><text x="171.3" y="292" text-anchor="middle" font-size="12" fill="#43586a">output dirty</text><rect x="332.7" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">SwiGLU</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">W2 activation producer</text><rect x="641.3" y="249" width="294.7" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="788.7" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">W2</text><text x="788.7" y="292" text-anchor="middle" font-size="12" fill="#43586a">消费中间 activation</text><path d="M480.0 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H171.3 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe6a)"/><path d="M480 233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe6a)"/><path d="M480 233 H788.7 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe6a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">比较周期前后签名</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">有序条目、尺寸、dirty set 必须相同</text><path d="M171.3 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe6a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">timed calls</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">逐次执行或等价周期复用；首调用单列</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe6a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">同一 Graph 内缓存延续；不声称支持任意跨模型层的全局 cache 状态。</text></svg>
<figcaption>图 6　固定 Graph 序列与驻留</figcaption>
</figure>

## 3.6 生产 BF16：同 ring、不同证据范围

生产入口 `engine.replay()` 要求每个路由种子都有 histogram 与 kernel names。先以 `production()` 逐条降低；任一签名未知返回 unsupported。`solve()` 对 production 用 base BF16 profile、persistent 模板、每 SM 一个 worker 的 proxy（而非完整 footprint placement）。routing、weighted_combine 是 worker profile 的复合时间，投影的 stage 结果由 `execute` 求得；相邻阶段按 `min(Tprev,Tcurr,overlap_us)` 扣除交接。W13 activation 已融合，不能再调用独立 SwiGLU。返回 `placement=persistent_one_worker_per_sm_proxy`，production 没有固定事务/residency overlay，不能把 fixed graph 的 dirty/resident 数据直接解释为真实生产 cache 状态。

## 3.7 四种低精度：真实签名、物理 packing 与 grouped work

`lowering.precision` 定义 `Layout`、`normalize`、`packing`、`projection`、`stages_for`、`locality_for`；`kernel.production.lower_kernels` 识别真实 stage/tile/cluster/stages/instruction/fused activation/split-K/scheduling。`engine.precision.lower` 为每 route 构造投影和辅助阶段的结构描述，并保存 split-K 计数、padded rows 和 resource context。精度名不能自动推出名义 Tensor 倍率，实际签名及布局才决定服务。

| 精度 | 逻辑权重存储（示意，实际以 packing 为准） | 当前处理 |
|---|---|---|
| static FP8 | NK B + scalar scale | FP8 路径的 per-expert L2/HBM 服务与 wave |
| Block FP8 | NK B + block scale（典型 128×128 block） | 聚合 flow、显式 scale/activation packing |
| NVFP4 | packed N×ceil(K/2) + 按 16 元素组 scale 等 | tile 路径，wide/M64 masked gather 与 turn/drain |
| MXFP4×MXFP8 | packed weight + 每 32 元素 scale；A 与 B encoding 不同 | flow、MX 尾部/本地边界、fused quant |

对 cluster $(c_m,c_n,c_k)$，按 macro tile $B_Mc_m,B_Nc_n$ 统计 expert M tiles、N tiles 与 K-step；split-K 余数单列。`engine.flow.transactions` 对 payload 作 32-byte sector 对齐，统计 `logical_input_bytes`,`sector_read_bytes`,`weight_read_bytes`,`unicast_read_bytes`，MX 特定转置 wide cluster 的 N partners 可共享 gather A（有条件近似）。`lowering.demand` 由权重/激活工作集与 L2 曲线产生 locality/DRAM 估计，而不是 BF16 的逐 panel event cache。保留 valid rows、allocated/padded rows、scale bytes 与实发工作量的区别。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="低精度投影：从观测签名到压缩波次" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>低精度投影：从观测签名到压缩波次</title><defs><marker id="moe7a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">低精度投影：从观测签名到压缩波次</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">实际 kernel signature</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">tile / cluster / stage / split-K / fusion</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">本地 histogram + dtype</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">valid rows / packed payload / scale</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">precision.lower / projection_demand</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">物理几何、逻辑/sector/工作集、各专家 blocks</text><path d="M248.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe7a)"/><rect x="24.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="248.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">FP8 / NVFP4：tiles.projection</text><text x="248.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">per-expert link exposure + mask / turn</text><rect x="487.0" y="249" width="449.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="711.5" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Block FP8 / MXFP4：flow</text><text x="711.5" y="292" text-anchor="middle" font-size="12" fill="#43586a">聚合 full/tail wave features</text><path d="M480.0 217 V233 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 233 H248.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe7a)"/><path d="M480 233 H711.5 V249" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe7a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">flow.reserve</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">每 wave K-step、slot credit、ready/MMA 递推</text><path d="M248.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 317 V333 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe7a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">flow.solve + drain</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">repeats × wave duration；各项 resource_us</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe7a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">低精度 trace 是压缩波次的模型时序，不是逐 CTA 的真实访问序列。</text></svg>
<figcaption>图 7　低精度投影：从观测签名到压缩波次</figcaption>
</figure>

## 3.8 低精度 flow：波次、尾块、每步 credit 与排空

`engine.flow.features` 将完整波次和尾波分组；每组记录 repeats、active clusters、Tensor/L2/HBM/ready/gather 工作。服务曲线按不同活跃 cluster 数取值。`engine.flow.solve` 先计算 group 的各资源项，再调用 `reserve`。实际递推（`reserve` 的时间单位 µs）如下：

$$I=\max(T_{L2},T_{HBM},T_{gather})/S,\quad L=T_{ready}/\lceil S/D\rceil,\quad C=T_{tensor}/S.$$
$$a_i=\max(e_{service},slot_{i\bmod D}),\quad e_{service}=a_i+I,$$
$$r_i=\max(e_{service},a_i+L),\quad b_i=\max(r_i,e_{mma}),\quad e_{mma}=b_i+C.$$

消费完成更新 slot。`solve` 对 `gather` 构造包含 L2 的 effective term，以表达 affected producer 的串行等待；最后 `startup_us + Σ repeats × duration`。这不是简单 `max(total tensor, total memory)`，但也不是像 BF16 那样在任意 worker 到达/退出时动态重分 L2/HBM。各波次以同质平均服务代表，不可从其 `resource_us` 总和直接推出实际 overlap。

`tiles.projection`（FP8/NVFP4）先在每 expert 内比较重复 L2 hot 服务与首次 HBM 权重服务，以 `expert_link` 表达顺序暴露；NVFP4 wide/M64 的 mask 由 empty rows 和 `mask_span_k` 限制 active steps，并扣除可由其自身 L2 service 覆盖的部分。`apply_turn` 让 fused activation 的 accumulator 交接占用时间，`drain_us_per_byte` 计末端排空。MX wide 的 mask 使用 flow profile 的独立系数。旧 V1.2 的 `Δ_tail=max(...)` 不应继续叠加，本版实际是 `tiles.json`、flow 系数、expert exposure、turn/drain。仍需强调这些参数是复合校准，未辨识每条 gather、scale、barrier 的独立时延；真实 masked 访问地址、tile visitor 和 cluster 资源仍未全面恢复。

## 3.9 本地 auxiliary 与 Graph 编排

`lowering.auxiliary.demand` 将非投影 kernel 变为读写字节及操作量。T 为 token、E 全局专家数、K top-k、A 本地 assignments：

| 阶段 | 物理/逻辑工作代理 |
|---|---|
| 路由 | 读 T×E scores，比较/归约按 T×E×K；已选 top-k 的路径直接读选择 |
| 输入量化 | 读 2TH B，写 packed/FP8 数据及 128 或 16 分组 scale |
| activation / quant | 读 4AI B，写 AI 元素与 scale；融合 activation 不再计独立 kernel |
| weighted combine | 读 2AH+8A B，AH FMA，写 2TH B |

`engine.auxiliary.bounds` 用 `ceil(N/(256*SM))` 波次估计指令服务，256 为探针粒度非生产 CTA 的保证。memory 下界按字节/HBM，特定 stream、quant、score 有共享修正/依赖；`service` 按 `setup + max(memory, instruction classes, dependency)`。融合 activation 的 exp2 rate 受独立探针和融合服务上限共同约束，因此不能据此单独证明 SFU 瓶颈。

`tiles.schedule` 的 stage start 按前一 stage 与当前 duration 的最小值乘 `overlap` 向前移动，workspace 不提前，MX 使用本地比例。该模型支持生产图时序估算，不等价于跨 kernel 同时在同一 L2/HBM 资源竞争，PDL 独立效应尚未识别。每条 route 独立求解并取均值；输入量化在 MX 边界外仅做诊断，不再加到本地 graph 时间。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 710" role="img" aria-label="生产 Graph 的本地边界" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>生产 Graph 的本地边界</title><defs><marker id="moe8a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="708" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">生产 Graph 的本地边界</text><rect x="24.0" y="49" width="912.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">routing / workspace</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">按 boundary 和实际签名</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">input quant（若存在）</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">data + scale；MX prepared 输入跳过</text><path d="M480.0 117 V133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe8a)"/><rect x="24.0" y="249" width="912.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">W13</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">grouped GEMM + 已验证融合</text><path d="M480.0 217 V233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe8a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">activation / quant（若独立）</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">否则已由 W13 覆盖</text><path d="M480.0 317 V333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe8a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">W2</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">grouped GEMM</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe8a)"/><rect x="24.0" y="549" width="912.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="573" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">weighted combine</text><text x="480.0" y="592" text-anchor="middle" font-size="12" fill="#43586a">本地合并；不包含跨 GPU collectives</text><path d="M480.0 517 V533 H480.0 V549" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe8a)"/><text x="480" y="693" text-anchor="middle" font-size="12" fill="#526879">阶段间以测得 handoff 比例近似，不是通用多流资源级联合执行。</text></svg>
<figcaption>图 8　生产 Graph 的本地边界</figcaption>
</figure>

## 3.10 资源诊断、结果与 CPU 加速

BF16 `engine.solve(...,sensitivity=True)` 对 l2/hbm/scheduler/tensor/sync/epilogue/tma 逐项 1.2× 重算；低精度支持 tensor/l2/hbm/gather/ready/drain、部分 turn。`migration.ported.analyze` 输出 `saved_us_20pct`、瓶颈及混合判断。资源累积 service time 最大只是一种代理；真实关键路径需要结合 readiness、stall 和干预。各项节省不能相加，若改变 template/occupancy/dispatch 必须重新降低。

C++ `resource_fast` 与 Python `resource_ref` 共用输入、profile、legality、Graph 编排；`fast/bf16.py`、`ring.cpp`、`cache.hpp` 复刻 BF16 event queue 与 cache，`wave.hpp`/`fast/low.py` 加速低精度工作/波次；只缓存不可变签名及插值。固定 residency 周期等价复用仍基于 cache state。`fast/bindings.py` 以私有命名空间绑定，不能把 CPU runtime 提升解释为 GPU 更快。

```bash
python -m pip install -e '.[fast]'
python -m moe_sim.fast.build
moe-sim resource predict --plan outputs/plan.json --solver resource_fast
```

扩展缺失、接口/档案不适配、请求 trace 等情况自动回退 Python，并记录 `requested_solver/solver/fallback_reason`。参考模型失败、非法 plan、未知签名、缺精度支持不会被加速掩盖。注意内部逐事件等价测试与 CLI trace 回退是不同层面的能力。

# 4. Microbenchmark、校准与实测验证

## 4.1 离线参数生产（已经有可执行链路）

`experiments/within_device/calibrate.py` 从已有 measurements 重建 7 组参数与签名并核对固化值；`resource_profile.py`、`resource_probes.py`、`resource_counters.py`、`resource_worker.py` 支撑 fixed/BF16 worker；`flow_profile.py` 用 isolated 投影事件初始化服务系数，再按 full/tail wave 工作拟合；`tiles_profile.py` 用满块/尾块配对辨识 NVFP4 mask；`auxiliary_profile.py` 读 91 组辅助原语及独立阶段样本，按低/高 20% 中位数差分；`residency_validation.py` 对跨调用 cache/schedule 干预做专门验证。低精度参数引用已有 MX 常数，原归档版本的 latency 不当本地 vLLM 0.32 测量。

实际 probe 位于 `microbench/fixed_grouped/grouped.cu`、`microbench/primitives/`、`microbench/library_moe/`；重采集需要 B200、CUDA、CUTLASS/CuTe、实际 vLLM/FlashInfer 环境。当前预测不要求在线 GPU。证据保存在 `datasets/raw/`、`datasets/splits/evidence.json`、`reports/`；compressed JSONL 按逻辑文件名读取。hash 约束包括原始 measurement、profile 与部分源码。不要修改证据内容以获得表面回归通过。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="离线校准与冻结验证" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>离线校准与冻结验证</title><defs><marker id="moe9a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">离线校准与冻结验证</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">固定 CUDA / 微基准</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">MMA、TMA、L2/HBM、store、aux、cache</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">生产 vLLM 0.32</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">实际签名、routing histogram、Graph 计时</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">raw datasets + evidence hash</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">独立训练、机制干预、留出分组</text><path d="M248.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe9a)"/><rect x="24.0" y="249" width="912.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">calibrate / profile builders</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">resource、flow、tiles、transactions、residency、aux</text><path d="M480.0 217 V233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe9a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">冻结 B200 profiles</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">在线 CPU 预测只读取；不按每个 shape 拟合</text><path d="M480.0 317 V333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe9a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">paired latency / counter / direction</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">固定留出、production、residency、辅助、Fast parity</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe9a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">完整整图和分项误差、干预方向、目标外推是不同验证层级。</text></svg>
<figcaption>图 9　离线校准与冻结验证</figcaption>
</figure>

## 4.2 归档 B200 误差（不是本次新实测）

`reports/fast/parity.json` 的汇总（与 README 一致）：

| 路径 | 请求数 | P50 APE | P90 APE |
|---|---:|---:|---:|
| 固定 BF16 投影 | 48 | 4.28% | 12.38% |
| 生产 BF16 | 24 | 2.31% | 4.06% |
| FP8 | 1518 | 6.02% | 14.33% |
| Block FP8 | 1581 | 5.48% | 11.06% |
| NVFP4 | 1964 | 5.80% | 14.40% |
| MXFP4×MXFP8 | 400 | 6.69% | 15.81% |

5,535 条 B200 预测包含不同用途的数据分组（48+24+1518+1581+1964+400=5535），不能声称全量独立盲验。固定 BF16 仍未达到 P90≤10%；production BF16 的 24 条覆盖不能证明通用 BF16 kernel 全域准确。新增两组独立矩阵几何共 240 条，见 `reports/auxiliary/validation.json`：

| 精度 | 新样本 | P50/P90 APE | 低精度全部 5703 条的单次有效参数范围 |
|---|---:|---|---|
| FP8 | 64 | 3.25% / 11.86% | 30–31 |
| Block FP8 | 64 | 3.97% / 11.70% | 31–33 |
| NVFP4 | 64 | 5.02% / 11.34% | 30–33 |
| MXFP4×MXFP8 | 48 | 4.50% / 14.79% | 26–28 |

单次 `parameter_counts.total_with_shared_profile` 包含 17 项共享存储参数，与 profile 文件内库存、逐项扰动生效参数不是同一口径。MX 的边界外量化另计。低精度门槛 FP8/Block FP8/NVFP4 为 P50≤10%、P90≤20%，MX 为 15%/30%；整体达标不等于分项或每 signature 达标。

## 4.3 已知未通过、干预和 Fast parity

| 验证项 | 归档结果 | 含义 |
|---|---|---|
| fixed 48 投影 | 4.28/12.38% | P90 未达 10% |
| 独立 residency 144 条 | 3.96/10.39% | hot/rotating 分组未全通过 |
| scheduling 36 条 | 3.21/9.31% | 总体较好 |
| 顺序干预 | 18 对中 9 对可分辨，6 对正确 | 未达 85%；部分 traffic 未通过 |
| 路由倾斜 | 80/85 对正确 | 支持部分方向，不能覆盖所有 EP 分布 |
| FP8/Block FP8 量化 | 53/55 对正确（差值>均值5%） | 含实现路径差异 |
| Graph/PDL | 10/12 方向符合 | 未独立辨识 PDL 净时间 |
| NVFP4 独立分项 | 输入量化/路由/合并绝对误差中位数 0.68/1.17/0.97 µs | 不用整图误差替代阶段验收 |

`reports/fast/parity.json` 归档验证 5535 条 B200 及自迁移；5463 条低精度完整 routes；B300 两配置各 5535、DV100P/DV105 各 5135 supported 与各 400 MX unsupported，字段级一致。内部两条首投影事件时间线分别 53856/174080 条记录一致。`reports/fast/bench.json`（Xeon 6960P、Python 3.13.18、单线程、三轮中位数）记录固定 BF16 8 条 16.00×、生产 BF16 3 条 13.45×、FP8 1.89×、Block FP8 2.00×、NVFP4 1.85×、MX 2.06×。加速是 CPU 求解速度；BF16 为抽样，低精度全批，不是硬件吞吐改善。

## 4.4 本次源码检查与 CPU 复核

在解包原样源码运行 `PYTHONPATH=. python -m pytest -q`：**54 passed、48 failed、14 skipped**。失败集中在冻结文件的 raw SHA、profile base_sha256 与证据字节差异，并有由 profile 加载失败引发的后续失败。已直接验证两个关键 base 文件：原样 `resource_bf16.json` SHA 为 `af6e1853…`，CRLF→LF 后为 `23b1a926…`，与 `transactions.json` 中 base_sha256 完全一致；原样 `transactions.json` 为 `2c00aaf9…`，LF 后 `ef959f7f…`，与 `residency.json` 完全一致。

将原样解包目录复制到临时目录，仅对常见文本扩展名进行 CRLF→LF（220 个文件）；未改代码逻辑、参数数值、hash manifest 或上传文件。再执行完整 pytest：**102 passed、14 skipped**（25.76s）。这验证了本次原始测试失败与换行字节差异有关；不代表已重新验证 GPU 或可选 C++ 加速所有功能。建议在真实 Git checkout 使用统一 LF 与明确二进制/压缩文件策略，并保持 hash 基线不变。若未来文件即使规范化仍不匹配，应停止并核查 provenance，不应更新 hash 让旧证据“通过”。

```bash
# 在正确字节口径的源码根目录复现
python -m pytest -q
python -m experiments.within_device.calibrate --out outputs/profiles
moe-sim resource validate --jobs 8 --out outputs/validation.json
python -m experiments.within_device.auxiliary_validation --jobs 8 --out outputs/auxiliary.json
python -m experiments.within_device.residency_validation --jobs 8 --out outputs/residency
# 加速扩展构建后
python -m experiments.cross_device.fast_check --jobs 40 --out outputs/parity.json
```

本次实际运行的只有两次 CPU pytest；未执行全量校准、GPU 采集或 Fast benchmark。报告引用原工程保存数据。

## 4.5 下一轮实验重点：机制而非更多全局系数（建议）

| 任务 | 已有基础 | 应补实验及验收 |
|---|---|---|
| 短 K/W2 | fixed ring、transaction、ready floor | 同几何 K-step 扫描，独立 setup/first-ready/TMEM readout/store；分桶 absolute µs 与 P90≤10% |
| 动态 service | Link 可变速率，blocks 轴代理 packet depth | 固定 resident/扫描实际 outstanding，read/write mixed，校验 FIFO vs sharing，禁止将曲线外推当 measured |
| locality | residency、alias、pending fill、dirty | order/worker/bank sweep，物理 bytes 和方向，至少 85% 可分辨方向 |
| 低精度真实 tail | tiles/flow、mask/span、expert link | 保持签名与 issued work，改变 slot/mask/address/scale；真实 worker trace、copy readiness、计数器 |
| Graph / PDL | 邻接 overlap | 相同 route/graph/payload，PDL on/off，阶段重叠与共享资源干预，分离净效应 |
| 容量 | 固定单 CTA 与目标合法性 | 实际 compiled RF/SMEM/TMEM、cluster role、不同 stage 的 occupancy；避免把 resident 直接当 active request |

保留原始证据和独立 split；只有新机制与 held-out 共同通过才替换旧默认。不允许把缺失原因全部塞进一个尾块效率系数。

# 5. 目标设备迁移与未来统一工程

## 5.1 已实现的同机制迁移

`migration/resources.py` 加载源 profile、validate target、检查 BF16/低精度 template 的 cluster/capacity/storage/weight/precision；`map_resources` 映射目标 SM 数、L2、带宽、BF16 速率等，`low_profiles` 映射低精度与 auxiliary；`migration/ported.py` 的 `bf_plans/low_plan/compact_bf/compact_low/analyze` 重建并运行目标，按资源 +20% 给敏感度。设备配置在 `configs/devices/`，例如 b300_148.json、dv100p.json、dv105.json。目标允许的 mechanism 必须与当前模板相容；`hopper/`、`ampere/` 是预留，不能声称 H200/A800 已支持。DV100P、DV105 未确认 MX，因此每目标 400 MXFP4 请求明确 unsupported。

映射原则：`map_resources` 按目标/源标称 HBM 带宽比缩放 HBM 曲线和 worker HBM cap，保留源实测并发轴；stress=1 时保留源 L2/store 曲线。BF16 `mma_issue_us` 按源/目标每 SM 峰值之比缩放；同步、launch 等源复合参数在 stress=1 时保持不变，情景使用相应 stress 倍率。目标缓存容量、wave、cluster 与运行时并发重新求解；低精度使用映射后的资源、条件精度吞吐比及 auxiliary rate 比。上述迁移是指定同机制模型的条件近似，不是目标原语实测。对目标 `auxiliary_rate_per_sm` 可显式传正倍率（缺省 1）；这不是已实测目标每周期指令率。原方案的通用 primitive clock mapping 与 retuned 自动选核尚未落地。

输出 `ported/scenario` 语义只回答“相同 kernel 机制、route、precision 与 template 在指定资源假设下会怎样”。目标真实编译、调度、cache/clock/NoC 证据未知时不能把 scenario 区间称为置信区间。固定源参数后做目标盲验，才可以评价 B200→B300 或自研芯片预测误差。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="跨芯片条件预测：真实实现" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>跨芯片条件预测：真实实现</title><defs><marker id="moe10a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">跨芯片条件预测：真实实现</text><rect x="24.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="248.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">B200 frozen profiles</text><text x="248.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">source hash / calibrated mechanisms</text><rect x="487.0" y="49" width="449.0" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="711.5" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">target JSON</text><text x="711.5" y="92" text-anchor="middle" font-size="12" fill="#43586a">SM / L2 / memory / precision / capacity</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">validate / check_*</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">未知精度或非法 footprint → unsupported</text><path d="M248.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M711.5 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe10a)"/><rect x="24.0" y="249" width="912.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">map_resources / low_profiles</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">映射资源、带宽、辅助倍率与假设</text><path d="M480.0 217 V233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe10a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">BF16 ring / low flow</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">重新算放置、cache、波次及服务</text><path d="M480.0 317 V333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe10a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">ported scenario + sensitivity</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">保持源模板；没有目标 GPU 精度保证</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe10a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">B300、DV100P、DV105 为同机制目标；不代表已支持跨架构 kernel 搜索。</text></svg>
<figcaption>图 10　跨芯片条件预测：真实实现</figcaption>
</figure>

## 5.2 统一 GEMM-Sim、Attention-Sim、MoE-Sim 的边界（建议）

原计划先独立资源化再统一，当前 MoE 已有真实 event ring、动态资源和低精度 wave 路径，可开始抽象设计与 adapter 原型，不应等待所有精度/平台全部通过。**但不宜把所有 MoE-Sim 路径宣布为同一种 native 资源化级别**，固定 BF16 的 P90、调度/cache 方向仍有缺口，生产 BF16 proxy 与低精度波次需要明确 coverage。

建议共享抽象：`TensorIdentity`（allocation/version/range）、`ResourceRef`（scope/instance）、`ServiceDemand`（work/unit）、`CapacityClaim`（acquire/release）、`AccessDemand`（read/write/path）、`ExecutionPlan`（依赖/credit/placement）、`ResourceProfile`（rate/clock/evidence/coverage）、`ExecutionResult`。当前 `Plan`、`EventSpec` 可映射，不必改造所有调用者。BF16 ring 是有价值的 domain-specialized 参考实现，不能将其 `Task/Packet` 强行用作 Attention 的 state ref。低精度 flow 先以明确 composite/wave adapter 暴露资源覆盖范围，不能将独占 latency 伪装成精细 work。

<figure class="diagram">
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 610" role="img" aria-label="未来统一底座（建议，非当前目录）" style="width:100%;max-width:960px;height:auto;display:block;margin:auto" font-family="Noto Sans CJK SC, Microsoft YaHei, system-ui, sans-serif"><title>未来统一底座（建议，非当前目录）</title><defs><marker id="moe11a" viewBox="0 0 10 10" markerWidth="6" markerHeight="6" refX="9" refY="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#667b90"/></marker></defs><rect x="1" y="1" width="958" height="608" rx="12" fill="#fff" stroke="#d9e2ea"/><text x="24" y="29" font-size="19" font-weight="700" fill="#18384a">未来统一底座（建议，非当前目录）</text><rect x="24.0" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="171.3" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">GEMM lowering</text><text x="171.3" y="92" text-anchor="middle" font-size="12" fill="#43586a">dense tile / MMA</text><rect x="332.7" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="480.0" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Attention lowering</text><text x="480.0" y="92" text-anchor="middle" font-size="12" fill="#43586a">KV / softmax / state</text><rect x="641.3" y="49" width="294.7" height="68" rx="8" fill="#eaf2fb" stroke="#3977b0" stroke-width="1.3"/><text x="788.7" y="73" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">MoE lowering</text><text x="788.7" y="92" text-anchor="middle" font-size="12" fill="#43586a">expert / visitor / packing</text><rect x="24.0" y="149" width="912.0" height="68" rx="8" fill="#e8f6f4" stroke="#087e83" stroke-width="1.3"/><text x="480.0" y="173" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">共同执行契约</text><text x="480.0" y="192" text-anchor="middle" font-size="12" fill="#43586a">work + access + capacity + dependency + evidence</text><path d="M171.3 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480.0 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M788.7 117 V133 H480" fill="none" stroke="#667b90" stroke-width="1.4"/><path d="M480 133 H480.0 V149" fill="none" stroke="#667b90" stroke-width="1.4" marker-end="url(#moe11a)"/><rect x="24.0" y="249" width="912.0" height="68" rx="8" fill="#f3edfb" stroke="#835bb4" stroke-width="1.3"/><text x="480.0" y="273" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Hardware Resource Runtime</text><text x="480.0" y="292" text-anchor="middle" font-size="12" fill="#43586a">scope / rates / cache / placement / arbitration</text><path d="M480.0 217 V233 H480.0 V249" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe11a)"/><rect x="24.0" y="349" width="912.0" height="68" rx="8" fill="#fff3e4" stroke="#bc7529" stroke-width="1.3"/><text x="480.0" y="373" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">Reference + Fast Solver</text><text x="480.0" y="392" text-anchor="middle" font-size="12" fill="#43586a">同资源竞争、可证明压缩、legacy/composite coverage</text><path d="M480.0 317 V333 H480.0 V349" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe11a)"/><rect x="24.0" y="449" width="912.0" height="68" rx="8" fill="#f0f3f6" stroke="#738397" stroke-width="1.3"/><text x="480.0" y="473" text-anchor="middle" font-size="15" font-weight="700" fill="#18384a">LLMInferSim</text><text x="480.0" y="492" text-anchor="middle" font-size="12" fill="#43586a">计算、访存、通信联合调度；rank/device 绑定</text><path d="M480.0 417 V433 H480.0 V449" fill="none" stroke="#667b90" stroke-width="1.5" marker-end="url(#moe11a)"/><text x="480" y="593" text-anchor="middle" font-size="12" fill="#526879">当前三个独立工程还未共享一个全局引擎；这里是下一阶段设计。</text></svg>
<figcaption>图 11　未来统一底座（建议，非当前目录）</figcaption>
</figure>

## 5.3 工程优先级和验收建议

| 优先级 | 工作 | 交付与放行条件 |
|---|---|---|
| P0 | 冻结当前快照、LF/hash、Python/C++ parity、关键 profile | 原始 evidence 不变，支持/拒绝/误差范围可复现 |
| P0 | 提取统一 demand/plan/profile adapter；BF16 ring 可导出实际事件与资源域 | 模型内守恒、旧预测一致，不将 proxy 标成真实 per-SM 时序 |
| P1 | 修复短 K、residency/调度方向与 transaction 误差 | 现有未通过项独立复测；性能和 counter/方向同时报告 |
| P1 | production BF16 visitor/footprint，低精度已知签名逐步 native lowering | 保留 wave 路径作对照；无证据的 mask/Graph 标 composite |
| P1/P2 | 与 Attention/GEMM 共享至少一个资源 engine 原型 | 同一设备上异构 workload 竞争，不重复计 L2/HBM 或 fused work |
| P2 | 目标设备盲验、A800/H200/Pro6000 合法机制采集 | 目标 profile/ISA、实际编译和独立实测；未流片目标只发 scenario |

当前没有必要先修改 LLMInferSim，更不必为了接口统一立即大迁移所有源文件。先让可验证资源语义一致，以 reference/fast 对照和独立 microbench 保障精度；后续可逐步替换 specialized solver，而不是仅创建一套新类。统一工程的启动不等于所有模型正式验收通过。

### 源码导航（归档相对路径）

以下行号对应本次解包源码；可按函数名搜索以抵抗后续版本行号漂移。

| 文件 | 核心定义及起始行 |
|---|---|
| `moe_sim/ir/__init__.py` | `EventSpec` L20；`Plan` L41；`export` L51 |
| `moe_sim/ir/execution.py` | `Execution` L8；`parse` L15 |
| `moe_sim/lowering/__init__.py` | `fixed` L22；`restore` L78 |
| `moe_sim/lowering/production.py` | `production` L14 |
| `moe_sim/geometry/__init__.py` | `Tile` L8；`Geometry` L18；`lower` L50 |
| `moe_sim/resources/__init__.py` | `profile_for` L13；`rates` L62；`Placement` L79；`Link` L110 |
| `moe_sim/engine/ring.py` | `Task` L16；`Packet` L27；`execute` L35 |
| `moe_sim/resources/cache.py` | `Cache` L8 |
| `moe_sim/resources/transactions.py` | `Transactions` L28 |
| `moe_sim/resources/residency.py` | `Residency` L9 |
| `moe_sim/engine/residency.py` | `sequence` L12 |
| `moe_sim/engine/__init__.py` | `solve` L16；`replay` L80 |
| `moe_sim/lowering/precision.py` | `Layout` L26；`normalize` L42；`packing` L81；`projection` L110；`stages_for` L151 |
| `moe_sim/engine/precision.py` | `lower` L22 |
| `moe_sim/engine/flow.py` | `transactions` L31；`features` L66；`reserve` L108；`solve` L145 |
| `moe_sim/engine/tiles.py` | `projection` L61；`schedule` L113；`predict` L151 |
| `moe_sim/lowering/auxiliary.py` | `demand` L7 |
| `moe_sim/engine/auxiliary.py` | `bounds` L13；`service` L28 |
| `moe_sim/fast/__init__.py` | `availability` L19；`dispatch` L39 |
| `moe_sim/migration/resources.py` | `validate` L39；`map_resources` L144；`check_bf16` L103；`check_low` L123 |
| `moe_sim/migration/ported.py` | `analyze` L116；`migrate` L184 |
| `moe_sim/diagnostics/__init__.py` | `register` L15；`dispatch` L41 |

**证据索引**：`README.md`、`docs/model.md`、`docs/fast.md`、`docs/ported.md`；`reports/fast/{parity,bench}.json`、`reports/ported/manifest.json`、`reports/auxiliary/validation.json`、`datasets/splits/evidence.json`。原升级设计保留为历史研究目标，不作为本版当前能力的依据。

**结论**：V2 的主要价值已体现在真实 BF16 动态资源事件执行、cache/事务/驻留和低精度签名驱动的波次求解。下一步是保留已有精度的同时，完善未达标机制与共享物理执行契约，而不是重复实现原提案。

