# 从专家行数到 GPU 时间

## 输入和计时边界

一次 MoE 调用会将 token 分给多个专家。假设本地四个专家分别收到 6、11、16、8 行输入，它们分别做 4 组不同 M 的矩阵乘法，行数之和为 41。若路由后只有部分专家属于当前 rank，应提供这些专家实际收到的行数。EP 数只描述专家如何分布，无法单独决定每个 rank 的负载。

记隐藏维度为 H，中间维度为 I。每个专家的 W13 把 M×H 投影到 M×2I，SwiGLU 把结果变成 M×I，W2 再投影回 M×H。在生产内核中，激活、量化或合并可以与投影融合。模型根据 kernel 序列决定哪些阶段需要独立计时。

```mermaid
flowchart TD
  A[逐专家行数与权重身份] --> C[生成投影几何和任务]
  B[固定模板或生产内核签名] --> C
  C --> D[按 SM 与 cluster 限制计算并发]
  D --> E[BF16 逐任务与流水槽]
  D --> F[低精度 按专家分块与波次]
  E --> G[激活和权重面板]
  G --> L[L2 请求与共享带宽]
  G --> H[缺失与脏块写回占用 HBM]
  H --> T[TMA 搬入 SMEM 与数据就绪]
  L --> T
  T --> M[MMA 按 K 步累加到 TMEM]
  M -->|释放槽位| G
  M --> O[读出与写回]
  F --> Q[量化和 scale 字节 填充工作 尾块等待]
  Q --> R[重叠计算与各级访存]
  R --> J[按依赖串接 Graph 节点]
  O --> J
  J --> P[总耗时 分阶段耗时与敏感度]
```

## 固定 BF16 与生产 BF16

1. **工作量。** 对每个非空专家按模板的 M、N 块向上取整，再乘以 K 方向步数。逻辑 FLOPs 使用有效行，发射的 MMA 指令数包含尾块。相同总行数分布到更多专家，可能增加块数、权重读取和最后一波空闲。
2. **调度和流水线。** 固定模板把 tile 分配给 CTA 或持久化 worker。一个 worker 能挂起的传输由流水槽数限制。模拟器等待当前步的输入和权重都就绪再执行 MMA，释放槽位后才允许下一次补充。SMEM、寄存器、线程和 TMEM 决定模板能否放入 SM。SMEM 与 TMEM 在这里按容量、依赖和已校准的服务时间建模，未逐周期模拟 bank 冲突。
3. **访存。** 用物理面板身份识别缓存命中、在途填充和脏块逐出。将逻辑载荷转换为 TMA 与写回事务。用并发请求数在实测带宽曲线上插值，每有请求加入或完成时重新分配服务速率。计算和访存能够同时推进，总耗时取决于最后完成的依赖。
4. **跨调用。** [示例](../configs/workloads/bf16_residency.json)先预热 3 轮，每轮 8 次调用，权重 0、1 轮转，激活地址复用。计时段再执行 8 次。保留 L2 状态和中间激活。只有按顺序排列的缓存条目、大小和脏状态完全重复时才复用周期结果。首调用与计时段均值分别输出。
5. **生产回放。** BF16 使用本地 vLLM 观测到的签名，每个路由种子对应一组直方图和内核序列。生产投影采用每 SM 一个活跃 worker 的近似。路由、合并及相邻阶段重叠由实测阶段差分或中位数提供。未知签名返回 `unsupported`。固定模板的单投影时间和生产整图时间不能直接比较。

## 低精度生产回放

四种精度共用一套执行流程。

1. [生成工作量](../moe_sim/engine/precision.py)。根据签名识别 tile、cluster、流水深度、split-K 和激活融合。对每个专家计算 M 块数、K 步数、有效与填充行，分别统计权重、激活、量化 scale 和输出字节。
2. [求解资源时间](../moe_sim/engine/flow.py)。根据活跃 cluster 数把完整波次和尾波分开，用对应并发度查带宽。FP8 与 NVFP4 按专家比较 L2 重复访问和首次权重读取的服务时间，再合并到波次中。对已观测到的 NVFP4 W13 宽块和 M64 模板，部分有效的 CTA 仍会发出整块 gather。Block FP8 和 MXFP4 × MXFP8 使用聚合的流水波次模型。投影计算包含就绪等待、Tensor 指令服务、访存、流水轮换和排空。
3. [编排 Graph](../moe_sim/engine/tiles.py)。按依赖和交接比例计算相邻阶段重叠，逐一确定起止时间。一个输入有多条路由时分别求解，再对路由时间求均值。输入量化是否计入取决于样例的 `boundary`。固定 BF16 的逐事件细节不能直接推广到低精度波次结果。

### 辅助阶段怎样计算

生产入口在识别 W13、W2 和融合方式后，将其他 kernel 转成统一的工作量。记 T 为 token 数，E 为全局专家数，K 为 Top-K，A 为当前 rank 的直方图行数之和。每个 kernel 独立求出逻辑读写量、操作量和工作依赖。

| 阶段 | 对应的工作量 |
|---|---|
| 路由 | 读 T×E 个分数，比较和归约工作量按 T×E×K 估算。协作式索引整理直接读 Top-K 结果。MX 本地路径已完成选取，只处理本地索引 |
| 输入量化 | 读 2TH 字节，按 FP8、分组 FP8 或 NVFP4 布局写数据和 scale，区分每 128 和每 16 个元素的分组 |
| 激活与量化 | 读 4AI 字节，写量化后的 AI 个元素及 scale。融合路径计算一次中间工作量 |
| 加权合并 | 读取 2AH 字节及 8A 字节的权重和索引，执行 AH 次乘加，写出 2TH 字节 |

对 N 次通道操作，近似并行波次数为 `ceil(N / (256 × SM数))`。每波按一个 SM 处理 256 个工作单元估算，就绪时间下界为波次数乘 256 再除以每 SM 速率。256 是原语测量粒度，实际生产 kernel 的 CTA 布局可能不同。访存下界为逻辑字节除以设备 HBM 带宽，流式量化与向量化合并共享一个修正系数。分组量化与打分额外计算每 SM 的依赖时间。

```text
阶段耗时 = 同类启动开销 + max(访存时间, 各类指令时间, 依赖服务时间)
相邻阶段重叠 = 共享交接比例 × min(上一阶段耗时, 当前阶段耗时)
```

workspace 初始化不提前启动，MX 本地路径沿用单独交接比例。其他交接共享一个系数。由此逐阶段更新时间轴。输出的 `routes[].stages[].auxiliary` 包含工作量、各项服务时间和模型中最大的限制项。归约、原子和转换计数是工作量近似。融合激活的 `exp2` 速率使用独立探针上限和实测融合服务上限中的较小值，不能据此单独判定 SFU 饱和。

### 校准与复现

在 B200 上用 CUDA Graph 测量启动和不同并发度下的 FMA、指数、转换、归约、原子、跨步读取，共 91 组。转换探针包含数据依赖，输出会传给下一次转换。用 4,736 个 block 下长、短循环的耗时差估计持续吞吐。原子冲突和跨步访问对照用于诊断，当前缺少生产地址分布证据，未直接把极端冲突倍率套在每次预测上。

[校准程序](../experiments/within_device/auxiliary_profile.py)只读取原语和独立训练集的分阶段事件。按工作量的低、高 20% 分组做中位数差分，再按机制共享开销。空 Graph 节点时间用作启动下限。生产预测读取 [11 项固化参数](../moe_sim/profiles/b200/auxiliary.json)，并复用 MX 的一项本地交接比例。四种精度去重后共 12 项边界内辅助参数。MX 输入量化的两项只用于边界外估计。生产签名用来核对模板和融合方式。

```bash
# 在工程根目录重建服务参数并重放分组验证
python -m experiments.within_device.auxiliary_profile
python -m experiments.within_device.auxiliary_validation --jobs 8 --out outputs/auxiliary.json

# 如需在 B200 重新测量，保留独立输出。生产采集需要本地 vLLM、FlashInfer 和配套模型配置
mkdir -p outputs
nvcc -O3 -std=c++17 -arch=sm_100a microbench/primitives/auxiliary.cu -o outputs/moe_auxiliary
outputs/moe_auxiliary > outputs/services.jsonl
python microbench/library_moe/auxiliary_holdout.py --out outputs/holdout.jsonl
```

## 参数与证据

预测只读[运行时参数](../moe_sim/profiles/b200/)。硬件规格、内核签名、形状、状态和校验哈希不计作校准参数。

| 参数文件 | 内容与来源 |
|---|---|
| `resource_bf16.json` | 固定投影 14 项标量，涉及准入、任务查找、发射、等待和写出。另有 2 项激活服务、4 项生产辅助与带宽上限。共享曲线来自并发带宽、TMA 就绪和缓存探针 |
| `transactions.json` | 4 项事务参数，描述标量写速率、写入保留比例、TMA 扇区放大、请求合并。另替换写回准备时间 |
| `residency.json` | 两项参数为有效 L2 比例与每轮 Graph 的共享启动时间，从容量扫描和重复次数对照估计 |
| `signatures.json` | 四种精度的生产内核目录。扩展模板由指令和存储计数器核对 |
| `low_precision.json` | 固定输入。MX 的 Tensor 倍率、本地交接比例与边界外输入量化的两项参数 |
| `auxiliary.json` | 共享的 11 项辅助服务参数 |
| `flow.json` | [波次校准](../experiments/within_device/flow_profile.py)生成各精度的服务系数和共享排空速率 |
| `tiles.json` | [尾块校准](../experiments/within_device/tiles_profile.py)生成 NVFP4 掩码开销与饱和范围 |

BF16 表中数字是各字段组的规模，不能相加作为一次预测的参数数。低精度结果的 `parameter_counts.total_with_shared_profile` 会统计本次使用的专属参数和整组 17 项共享存储参数。在 5,703 个低精度请求中，FP8 为 30–31 项，Block FP8 为 31–33 项，NVFP4 为 30–33 项，MXFP4 × MXFP8 为 26–28 项。MX 输入量化的两项单列为 `outside_boundary`。切换 CPU 后端或迁移设备不新增拟合参数。

[测量清单](../datasets/splits/evidence.json)记录原始测量和固化参数的文件摘要。较大的 JSONL 用 gzip 无损压缩，校准程序按逻辑文件名读取。BF16 基础曲线及来源摘要见 [bf16_primitives.json](../datasets/profiles/b200/bf16_primitives.json)。低精度和 BF16 从同一份 `resource_bf16.json` 读取硬件规格、L2 与 HBM 带宽、TMA 就绪时间和缓存缺失曲线。BF16 另有独立的写出链路。

[离线校准](../experiments/within_device/calibrate.py)分两步估计投影参数。先用单个投影的事件时长初始化服务系数，再根据完整波次与尾波的工作量拟合系数和共享排空速率。NVFP4 的掩码服务由成对的满块和尾块样本单独确定。校准保留导入的 MX 常数，归档样本只提供签名。独立留出的两组矩阵几何按 H/I 与校准、其他回放和投影探针隔离。

从根目录运行以下命令可以重建并核对参数。需要重新编译 B200 探针时，另外准备 CUDA、CMake 和带 CuTe 头文件的 CUTLASS 源码。生产回放使用已保存的测量，无需安装 vLLM。

```bash
python -m experiments.within_device.calibrate --out outputs/profiles
python -m moe_sim.cli resource validate --jobs 8 --out outputs/validation.json
cmake -S . -B build -DCUTLASS_ROOT=/path/to/cutlass
cmake --build build -j4
```

## 适用限制

- 固定 BF16 的 48 个投影留出 P90 为 12.38%。独立驻留验证的 144 条样本 P50 / P90 为 3.96% / 10.39%，热态和轮转分组未通过各自的门槛。36 条调度验证为 3.21% / 9.31%。18 对顺序干预中有 9 对可分辨，判对 6 对，低于 85% 目标，流量检验也未全部通过。
- [辅助阶段验证](../reports/auxiliary/validation.json)采用整组和各数据划分的绝对误差门槛。FP8、Block FP8 和 NVFP4 的 P50 / P90 上限为 10% / 20%，MXFP4 × MXFP8 为 15% / 30%。专家数和内核签名细分用于诊断。
- 240 条独立留出中，NVFP4 输入量化、路由、加权合并的绝对误差中位数分别为 0.68、1.17 和 0.97 µs。整图误差和各阶段误差需要分别看。
- 路由倾斜有 85 对可分辨，预测方向正确 80 对。FP8 与 Block FP8 输入量化对比有 55 对差值超过两者均值的 5%，正确 53 对。量化对比包含实现差异。Graph 重叠与 PDL 开关的方向符合 10/12，模型没有独立辨识 PDL 的净耗时。
- 敏感度逐一将资源速率提高 20% 并重算。节省时间较大说明当前模型对该资源较敏感。多项收益不能直接相加，调度顺序或实际选核改变时应重新验证。
- B300 与 DV 的输出是同机制条件预测。DV100P、DV105 缺少已确认的 MX 支持，每个目标明确拒绝 400 条相关请求。详见[硬件映射与证据边界](ported.md)。
