# B200 小专家数验证

在本机 B200 上用 vLLM 0.32 的自动选核测试单卡 MoE。沿用固化的生产 profile，使用 CUDA Graph GPU event 作为时延基准，用相同输入的 Graph trace 确认实际 kernel 并比较 W13、W2 分项。[验收汇总](../reports/b200_small_experts.json) · [逐配置结果](../reports/b200_small_experts_cases.json.gz)

矩阵尺寸沿用 DeepSeek V4-Flash 的 `(H,I)=(4096,2048)` 和 V4-Pro 的 `(7168,3072)`。4、6、32 个本地专家对应 ops_simu 归档中的 256/64、384/64、256/8 分片几何。四种精度各跑七个 token 档，覆盖均衡和幂律路由。本地 top-k 取 1、2 和 `min(6,E)`，选中全部专家时只生成均衡输入。另有 8、16 专家对照。这里的计时从已准备好的 router logits 到本地加权合并输出，精度范围为 BF16、静态 FP8、Block FP8 和 NVFP4。

## 结果

| 精度 | 4 专家 P50 / P90 | 6 专家 P50 / P90 | 32 专家 P50 / P90 |
|---|---:|---:|---:|
| BF16 | 11.54% / 23.66% | 11.45% / 22.44% | 8.31% / 14.98% |
| 静态 FP8 | 16.58% / 30.58% | 15.07% / 24.62% | 9.22% / 21.28% |
| Block FP8 | 8.90% / 15.20%，56/70 | 0/70 条完成采集 | 3.83% / 9.71% |
| NVFP4 | 17.03% / 25.36% | 14.22% / 23.12% | 7.10% / 16.73% |
| 汇总 | 13.79% / 25.42%，266/280 | 13.89% / 23.03%，210/280 | 7.13% / 15.27%，336/336 |

896 条目标配置中有 812 条实测和预测，误差为 10.00% / 22.79%。8 和 16 专家对照各完成 80 条，误差分别为 10.93% / 21.02% 和 7.65% / 16.39%。所有成功采集的 trace 都能用当前 profile 回放。vLLM 0.32 为 Block FP8 选择 TRTLLM monolithic，6 专家触发 `global_num_experts % 4 == 0` 断言，4 专家且 top-k=4 的 14 条触发 `num_experts > top_k` 检查。单卡探针将全局专家数设为本地专家数，真实 EP64 的全局专家数仍为 256 或 384。

只取三档共有的 top-k=2 和 BF16、静态 FP8、NVFP4，各有 84 条配置。此时 4、6、32 专家的 P50 / P90 分别为 16.01% / 27.78%、13.64% / 22.97%、7.14% / 18.19%。4、6 档的偏差以低估为主，尤其是静态 FP8 和 NVFP4。

例如，静态 FP8、`(H,I)=(4096,2048)`、4 专家、16 token、top-k=4 的实测为 42.62 µs，预测为 28.48 µs。W13 的 trace / 预测为 17.47 / 11.31 µs，W2 为 10.72 / 7.28 µs，两段投影合计少估约 9.60 µs。分项证据支持优先查看低专家数下的投影服务估计。

190 条初测的 GPU event 与 profiler 时间跨度差异超过既有阈值，全部完成同输入复测。复测后仍有 151 条的两种计时超出差异阈值，整段评分采用复测 GPU event，分项仍采用 profiler。原有 5,022 条归档回归逐配置一致。

## 复现

从保留的采集和重测数据重算报告。

```bash
python -m experiments.within_device.b200_small_experts \
  --summary outputs/b200_small_experts.json \
  --details outputs/b200_small_experts_cases.json
```

在 B200 上重新采集时，设置 `CUDA_VISIBLE_DEVICES`，将下列命令的 `fp8` 分别替换为 `bf16`、`fp8`、`fp8_block` 和 `nvfp4`。重测使用同一套参数，增加 `--case-id` 指定被阈值标记的配置，将样本数调整为 48，输出到单独文件。

```bash
PYTHONPATH="$PWD" python microbench/library_moe/archive_run.py \
  --small-experts --precision fp8 --per-route-graph --samples 30 \
  --routing-helper ../aiconfigurator/collector/helper.py \
  --output outputs/measurements_fp8.jsonl
```
