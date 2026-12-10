# Ascend 950 MHA FP16 基线

源自 [TileLang 的 mha-dynamic 分支](https://github.com/dangyw18/tilelang/tree/49a51226eb4068d5c0bf205cee886d2a7dcf0b05/examples/ascend/flash_attention)。使用支持该提交的 Ascend TileLang 构建、CANN、PyTorch 和 torch-npu。运行计时还需要 `msprof`。运行脚本需要 pytest。

`core.py` 保留原有分块、三级流水线、同步、NZ 打包和动态尾块处理。Q/K/V 和第二次 GEMM 的概率输入使用 FP16，累加和输出继续使用 FP32。沿用上游的 fast math 设置。

| 模式 | Q 长度 | KV 长度 | Head dim |
| --- | ---: | ---: | ---: |
| 静态 | 4096 | 4096 | 128 |
| 动态 | 4096 | 128 | 128 |
| 动态 | 4097 | 128 | 128 |
| 动态 | 4097 | 256 | 128 |

动态用例共用一个编译生成的 callable。验证沿用上游 PyTorch SDPA 参考和 `max(abs(actual - expected)) / max(abs(expected)) < 0.05` 阈值。

在 Ascend 950 上激活已有环境后，在本仓库目录运行以下命令。第一条仅验证正确性，第二条为通过正确性检查的各组用例输出 `latency_us`。计时仅覆盖已编译算子的调用，不含输入生成和参考计算。

```bash
python -m pytest -q -s test_mha_fp16.py
python test_mha_fp16.py --benchmark
```

## 重复计时和流水线采集

在真机上激活前面的环境，确保 `msprof` 在 PATH 中，然后执行：

```bash
python collect_baseline.py --rounds 7 --output local-profile
```

每轮以此前的 `msprof_detail` 设置测四组，每轮交替正反顺序。摘要中的样本是各轮的设备平均延迟，报告最小值、中位数、最大值、均值、样本标准差和变异系数。诊断另用 `msprof op` 的 `PipeUtilization` 采集静态 4096×4096 与动态 4097×256。诊断构建只设置单独的内核符号用于匹配调度，流水线指标按块聚合。占用率反映管线活动，无法直接量出同步等待或 QK、PV 各阶段的耗时。

原始 profiler 文件和日志保存在 `local-profile/raw/`。脚本没有上传步骤。拟分享时只需审核 `local-profile/summary.json`，其中仅有固定用例名、配置、状态及白名单数值统计。若某组采集失败，脚本仍保留已完成的计时和其它用例的结果，并以非零状态退出。用新目录名重跑，前一轮目录会保留。

FP16 基线已在 Ascend 950 验证。新增采集流程仍待真机验证。

## 动态 4097×256 流水线对照

```bash
python compare_mha_stages.py
```

候选仅将 `FwdTiling.num_stages` 从 3 改为 2。两版共用同一组 FP16 输入，分别通过 PyTorch SDPA 正确性检查后才开始计时。默认执行 8 对，交替采用三级→两级和两级→三级的顺序，每次以 `msprof_detail` 预热 30 次、计时 500 次。每对输出两版延迟以及三级延迟除以两级延迟所得的加速比，最后汇总各版中位延迟与配对加速比中位数。`--pairs` 可指定其他偶数轮数。该实验只覆盖动态 4097×256，两级候选仍待真机验证。
