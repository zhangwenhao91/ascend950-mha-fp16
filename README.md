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

当前版本尚未在 Ascend 950 上执行编译、正确性验证或计时。
