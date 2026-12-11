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

## 静态 4096×4096 的 K/V 搬运重叠诊断

```bash
python diagnose_static_overlap.py
```

脚本以独立的 `-g` 构建运行原三级静态调度，用 `msprof op InstrTimeline` 在同一次采集中记录 MTE2、Cube 和 Vector 时间线。需要当前 CANN 支持 `--instr-timeline-pipe=mte2|cube|vector`。原始 trace、生成的内核源码和日志都保存在 `local-profile-overlap/raw/`。

如果源码栈能直接关联到 `core.py` 的 K/V 搬运行，脚本会生成 K/V 单独统计。如果摘要状态为 `kv_source_mapping_required`，请在真机上查看 `raw/mte2_source_locations.json` 和 `raw/tl_kernel.asc`，确认哪些生成代码行对应 K 和 V 的 GM→片上搬运。将行号传给以下命令即可重算，无需再次跑卡。请用实际行号替换示例值。

```bash
python diagnose_static_overlap.py --analyze-only --k-lines 100,104-106 --v-lines 200,204-206
```

`summary.json` 中的 `uncovered_transfer_us` 是观察到的搬运区间并集减去与 Cube/Vector 活跃区间并集的交集。`all_mte2_observed` 还可能包含 Q 和其他 MTE2 搬运。`source_attributed_kv_observed` 只计入确认归属的 K/V 指令。统计使用采样轨道的共同时间轴，计算覆盖可来自不同核；暴露时间不能解释为同一核的依赖等待、整卡临界路径或可兑现的加速。若检测到指令上限或截断，`possible_truncation` 会标记为真，结果只描述捕获片段。

脚本无上传步骤。需要分享时，仅审核和分享 `local-profile-overlap/summary.json`。缺失管线、待映射或检测到截断时，脚本会写出已有摘要并返回非零退出码。采集流程待真机验证。

## 静态 4096×4096 的 V 预转置对照

```bash
python compare_mha_v_transpose.py
```

候选读取连续的 `[D, KV]` V 张量，直接将每个 KV 分块搬入原有的 `[D, block_kv]` L1 缓冲。K 路径、分块和三级流水线沿用基线。两版用同一份逻辑 Q/K/V 输入校验 PyTorch SDPA，候选的预转置和调用内转置两条路径都通过后才开始计时。

- `KERNEL_ONLY` 使用 `msprof_detail` 测设备内核延迟。候选使用提前准备好的 V，转置不计入该段。
- `END_TO_END` 使用逐调用同步的主机墙钟计时。两版均计入调用与同步，候选每次还会执行 `V.transpose(0, 1).contiguous()`，费用包含分配、拷贝和转置。该段模拟每次调用都需要转置 V 的场景。比较同一段内两版的配对加速比。

两个计时段各自按 AB/BA 顺序执行，默认各 8 对，每次测量预热 30 次、重复 500 次。可通过 `--pairs`、`--warmup`、`--repeat` 调整。候选编译、精度和性能待真机验证。

## 静态 4096×4096 的 Q 驻留对照

```bash
python compare_mha_q_residency.py
```

候选把 Q 从 L1 搬到 L0A 的操作移到 KV 循环之前。每个 Q 块只发出一次该搬运，供后续 32 个 KV 块复用。沿用原始 Q/K/V 布局和三级流水线。脚本先对照 SDPA，再交替跑 8 对 AB/BA 设备计时。

### 四组真机验收

2026-12-10 在 Ascend 950 上验证提交 `de76472`。Q 驻留 L0A 的默认启用范围是 Q 和 KV 均为静态 4096、Head dim 为 128 的 FP16 自动调度前向路径，使用原始 V 布局和普通输出。原三级基线可通过 `keep_q_in_l0=False` 或 `python test_mha_fp16.py --baseline --benchmark` 复测。

基线和默认路径的 **8 项 SDPA 校验全部通过**。每组两版报告的最大绝对误差和归一化最大误差均相同，归一化最大误差阈值为 `0.05`。

| 模式 | Q × KV | 最大绝对误差 | 归一化最大误差 | 基线中位延迟（µs） | 默认中位延迟（µs） | 配对中位加速比 | 配对延迟变化（默认相对基线） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 静态 | 4096 × 4096 | 5.53131e-05 | 0.000362790 | 54.507 | 53.352 | 1.0213× | −2.08% |
| 动态 | 4096 × 128 | 0.000298679 | 0.000312408 | 9.116 | 9.120 | 0.9994× | +0.06% |
| 动态 | 4097 × 128 | 0.000324726 | 0.000334359 | 8.972 | 8.976 | 0.9996× | +0.04% |
| 动态 | 4097 × 256 | 0.000258803 | 0.000261485 | 10.409 | 10.399 | 1.0002× | −0.02% |

静态默认路径在 8 对计时中全部更快，配对中位延迟降低 **2.08%**，达到 2% 门槛。三个动态用例均在 2% 回退容差内。延迟变化以每对的相对变化取中位数。

在 Ascend 950 上激活 TileLang 环境，从仓库目录运行以下命令。

```bash
python compare_mha_defaults.py
```

此命令验收当前默认派发。静态规格与上一版 PR #42 连续分核默认路径对照，动态规格与原动态路径对照。四组八项 SDPA 校验通过后，每组以同步墙钟交替跑 8 对无标记 AB/BA，每次测量预热 30 次、重复 500 次。计时包含派发、缓冲分配及合并。静态要求配对中位延迟至少降低 2%，动态允许最多增加 2%。任何一组超出性能门槛时，脚本返回退出码 1。

### 提前搬运 V 的对照实验

```bash
python compare_mha_early_v.py
```

两版均启用 Q 驻留 L0A，使用原始 FP16 输入布局和三级调度。候选把当前 KV 块的 V 搬运移到 QK 之后、softmax 之前，测试 V 搬运能否与 softmax 取得更多重叠。SDPA 校验通过后，脚本默认测 8 对 AB/BA，每次预热 30 次、重复 500 次。实际设备指令顺序和性能待真机确认。

该候选通过 SDPA 校验，8 对真机计时均慢于 Q 驻留基线，配对中位延迟增加 0.56%。

### 当前 Q 驻留路径的诊断

```bash
python compare_mha_early_v.py --aa
python diagnose_static_overlap.py --resident-q --output local-profile-resident-q
```

A/A 使用同一个 Q 驻留内核测两侧，得到同一设备上的配对计时波动。诊断用独立的 `-g` 构建追踪当前 Q 驻留路径，原始数据留在输出目录的 `raw/`。摘要额外报告同一 trace process 内 MTE2 与 Cube 活跃区间未重叠的时间，供检查全局时间并集可能掩盖的局部开销。该统计使用 trace 中的进程分组，未建立 Cube 与 Vector 的逐组对应关系。

### Softmax 双行融合实验

```bash
python compare_mha_fused_softmax.py
```

静态 4096×4096 的候选按两行读取交错分数，在同一个 SIMD 循环内完成缩放、更新行最大值、求指数和 FP16 概率打包。原三级 Q 驻留路径用两遍分数扫描，中间把缩放后的分数写回 UB。候选沿用在线归一化、概率布局和原始 Q/K/V 输入。脚本先校验 SDPA，再跑 8 对 AB/BA，以配对中位延迟降低 2% 为门槛。实际编译、精度和收益待真机验证。

双行融合通过 SDPA 校验，8 对真机计时均慢于 Q 驻留基线，配对中位延迟增加 2.95%。

### L1 概率块双缓冲实验

```bash
python compare_mha_p_buffer.py
```

Q 驻留基线的生成代码使用同一个 L1 概率块接收 Vector 侧写回，并等待 Cube 侧读走后再复用。候选将该缓冲的版本数设为 2，增加一个 32 KiB 的 FP16 概率块，测试能否重叠相邻迭代的写回和消费。两版均使用原始 softmax、FP16 输入和三级调度。脚本先校验 SDPA，再做 8 对 AB/BA，报告是否达到 2% 延迟降幅门槛。双缓冲的分配和同步待真机编译确认。

双缓冲通过了 SDPA 校验，8 对真机计时均更快。Q 驻留单缓冲和双缓冲的中位延迟分别为 53.344 µs 和 52.284 µs，配对中位延迟降低 1.96%。后续静态调优以双缓冲为实验基线。

### L1 概率块三缓冲实验

```bash
python compare_mha_p_buffer_depth.py
```

对照组使用两个 L1 概率缓冲，候选使用三个，增加 32 KiB L1 占用。实验检验第三个概率块能否延后缓冲复用，减少 Vector 写回与 Cube 消费之间的等待。脚本校验两版的 SDPA 输出，通过后执行 8 对 AB/BA。计时以双缓冲为参照，延用 2% 降幅门槛。

两版均通过 SDPA 校验。三缓冲在 8 对真机计时中均更慢，配对中位延迟增加 2.97%。双缓冲和三缓冲的中位延迟分别为 52.279 µs 和 53.848 µs。

```bash
python diagnose_static_overlap.py --p-buffers 2 --output local-profile-p2
python diagnose_static_overlap.py --p-buffers 3 --output local-profile-p3
```

两次采集使用相同的指令时间线设置。各自的 `summary.json` 会报告采样轨道上显式等待指令的区间并集，并给出有观测值的轨道数、中位数和最大值。空值表示该管线未观测到等待指令。该数据受采样覆盖和流水重叠影响，按轨道统计，不能相加当作整核等待。K/V 源码待映射时，脚本仍会写出这些统计。生成源码、原始 trace 和日志留在各自的 `raw/`。

已有上述两个采集目录时，可以离线对照 Cube 的 QK/PV 等待。

```bash
python analyze_cube_waits.py
```

脚本从生成代码追踪 Q 的 L1 和 L0A 地址，用它识别 QK 的 `asc_mmad`，并检查另一处 MMAD 是否可归为 PV。它只归类紧邻各 MMAD 之前、目的管线为 Cube 的同步等待。若生成代码需要人工复核，可用 `--p2-qk-lines`、`--p2-pv-lines` 和对应的 `--p3-*` 参数指定 MMAD 行号。

trace 缺少源码帧时，查看各自的 `raw/cube_wait_mapping.json`。如果 trace 记录了 PC 且本机有匹配的反汇编或调试行表，可用 `--p2-pc-map`、`--p3-pc-map` 提供本地 JSON 映射，例如 `{"0x1234": 250}` 表示该等待指令 PC 对应生成代码的第 250 行。行号需来自同一构建。缺少证据或映射冲突的事件计入 `unattributed`，其中也可能有其他同步等待。

脱敏结果写入 `local-profile-cube-waits/summary.json`，仅含计数、状态和各阶段等待区间的轨道中位数及最大值。根据两份采集各自的覆盖率和截断标记解读差异。源码、PC 和原始 trace 留在本地。脚本可在无 NPU 的 Python 环境运行。

### P2 的 UB 概率块三缓冲实验

```bash
python compare_mha_p_ub_depth.py
```

对照组和候选均使用两个 L1 概率槽，候选把 UB 概率槽从两个增加到三个。脚本先检查两份无标记生成代码的 UB/L1 槽位和交接同步，并在本地 `local-profile-p-ub-audit-*` 目录保存源码与交接条件、等待和通知的对照。能确认槽位和交接后，脚本校验 SDPA，再运行 8 对 AB/BA。若当前编译器生成的地址表达式无法识别，脚本在计时前退出并保留源码供核对。

### P2 的 V 片上转置实验

```bash
python compare_mha_v_l0_transpose.py
```

静态 4096×4096 上，候选将 V 的转置移到 L1→L0B 的拷贝，测试让 GM→L1 用原布局搬运能否改善重叠。两版均使用 Q 驻留和 P2 概率缓冲，沿用原始输入布局。脚本输出生成代码里识别到的 V 搬运模式，校验 SDPA 后运行 8 对无标记 AB/BA。性能判定使用配对中位延迟 2% 降幅门槛。

### P2 的 Q 分块几何实验

```bash
python compare_mha_q_tile.py
```

静态 4096×4096 上对照 128 行和 64 行的 Q 分块。两版均使用 P2 和 128 列 KV 分块。候选把每个 Vector 子核的行数从 64 减到 32，保留单次 SIMD 读所需的行状态存储，并只更新有效行。64 行块把逻辑 Q 块数从 32 增至 64，预计会重复更多 K/V 搬运。实验检验更小的 Cube/Vector 工作块能否抵消这部分成本。脚本先校验 SDPA，再做 8 对无标记 AB/BA，使用 2% 配对中位延迟降幅门槛。

### 保持分块的双路 Split-KV 实验

```bash
python compare_mha_split_kv.py
```

这是固定全量 Split-KV 的对照实验。两版均使用 128×128 分块和 P2。候选把每个 Q 块划为两个各含 16 个 KV 块的任务，总共 64 个逻辑工作组，并用每行的 log-sum-exp 合并 FP32 部分结果，中间输出约 4 MiB。

CANN SectionStreamK 优先分配整 batch 和整行，配额边界落在行内时才按 KV 块切分，并仅为跨核行生成合并任务。当前静态 4096×4096 有 32 个等成本的 Q 块。如果可用 AIC 为 32 个，P2 的整块映射已经均衡，该策略会保留全部完整 Q 块。 [CANN FlashAttention 负载均衡设计](https://gitcode.com/gitcode_lijd/ops-transformer/blob/ci/attention/flash_attn/README.md#4-负载均衡sectionstreamk)

脚本先用 SDPA 校验完整输出，再跑 8 对无标记 AB/BA。两版都使用同步墙钟计时，候选的 PyTorch NPU 合并在计时范围内。2% 门槛按本轮配对端到端延迟计算。

### 根据 Cube 核数选择 P2 调度

```bash
python compare_mha_auto_balance.py
```

编译入口从输入所在设备的 `cube_core_num` 选择调度。28 核时，每核先处理一个完整 Q 块，再从剩余 4 个 Q 块中处理一个 KV 片段。每个余块由 7 核分担，KV 块数为 5、5、5、5、4、4、4。每核共处理 36 或 37 个 KV 块，并且只归约最后 4 个 Q 块的部分结果。其他核数使用整块 P2。两条路线均使用 128×128 分块。

脚本打印核数和所选路线，用 SDPA 校验，再以同步墙钟做 8 对无标记 AB/BA。候选计时包含 NPU 合并和输出拼接。28 核混合任务的 TileLang 编译及性能待真机验证。

### 按 PR #42 的连续任务区间分核

```bash
python compare_mha_pr42_balance.py
```

静态 4096×4096 的候选把 Q 块和 KV 块展平，按当前设备的 Cube 核数等分连续任务区间。28 核时，每核分到 36 或 37 个 KV 任务。区间跨越 Q 块时，只为跨核 Q 块合并两份部分结果。合并由单个 TileLang kernel 完成，沿用 P2 的 FP16 输入、128×128 分块和 QK 实现。整块可均分时使用 P2。 [TileLang Ascend PR #42](https://github.com/yangsichan/tilelang-asc/pull/42)

脚本先做 SDPA 校验，再以同步墙钟做 8 对无标记 AB/BA。候选计时包含合并 kernel。静态编译、精度和性能待真机验证。

默认 FP16 入口沿用 PR #42 的短 KV 派发条件。KV 长度 ≤256 的动态输入使用原动态直接输出路径。28 核下，静态 4096×4096 使用连续区间分核，完整 Q 块直接写最终输出，日志显示 `pr42_direct_full_q`。Q 块可整块均分或 Q 块数不足时也直接输出。动态路径按设备和核数缓存符号形状内核。QK 沿用现有 Q×Kᵀ 实现。

#### 28 核真机验收

2026-12-11 在 28 核 Ascend 设备上验收提交 `1cb58ea`，四组共 **8 项 SDPA 校验全部通过**。静态基线为 P2，动态基线为原动态直接输出路径。表中误差为 SDPA 校验报告的归一化最大误差，阈值为 `0.05`。

| 模式 | Q × KV | 默认派发 | SDPA 误差（基线 / 默认） | 基线中位延迟（µs） | 默认中位延迟（µs） | 配对中位加速比 | 配对延迟变化 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 静态 | 4096 × 4096 | `pr42_contiguous` | 0.000362790 / 0.000343634 | 58.793 | 44.976 | 1.3071× | −23.49% |
| 动态 | 4096 × 128 | `whole_q` | 0.000312408 / 0.000312408 | 16.183 | 16.417 | 0.9854× | +1.48% |
| 动态 | 4097 × 128 | `whole_q` | 0.000334359 / 0.000334359 | 16.138 | 16.377 | 0.9852× | +1.51% |
| 动态 | 4097 × 256 | `whole_q` | 0.000261485 / 0.000261485 | 17.782 | 18.031 | 0.9855× | +1.47% |

每组以同步墙钟跑 8 对无标记 AB/BA，每次测量预热 30 次、重复 500 次。端到端计时涵盖派发、缓冲分配和所需的合并。静态延迟降低 **23.49%**，三个短 KV 用例均在 **2% 回退容差**内，四组性能验收全部通过。

在 28 核设备上激活 Ascend TileLang 环境，从仓库根目录运行以下命令。

```bash
python compare_mha_defaults.py
```

#### 完整 Q 块直接输出实验

```bash
python compare_mha_direct_full_q.py
```

在 28 核静态 4096×4096 上，以已验收的默认派发为基线。候选让 8 个完整 Q 块写最终输出，合并 kernel 只处理 24 个跨核 Q 块。按 FP32 元素数估算，8 个完整块少写和少读各 512 KiB 的部分结果，并省去这些块的 LSE 计算。候选沿用 P2 的 QK 路径。脚本先做 SDPA，再做 8 对含合并与输出视图开销的无标记 AB/BA，按配对中位延迟降低 2% 判定。

2026-12-11 在 28 核真机上以 `103f6f2` 完成上述对照。两版均通过 SDPA，归一化最大误差均为 `0.000343634`。基线和候选的端到端中位延迟分别为 44.694 µs 和 43.012 µs，8 对均更快，配对中位加速比为 1.0262×，延迟降低 **2.55%**。候选已接入 28 核静态默认派发，整套复验使用 `python compare_mha_defaults.py`。

### 与 CANN 融合注意力对照

```bash
python compare_mha_cann.py
```

调用 `torch_npu.npu_fusion_attention` 作为 CANN 标杆，使用 BNSD、单 batch、单 head、FP16 输入、head dim 128、无掩码、无 dropout。规格包含当前四组以及 Q/KV 等长的 8192、16384、32768、65536。只有原 4096×4096 用静态入口，其余用动态默认入口。

每组先比较完整输出，再用包含首尾的 8 行 CPU FP32 SDPA 独立校验 CANN 和默认路径。默认 8 对 AB/BA，每次测量预热 10 次、重复 50 次。使用同步墙钟，默认路径的计时含所需的合并。CANN 保留原生 FP16 输出，当前实现输出 FP32，仅在校验时转换 CANN 输出。配对加速比为 CANN 延迟除以默认路径延迟。设备或软件栈拒绝某个规格时，脚本将该组报告为失败并继续尝试其余规格。

长序列诊断使用 `python compare_mha_cann.py --profile-long`。该模式只跑 16K、32K、64K，保留校验和端到端对照，并额外输出 `DEVICE_PROFILE` 脱敏行。设备时间是每次调用内各设备任务耗时之和，包含所需的合并。管线计数器是工具返回的周期占比汇总，可用来对比执行组成。设备任务之和与同步墙钟各有自己的计时口径。

`python compare_mha_cann.py --profile-stages` 单独跑 64K，在同一次默认路径调用中采集前向和合并的设备任务耗时。脚本根据任务名归因，并检查每次采集的任务数量。结果写入 `local-profile-cann-stages/summary.json`，原始 profiler 文件留在 `raw/`。重跑可用 `--profile-output` 指定新目录。

`python diagnose_cube_stages.py --long-forward --output local-profile-cube-64k` 在 28 核上仅采集 64K 动态前向。默认在每个 Cube 轨道按各阶段的执行顺序标记第 12–19 次（从零计数），分别汇总 QK 和 PV 的 MMAD 前依赖等待及 MMAD 区间。各轨道起始的 Q/KV 位置由连续分核区间决定，因此这里比较的是每核局部执行窗口。只在四类标记都完整的 Cube 轨道上统计。插桩有额外开销，结果用于归因。摘要写入输出目录的 `summary.json`，源码和原始 trace 留在 `raw/`。

### 用 Cube 阶段标记对照 P2/P3

```bash
python diagnose_cube_stages.py
```

在支持 `msprof op --aic-metrics=Default,PipeTimeline` 和 `bisheng::cce::mark_stamp<PIPE_M>` 的 Ascend 950 环境运行。脚本分别启动 P2 和 P3 的诊断构建，通过 TileLang 设备源码回调在 AIC 段中放置标记。每个 QK/PV 阶段有两个区间，分别围绕紧邻 MMAD 的 Cube 依赖等待指令和 MMAD 指令。区间长度包含标记和指令发射的开销。更早的等待以及其他管线的等待不在这些区间内。

默认只标记逻辑 KV 块 12–19。脚本从各自的 MMAD 循环守卫读取流水线偏移，让 P2/P3 的 QK 和 PV 对应相同的逻辑块。可用 `--window-start` 和 `--window-tiles` 调整窗口，重跑时用 `--output` 指定新目录。

摘要位于 `local-profile-cube-stages/summary.json`，包含每类区间的观测数量、完整 Cube 轨道数、每条完整轨道在该窗口内的合计耗时中位数和最大值，以及 P3 相对 P2 的中位数差。各类区间数与窗口块数一致的轨道才纳入耗时汇总。原始 trace、插桩源码和日志保存在 `raw/p2/` 和 `raw/p3/`。正式性能比较继续使用 `compare_mha_p_buffer_depth.py`。
