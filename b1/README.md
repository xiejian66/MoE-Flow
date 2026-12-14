# 六加二的运行路径

[项目首页](../README.md) · [长窗、消融与反例](../report/b1/README.md)

实测环境为 Linux、vLLM 0.34.0、PyTorch 2.14.0+cu130、SM89。主组用 0、3、4、5、6、7 号卡，启用 DP6 + EP6 与 allgather/reducescatter。副组按 2 → 1 排列，弱链路卡在第一阶段。每组最多 64 条序列，批内 token 上限 1,024，模型长度上限 8,192。编号是该次实验的 PCI 总线顺序，移植前需重新核对拓扑。

## 配置和对照

从仓库根目录执行以下命令只会输出两个引擎的参数、环境变量及路由模式。`MOE_MODEL` 指向本地已量化模型。启动参数使用当前虚拟环境，进程内补丁由 [sitecustomize](hooks/sitecustomize.py) 加载。`PYTHONPATH` 只应用于相应的引擎进程。

```bash
python3 b1/design.py --case B
python3 b1/design.py --case M
python3 b1/design.py --case M+J
python3 b1/design.py --case M+J+R
```

- A5 使用 [原生网关](../gateway/serve.py) 的 `static` 策略。请求 ID 的 SHA-256 前八字节按小端序转整数，模 4，前三个槽分给主组。B 使用 `backlog`，先比较等待首字的输入量，再比较活跃生成数。
- M 和 M+J 仍用 backlog。M+J+R 通过 [gateway_ext.py](gateway_ext.py) 接入同一网关。正式实验中分开的两个网关入口在公开版共用代理逻辑，未传入 guard 时保持原策略。公开版将标定兼容性检查移到了网关启动时。
- 发布目录保留引擎与网关模块、诊断代码和脱敏记录。部署锁、主机识别、模型、完整请求语料和启动编排依赖原环境。配置预览不启动服务，无法从时延 CSV 恢复原始提示。

### M 覆盖预填与解码混合批

[design.py](design.py) 只为 PP2 的 `prefill_cudagraph_capture_token_sizes` 在 128 之后加 152、160。以 128 个新输入 token 和 20 条各推进一步的旧流为例，148 个逻辑 token 可以落入 152 档。纯解码请求档位保持不变。[graph_events.py](graph_events.py) 记录逻辑行数与实际图尺寸，避免在提交路径读取 GPU 数据。

### J 减少采样回传等待与专家计算的重叠

双卡第一阶段纯解码图中，W13 和 W2 的设备耗时占比分别为 48.88% 和 24.91%。节点追踪还观察到采样回传的广播与专家计算重叠。广播块使用 96,384 字节共享内存，同一 SM 剩余空间不足以再放一个需要 32,768 字节的 Marlin 块。

隔离回放中，保持广播不动，将原生计算网格从 102 块改到 99 块。提前接收时专家整链 120/120 个配对加快，无广播时仅 23/120 加快。这个交互支持资源竞争解释，尚未直接测出每个 SM 的驻留。99 块方案在 409,600 个同序输出元素中有 67 个 BF16 位差，最终保留原生网格，只调整接收时机。

[pp_ready.py](pp_ready.py) 把控制通知和 NCCL 数据分开处理。

1. 两端检查 vLLM 源文件哈希、拓扑和广播条件。启动阶段、混合预填、免反馈、连续纯解码的前两步维持原路径。
2. 第二阶段在原广播流记录 CUDA IPC 事件，以本机 Unix 数据报通知第一阶段。消息带会话、步号、槽号、代次和批次摘要。
3. 第一阶段匹配成功后，在接收流上插入事件依赖。等待通知的主机预算为 3 ms，调度唤醒可能略晚。超时沿用原生接收，消息数、载荷、组别与先后顺序不变。已经提交的广播不会重试。
4. 共八个槽，接收端越过等待后回执，发送端确认事件完成后才复用。故障路径和延迟报文可用 [Linux 测试](test_ready.py) 验证。

### R 约束一次请求的改派风险

[routing.py](routing.py) 只在 backlog 原本选择副组、主组有一条短输入待首字、副组无待首字且活跃流更多时考虑改派。正式组合使用相同引擎上的独立开发窗。在符合条件的决策中以 25% 概率尝试主组，排除前 20 秒，以 180 秒为界拆分两段。每个状态分桶在每段、每个去向都需要至少 20 个样本。两段完成时间收益都须超过漂移量，主组首字 P95 不能超过 250 ms，已有流间隔风险最多增加 10%。

`fit(labels(folder), route_id(session, cfg, "pp2"), extended=True)` 从开发窗的网关和客户端日志标定。`session` 应绑定本次开机、硬件、引擎配置与构建。`gateway_ext.py CONFIG LOG --session SESSION` 读取 JSON，字段含 `mode`、`port`、`replicas`。`probe` 采样，`shadow` 只记录建议，`active` 执行改派。后两者还需 `table` 和标定时的 Unix 秒数 `created`。启动前核对当前会话、标定年龄和样本要求，不跨机器复用旧表。

运行时只覆盖 127/128 → 256 的指定流式请求。指标超过 3 秒、存在排队或抢占、KV 使用率达到 85% 等情况均回到 backlog。改派至少间隔 1 秒，前一次改派未收到首字时暂停新的改派。

## 研究分支

- [预填策略](prefill/policy.py) · [调度器](prefill/scheduler.py) · [步级复核](prefill/audit.py) · [双卡切片](pphalf.py)
- [六卡打包](ep_dispatch.py) · [归约](ep_reduce.py) · [集合通信计时](ep_timing.py) · [双卡边界协议](transport/protocol.py)
- [W4A16 CUDA](kernel/down.cu) · [变体生成器](kernel/variants.py) · [分派与回退](kernel/runtime.py) · [设备计数](kernel_counter.py) · [数值与图重放测试](kernel/bench.py)

手写 W2 面向 SM89 上的 Marlin uint4b8、分组大小 128、K=768、N=2048。每个 warp 处理 8 条已排序路由和 64 个输出通道。按打包顺序提取 4 位值，用 BF16 成对反量化，经 `mma.sync.m16n8k16` 在 FP32 中累加，按原生顺序先舍入再乘路由权重。跨步变体在设备侧读取有效块数。最终组合禁用自定义 W2、EP6 合包及额外预填切片。

## 本地检查

在 Linux 上从仓库根目录进入 `b1`。基础配置与路由测试用标准库，部分算子与传输测试需要 PyTorch、NumPy。HTTP 回环测试需要 aiohttp。最后一项用实际的 vLLM 0.34.0 源码，路径指向含 `v1` 的包目录。

```bash
cd b1
python3 -B -m unittest discover -s tests
python3 -B -m unittest transport.test_transport transport.test_deferred prefill.test_prefill kernel.test_kernel
python3 -B test_gateway.py
python3 -B test_ready.py --source "$VLLM_PACKAGE"
```

安装 CUDA 工具链后，`python3 kernel/compile_check.py --nvrtc "$NVRTC_LIB"` 可离线生成 SM89 CUBIN。`bash kernel/build.sh` 构建共享库。`python3 -m kernel.bench --gpu` 需要一张空闲 SM89 卡、匹配的 vLLM 与编译环境，会重新生成数值证明。双卡独立检查使用 `torchrun --standalone --nproc-per-node=2 verify_ready.py --out runs/ready-check`，需要恰好两张可见的空闲 GPU 和新的输出目录。这些检查均不替代完整的服务复测。
