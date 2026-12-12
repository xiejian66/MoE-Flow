# Qwen 双卡 PP 边界

在远端项目根目录执行 `bash cuda/build.sh`。它使用交接包原始的 CUDA C++ 源码编译 SM89 库。两端使用同一份库与代码。`cuda/check_boundary.py --lib cuda/libboundary.so` 通过 Python 运行，检查独立字节参考、不同次序和长度的 batch、尾部 padding、空批、同一流上缓冲复用与 CUDA Graph replay。

## 接入

为双卡服务添加 `--worker-cls moe_pp_worker.BoundaryWorker`，保留 TP1、PP2，`PYTHONPATH` 含项目的 `cuda/`。两端同设 `MOE_PP_MODE=native|C0|C1|C2|C3`。C0 无损合包，C1 压 prefill 的 hidden，C2/C3 对全部 hidden 用同一 INT8 协议，分别运行分离与融合 kernel。残差全程为 BF16。

vLLM 0.34.0 的 GPU Worker 在 `execute_model` 等待上步发送完成、运行模型、调用 PP group 的 `isend_tensor_dict`。模型实际生成的 `execute_model_state.input_batch` 提供 `query_start_loc_np`、每请求 prefill 总长与已处理长度。C1 按行范围确定哪些 hidden 可量化，padding 保持 BF16。相邻的原始行和压缩行组成一个可由现有 CUDA kernel 编码的段。所有段写入同一 device payload，段列表随原生 CPU 元数据传递。C2 与 C3 在线路上的字节相同。接收端在原生通信 handles 完成后的 lazy postprocess 才解码，先还原张量，再向模型提供源行序的 hidden/residual。

不支持的 dtype、形状、额外字段沿用原生字典通信。C1 对无法验证行序的 batch 回退，包含 speculative/PCP。服务的采样 token 回程沿用原生 broadcast。分配 wire 时沿用 PyTorch caching allocator 与原生 isend 对 tensor 的保活，跨步重用受原 worker 的 wait 保护。

## 取证

诊断轮令 `MOE_PP_TRACE_DIR` 指向该 run 的独立目录，逐步记录请求与行数、行序、段表、回退、GPU 负载字节和实际 device tensor 消息数。CPU 元数据、返回控制信息、传输协议开销独立于这个字节数。单独打开 `MOE_PP_SAMPLE_DIR` 可截取第一批真实 prefill、decode 与 mixed 的两个 BF16 输入。采样同步 GPU 并写盘，应放在独立诊断轮。正式性能复测关闭这两个变量，各对照保持相同采集配置。

用两个物理 UUID 按 GPU 2、1 顺序设置 `CUDA_VISIBLE_DEVICES`。从相同激活回放，使用轮内交错、两端 CUDA Event 的较慢值：

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 cuda/replay_link.py \
    --sample runs/RUN/samples/BATCH.pt --out-dir runs/NEW-RUN
```

省略 `--sample` 会运行固定种子的交错合成批。该脚本核对每个模式收到的包和 BF16 参考，并把原始窗口时长写入 `replay.json`。它衡量两端编解码及 NCCL 数据发送，服务端盈亏仍需同负载的逐项端到端运行与质量结果。

## 任意行序的单次融合启动

`MOE_PP_BACKEND=segments` 使用交接包 kernel，每个连续段各发起一次编码或解码。`MOE_PP_BACKEND=bitmap` 使用 `row_boundary.cu`。每个 bit 表示一行是否量化，每个 32 行字记录之前已有的量化行数。对物理行 r，`offset = r × 8192 − compressed_before(r) × 2016`，其中 `compressed_before` 由字前缀及 `__popc` 得出。原行序直接写入连续发送包。C1 与 C3 在同一形状分别只改变行掩码，单个 4096 行块的 pack 和 unpack 次数相同。更大的 batch 按 4096 行切分。

每端收到 CPU 元数据后按段表构建自己的 768 B CUDA 参数并缓存最近 128 种布局。参数按值传给 kernel；真实 Gloo 元数据和 NCCL payload 另有计数。GroupCoordinator 回放包含两端参数提交、行序分类、临时分配及同步等待，并额外保存首次构建时的一次单步时长。服务中 codec 在模型 CUDA Graph replay 外执行；直接 kernel 的捕获重放针对固定行映射。可用 `check_bitmap.py --legacy-lib ... --bitmap-lib ...` 对照旧实现，覆盖 31/32/33、4095/4096/4097 和 8200 行。

## C4 校准

用 `python cuda/select_wire.py bench.log repeat.log replay.json` 可重算各批形的延迟排序。开发质量与服务对照完成后，在 eligibility JSON 的 `quality_runs` 填入可采用固定策略各自的质量 run ID，在 `fixed_parent` 和 `parent_run` 填入最强已测固定配置与 run ID。用 `--eligibility FILE --freeze POLICY.json` 加上**真实激活**回放得到的 replay.json 列表，为每个相同行序选出合格策略中各次运行中位耗时的中位数最低者。策略文件保留所有校准来源 SHA。两段进程设 `MOE_PP_MODE=C4 MOE_PP_POLICY=/absolute/path/POLICY.json`。未见过的批形使用固定父配置，真实行序无法获取时回退到原生。

开发诊断的 `MOE_PP_SAMPLES_PER_PHASE` 控制每个阶段（prefill、decode、mixed）截取多少种不同布局，默认 1。开启 PP trace 时记录每请求的 query offsets、scheduled rows、prefill 长度与已处理位置。离线执行 `python cuda/summarize_pp.py runs/RUN/pp-rows/pp-0-PID.jsonl`，逐请求重建行相位、核对尾部 padding 和 device payload，统计 C4 命中。核验失败会明确给出步号。

## 实际 vLLM 通信路径

`bash cuda/probe_group.sh RUN [--sample runs/OTHER/pp-samples/BATCH.pt]` 使用已安装 vLLM 的 GroupCoordinator、Gloo 元数据、NCCL 数据发送与接收、AsyncIntermediateTensors 的延迟解码回调及模型侧输入复制。记录每个窗口两端较慢的墙钟时间，将 profiler 采集另放在最后一轮。它省略模型计算与采样回程。可用原生 A5 的 `return-1-*.jsonl` 核对实际采样回程的请求、控制包和字节。

Kineto 记录可用 `python cuda/trace_pp.py --stages PP0.pt.trace.json PP1.pt.trace.json` 在同主机、同一轮两阶段的共同 GPU 活动窗口计算真正重叠的时间；输入顺序对应两个真实阶段。输出分别计算任意设备活动与剔除 NCCL、边界 codec、显式复制后的 kernel 活动。余下 kernel 也可能含框架控制工作。等待原因需结合依赖与请求轨迹。

在 A5 诊断轮给两个 PP worker 指定同一绝对路径 `MOE_PP_STAGE_DIR`。每个阶段在接收、解包与 staging copy 后，在模型前向或 graph replay 紧邻的前后记录一对 CUDA event。后台线程等待 event 并将同 stream 的跨度写入 `forward-阶段-PID.jsonl`，原生 token 回传和模型输入复制在跨度之外。该跨度含前向内部的设备依赖和可能的 launch 空隙。用同一请求的 ID、已处理位置、本步调度行数生成 batch ID，与物理 GPU UUID 一起落盘。

`python cuda/fit_stages.py RUN/pp-stage-events/*.jsonl --request-contains CALIBRATION_ID_PREFIX --out-dir NEW_DIR` 输出两段配对的原始时长和拟合。单请求、无已有上下文、纯 prefill 且两段各自 graph 模式一致的子集用于估计各段 ms/token。每个实测长度先求中位数，再求跨长度斜率的中位数。任一段无法识别正斜率时输出空结果。

同一个诊断服务的发送行序、收包和返回采样日志可与双端 CUPTI 消息逐步核对。在项目根目录运行 `python cuda/verify_service.py runs/诊断引擎ID 诊断客户端ID 新输出目录`。输出 `execution-proof.json` 列出每步请求 ID、实际 prefill/decode/padding 行数、跨卡配对后的消息字节数及编解码 kernel 时长。两个 rank 的 Process Group、Comms ID、Seq 共同定位一个消息。仅一个 rank 捕获到的窗口边缘消息另行计数。

运行 `python runs/C4-offline-ranking-01/plot_decode.py` 可以从交接包 `bench.log` 和 `repeat.log` 重画 1、16、64、128 行纯 decode 的 [两次独立实验曲线](../report/figures/legacy-decode-repeats.png)。曲线取窗口中位数，误差线标出全部窗口的最小值与最大值。原计时包括编解码和两端 P2P 等待，使用旧分段 kernel 和合成输入。实模通信表和五窗回放使用的后端、输入 SHA 和窗口种类在各自的运行记录中列明。
