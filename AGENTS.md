# AGENTS.md

## 1. 仓库概述

- **项目**：DeepEP 1.0.0 版本线（MoE 专家并行通信库：dispatch/combine all-to-all）向
  Mars HTHPCC 软件栈的源码移植。仓库名 `deep-ep-mars`（上游仓库名 DeepEP 全小写连字符化）；
  wheel 包名保持上游 `deep_ep` 不变。
- **内部版本线**：上游版本谱系 1.0.0（初始提交，2025-02）→ 1.1.0（Ampere）→ 1.2.x →
  2.x（EPv2，NCCL 化）。本仓移植对象为 **1.0.0 线**：以 GPU 厂商公开发布的 DeepEP fork
  （main 分支）为蓝图——该 fork 基于上游初始提交，仅含文档/图片更新与 3 行 NVSHMEM 环境变量
  调整，**无任何平台专有符号**；上游 1.0.0 线末提交（2025-06）保留作语义参照。
- **交付架构（重要）**：上游的**设备侧 IPC 队列通信架构在本硬件上被实证为不可行**
  （见 §5.0 平台发现——设备侧自旋信令在 Mars HTHPCC 上死锁，属运行时语义约束而非移植
  缺陷）。本仓交付 **torch.distributed（HCCL 后端）编排式**等价实现：`get_dispatch_layout`
  保留设备内核（本地计算，已验证）；dispatch/combine 的跨卡通信在 **Python 层**
  （`deep_ep/buffer.py` 的 `_orchestrated_dispatch`/`_orchestrated_combine`）经
  torch.distributed 编排——尺寸交换用 `all_gather_object`，payload 用 `all_to_all_single`
  （uint8 字节流），打包/解包/归约用 torch 算子。布局契约（按源 rank 分组、组内 token
  升序、rank_prefix_matrix 为 [src][dst] 包含前缀矩阵）与上游 intranode 对齐。
  上游设备侧队列内核（intranode.cu/runtime.cu）的 warp-64 移植版曾完整构建并用于平台发现
  验证，评估后移出交付树（评估证据全量保留于 §5.0）；一个原始 hccl* C++ 传输层尝试
  （hcclAllGather + hcclAllToAllv 直连 torch 缓冲）因 §5.1 第 10 条所述原因放弃。
- **Mars 版本标识**：`deep_ep1.0.0-hpcc3.10.2.6`（wheel 本地版本段；setuptools 对 wheel
  文件名做 PEP 427 规范化后呈现为 `deep.ep1.0.0.hpcc3.10.2.6`，`pip install` 实测可解析）。
- **目标栈**：Mars HTHPCC（htcore 架构（htcore1000 / htcore1500；编译目标
  `-offload-arch native`）。跨卡通信原语：HCCL（`/opt/hpcc/include/hccl.h` + `libhccl.so`，
  经 cu-bridge 生态链接）；设备 IPC 句柄（`hcIpcGetMemHandle`/`hcIpcOpenMemHandle`）保留用于
  缓冲共享基础设施（HCCL 路径不依赖其做信令）。
- **分支布局**：`main`（基线）+ `1.0.0`（版本分支），孤儿单提交发布，tag `v1.0.0`。

## 2. 迁移规则与工具

- 本包**未使用** `mars-hpcc-convert` 技能自带的命名转换 CLI：厂商 fork 与上游源码均无任何
  平台前缀符号（grep 全树零命中），移植性质是「CUDA/NVSHMEM → Mars HTHPCC 能力适配」而非
  命名换皮。
- 设备侧内核的 warp-64/内建替代适配规则（评估阶段产物）以 `Mars adaptation` 注释标记，
  方法论见本地技能 `mars-hpcc-offline-build` 与 `mars-hpcc-gpu-specs`（不随仓推送）。

## 3. 目录结构

```
deep_ep/            Python 包：Buffer（含 _orchestrated_dispatch/_orchestrated_combine
                    ——torch.distributed/HCCL 编排核心）、EventOverlap、Config 重导出
csrc/
  deep_ep.cpp/.hpp  C++ 运行时：Buffer 构造/IPC 同步/设备查询；intranode_dispatch/combine
                    为 API 兼容存根（编排在 Python 层）；internode/低延迟方法为明确报错存根
  config.hpp        Config（通道分块参数 + NVL 缓冲尺寸估算；成员已绑定 Python 属性）
                    与低延迟布局估算（纯计算保留）
  event.hpp         torch::Event 封装（事件重叠；inline 防 ODR）
  kernels/
    configs.cuh     常量与 torch 宏解禁（NVSHMEM/IBGDA/FP8 头已移除）
    exception.cuh   主机/设备断言
    utils.cuh       访存原语层（warp-64 适配版；交付路径仅用其 cell_div/align 等纯函数）
    buffer.cuh      缓冲区指针推进工具
    launch.cuh      启动配置与 rank/dtype switch 宏
    layout.cu       get_dispatch_layout 计数内核（自上游 internode.cu 迁出，无 NVSHMEM 依赖）
tests/
  test_smoke_layout.py  单卡冒烟：Buffer/IPC 句柄/布局内核对拍
  test_intranode.py     双卡 dispatch/combine 正确性门禁（含 torch 参考实现；启动错峰）
  utils_mars.py         init_dist/bench/calc_diff
setup.py            torch CUDAExtension 构建（无 NVSHMEM；链接 libruntime_cu）
```

## 4. 构建指南

环境变量（cu-bridge 工具链口径）：

```bash
export CUDA_HOME=$HOME/fa-cudir            # cu-bridge 包装目录（bin/nvcc -> cucc -> htcc）
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16                          # 与其他构建任务并发时错峰
export TORCH_CUDA_ARCH_LIST=9.0             # cu-bridge 接受 gencode 标志；实际目标由工具链解析为 native
```

构建：`python setup.py bdist_wheel`（Python 3.12 + Mars 版 PyTorch 2.13 venv；
构建依赖 setuptools/wheel/ninja）。产物：`dist/deep_ep-1.0.0+deep.ep1.0.0-hpcc3.10.2.6-*.whl`。

链接要点：`-lruntime_cu` 显式入 NEEDED（规避 libtorch_cuda 链接闭包缺 runtime 的 dlopen
问题）。扩展本身不直接链接 libhccl——跨卡通信经 torch.distributed（HCCL 后端）在 Python
层完成（§5.1 第 10 条）。

安装到隔离 venv（**严禁**装进构建用 venv）：

```bash
python -m venv --system-site-packages ~/venv-deepep
# 继承构建 venv 站点包（.pth 桥接，按机器既有惯例）
echo /path/to/build-venv/lib/python3.12/site-packages > ~/venv-deepep/lib/python3.12/site-packages/_fa_venv.pth
pip install --no-index --no-deps dist/deep_ep-*.whl
```

## 5. 已知问题与规避

### 5.0 平台发现（重大，全批次适用）：设备侧自旋信令在 Mars HTHPCC 上不可行

**结论**：任何依赖「设备内核跨 GPU 自旋轮询 IPC 映射内存标志」的通信协议（DeepEP 队列、
FIFO barrier、自旋锁等）在本硬件栈上**原理性死锁**。这是 hc_runtime/硬件的运行时语义约束，
**非移植缺陷**——厂商同款 kernel 在 Mars 上同样会遇到。

**机制**（minimized 探针矩阵实证）：
1. 对端写经 IPC 映射传播到本端内存存在**传播延迟**（实测 ≤200ms 量级可覆盖）；
2. 缓存行在**内核边界**刷新；**单内核内**一旦读端缓存了某行，对端后续写**永远不可见**
   ——htcc 无任何真正 bypass 缓存的读原语（`__ldcv`/`__ldcg` 在 htcc 头中即 plain deref；
   volatile 解引用同；`atomicAdd_system` 读另有陈旧视图问题）；
3. 接收端队列协议必然「先缓存轮询行、后等对端写」→ 永久死锁（内核自带 ~100s 周期超时
   trap 兜底，表现为超时而非挂死）。

**证据链**（真机 Mars GPU ×2，SDK 3.10.2.6）：
- DeepEP 式 FIFO barrier（双侧 `atomicAdd_system`/`atomicSub_system` 信号）+ 四种轮询读
  flavor（atomicAdd_system/plain atomicAdd/volatile deref/plain deref）——全部超时；
- 单槽信令时序依赖：对端写**先于**读端内核首读落地 → 可见；**并发**（读端先缓存）→ 永久
  不可见；
- 陈旧恢复矩阵 20/20 RECOVERED：读端 touch 行 → 对端写（plain/`__stwt`/`__stcg`/
  atomicExch_system 全 flavor）→ 200ms 后读端**新内核**重读（全 flavor）→ 全部恢复新值
  ——证明机制 = 内核边界刷新 + 传播延迟，单内核自旋 = 永久陈旧；
- 附带发现：`atomicAdd_system(ptr, 0)` 读对端写在某些上下文呈陈旧视图（plain `atomicAdd`
  正常）——系统作用域原子读不可靠。

**影响面**：任何跨 GPU 自旋信令 kernel 均适用。Mars 上的跨卡同步应使用：HCCL 集合/点对点
（主机侧编排，本仓交付路径）、`hcStreamSynchronize`/事件、或主机侧轮询 + D2H 拷贝。

**运维经验（HTKW queue block timeout）**：多进程 CUDA 负载启动期可能复现
`[htkwCreateQueueBlock] ioctl create queue block timeout, gpu_id:<垃圾值>` ——**驱动级瞬态
竞争态，重试机制可自愈（实测 ~5 分钟）**。遇此错先等重试自愈，勿急 reset/kill 无关进程；
持续数小时以上者多叠加显存泄漏（需用户侧清理）。缓解：多进程测试加启动错峰
（`time.sleep(local_rank * N)` 错开上下文创建）。

### 5.1 工具链与移植层

1. **htcc 拒绝 `__global__` 内核可达代码中的内联 PTX**（`asm("trap;")` 报 "too few
   operands"、`fence.acq_rel.*`/`bar.sync` 报 "invalid instruction"，仅在 Kernel 实例化
   路径触发；独立 `__device__` 函数内的相同 asm 可宽松通过——**编译探针若只测独立设备
   函数会产生假阴性**）。替代：trap→`__trap()`；fence→`__threadfence*` 家族；命名栅栏→
   共享内存软件栅栏或主机侧同步。
2. **warp 宽度 64**：32-lane 掩码/步长静默算错。shuffle 用 `0xffffffffffffffffULL` +
   `width=64`；归约 6 步（32→1）；`get_lane_id()` 用 `threadIdx.x % 64`（`%laneid` 被拒）。
3. **64 位指针内联汇编约束 `"l"` 被拒**（htcc asm 约束仅 32 位整型）：指针型 PTX 原语改
   内建（`__ldcv`/`__stcg`/`__ldcg`/`atomicAdd{,_system}`；注意这些内建接受非 const 指针，
   const 入参需 `const_cast`）。
4. **宏内注释截断**：`#define` 续行中插入 `//` 注释会断裂宏定义——注释置于宏外。
5. **HCCL 集合通信缓冲区必须是设备内存**：`hcclAllGather`/`hcclAllToAllv` 传 host 指针
   → HCCL 内核 ATU fault（"kernel causes atu address translation error"）。主机侧需要
   结果时：device tensor 接收 + `cudaMemcpy` D2H 回读。
6. **pybind11 `std::vector<uint8_t>` 参数不接受 Python `bytes`**：传 `list(bytes)`。
7. **torch `index_put_`/`copy_` 形状广播**：1-D 目标配 `[n,1]` 源会触发 `[n,n]` 广播错误
   ——dtype view 后显式 `view({n})` 收敛维度。
8. **setuptools 本地版本段规范化**：`+deep_ep1.0.0-hpcc3.10.2.6` 在 wheel 文件名中规范化
   为 `+deep.ep1.0.0.hpcc3.10.2.6`（PEP 427）；以 `pip install` 实测可解析为准（已验证）。
9. **单 rank 场景**：`num_ranks==1` 时 HCCL 通信器无意义——Python 层跳过通信器初始化。
10. **原始 hccl* 直连 torch 缓冲不可靠**（评估结论）：自管 hcclCommInitRank 通信器 +
    hcclAllGather/hcclAllToAllv 直接传 torch 张量指针，小消息 allgather 可通，但
    alltoallv 在 LL 协议内核上触发 ATU fault → SIGSEGV（LL 协议依赖对称/shmem 缓冲，
    torch 缓冲不满足；`HCCL_PROTO=simple` 环境变量亦未消除故障）。**torch.distributed
    （ProcessGroupNCCL→HCCL 后端）自行管理缓冲/协议，all_to_all_single + all_gather
    实测可靠**——交付路线因此定为 torch.distributed 编排。
11. **字节流字段提取的对齐约束**：扁平 uint8 缓冲按任意字节偏移切片后做宽 dtype 视图
    （byte→int32/int64/float32）要求存储偏移可整除目标宽度——先 `.contiguous()` 重打包
    再视图（编排层已如此处理；性能敏感场景可改为对齐记录布局免重打包）。
12. **rank_prefix_matrix 方向**：上游语义为 **[src][dst] 包含前缀矩阵**
    （`out_matrix.cumsum(dim=0)`，勿转置）；消费侧取本 rank 列/行时注意方向。

## 6. 验证状态

**取证注记**：厂商预编译 deep_ep wheel 不可得（本机 wheel 目录 + 厂商 docker 镜像 +
公开渠道三查均无）；移植蓝图 = 厂商公开 DeepEP fork + 上游 1.0.0 语义参照；验证轨道 =
移植产物 vs 纯 torch 参考实现（厂商 oracle 轨不可用，如实标注）。

**单卡冒烟**（`tests/test_smoke_layout.py`，真机实测，全部通过 ✅）：
- Buffer 构造 + `sync`（设备查询、缓冲分配、IPC 句柄生成、mapped-host MoE 计数器、32MiB workspace）；
- `get_local_buffer_tensor`（IPC 缓冲张视图）；
- `get_dispatch_layout` 内核 == 纯 torch 参考（4096 token × 16 专家 × top-8，逐元素相等）；
- 异步路径 + `EventHandle` 等待、`Buffer.capture()`。

**HCCL 通信原语双卡实证**（真机 Mars GPU ×2）：`hcclCommInitRank`（uniqueId 经
all_gather_object 交换）+ `hcclAllGather`（int32 尺寸向量）双卡跑通 ✅。

**双卡 intranode 门禁**（`tests/test_intranode.py`，真机 Mars GPU ×2，2026-12-20 实测，
**16/16 组合全部通过 ✅**）：
- 规模：4096 token × 7168 hidden × top-8 × 16 专家（2 rank × 8 本地专家）；
- 矩阵：{bf16, fp32} × {with/without top-k} × {async, sync} × {previous_event, 无}——
  16 组合全过；
- 校验项：`get_dispatch_layout` == 纯 torch 参考（逐元素）；dispatch 接收行数 ==
  全局参考；按源 rank 分组数据同一性（x = ones×(rank+1)，逐行校验）；每专家接收计数
  == 全局参考；top-k 本地索引范围/计数/权重掩码语义；combine 往返恒等式
  （combined_x / 途经 rank 数 == 原始 x，calc_diff < 5e-6）；combine top-k 权重归约
  （calc_diff < 1e-6）；
- 布局内核性能参考：0.117 ms（4096 token，单卡）；
- 运行条件：双卡各 1 rank、torch.distributed nccl 后端（HCCL）、启动错峰 8s/rank
  （规避 §5.0 运维经验所述驱动瞬态竞争）。

## 7. 已知限制/边界

1. **跨节点（internode）模式不可用**：上游基于 NVSHMEM（IBRC/IBGDA）；Mars 栈无 NVSHMEM，
   亦无一侧 RDMA 语义等价物。调用即抛明确错误。**诚实缺口**。
2. **低延迟模式不可用**：上游 low-latency 基于 NVSHMEM IBGDA 纯 RDMA + 隐式 FP8 转换；
   同上。**诚实缺口**。
3. **FP8/FP4 计算不支持**（量化门控）；dispatch 对 FP8 量化 token 仅做字节级透明传输
   （含 scale 缓冲），消费侧 FP8 计算不在本库范围。
4. **缓存句柄（cached handle）二次 dispatch 不支持**：HCCL 编排路径为主机侧同步尺寸，
   缓存句柄优化（避免 CPU 同步）不适用；调用抛明确错误。
5. **`num_worst_tokens > 0` 不支持**（同上原因，HCCL 路径必然 CPU 同步）。
6. **combine 归约 dtype 仅 BF16/FP32**（上游 `SWITCH_TYPES` 一致）；dispatch 载荷为字节
   搬运，dtype 不受限。
7. **性能谱与上游不同**：上游设备侧队列内核（SM 驻留自旋、NVLink 域细粒度流水）在本栈
   替换为主机侧 HCCL 编排（集合通信带宽路径、无设备侧自旋）——语义等价、延迟谱不同；
   小消息/低延迟场景劣势明显，大吞吐场景受 HCCL 带宽约束。未做参数调优。
8. **rank 数边界**：intranode 路径模板实例化 2/4/8 rank（与上游一致）；HCCL 路径受
   通信器秩数约束（≤ 实际卡数）。
9. **内核挂死无硬件看门狗**：本栈 `kernelExecTimeout=0`；测试脚本须外套 `timeout`。

## 8. 相关技能

- `mars-hpcc-offline-build` —— 离线真卡机构建/验证方法论（本包构建口径来源）
- `mars-hpcc-gpu-specs` —— Mars GPU 规格与 warp-64 移植规约
- `mars-hpcc-dev-hccl` —— HCCL 集合通信 API（**本包交付路径的通信基础**）
- `mars-hpcc-dev-runtime` —— hc_runtime API 参考（IPC/流/事件接口依据）
- `mars-hpcc-github` —— 仓库命名/README/AGENTS/发布规范
- `mars-hpcc-convert` —— 源栈→hpcc 命名转换 CLI（本包未触发：源码零平台前缀符号）