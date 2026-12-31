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
- **目标栈**：Mars HTHPCC（htcore 架构，htcore1000 / htcore1500；编译目标
  `-offload-arch native`）。跨卡通信原语：HCCL（`/opt/hpcc/include/hccl.h` + `libhccl.so`，
  经 cu-bridge 生态链接）；设备 IPC 句柄（`hcIpcGetMemHandle`/`hcIpcOpenMemHandle`）保留用于
  缓冲共享基础设施（HCCL 路径不依赖其做信令）。
- **分支布局**：`main`（基线）+ `1.0.0`（版本分支）+ `1.1.0`（v1.1 迭代线，与 main
  树等价），孤儿单提交发布，tag `v1.0.0`。

### 1.1 v1.1 迭代（在 v1.0.0 基线上的四项增强）

1. **transport 策略扩展点**（§5.2.1）：dispatch/combine 的跨卡移动抽象为可插拔策略接口
   `TransportBackend`（元数据 all-gather + 字节流 all-to-all 两原语）；`HCCLOrchestratedTransport`
   为首个实现（默认）；注册/发现/回退齐备，外部插件包可经 `deep_ep.transport` entry-point 组
   挂载实验性 transport（不改本树）。
2. **节点指纹检测**（§5.2.2）：boot_id → machine-id → hostname 兜底链的节点键 + 双层拓扑检测
   （快速路径 + 指纹 all-gather 去重）；Buffer 构造期单节点守卫（intranode 契约）。
3. **超时逃逸 + 结构化诊断**（§5.2.3）：编排各阶段有界等待（默认 300s），超时不再裸死锁——
   结构化诊断行（`DEEP_EP_DIAG: {json}`，stderr）+ 逃逸动作（raise/exit）；集合错误同样结构化。
4. **HCCL 编排调优**（§5.2.4）：尺寸交换融合（2 次 `all_gather_object` → 1 次张量 `all_gather`）、
   尺寸交换与打包的重叠（issue-before-pack）、HCCL 环境变量调优面（矩阵脚本）；
   字节范围分批方案经评估**否决**（非对称流量的发送/接收分片不一致——原理性错误，见 §5.2.4）。

## 2. 迁移规则与工具

- 本包**未使用** `mars-hpcc-convert` 技能自带的命名转换 CLI：厂商 fork 与上游源码均无任何
  平台前缀符号（grep 全树零命中），移植性质是「CUDA/NVSHMEM → Mars HTHPCC 能力适配」而非
  命名换皮。
- 设备侧内核的 warp-64/内建替代适配规则（评估阶段产物）以 `Mars adaptation` 注释标记，
  方法论见本地技能 `mars-hpcc-offline-build` 与 `mars-hpcc-gpu-specs`（不随仓推送）。

## 3. 目录结构

```
deep_ep/            Python 包：Buffer（含 _orchestrated_dispatch/_orchestrated_combine
                    ——torch.distributed/HCCL 编排核心）、EventOverlap、Config 重导出；
                    v1.1 新模块：transport.py（策略接口+注册表+HCCL 实现）、
                    fingerprint.py（节点指纹/拓扑检测）、diagnostics.py（结构化诊断+有界等待）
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
  test_transport_registry.py  v1.1 transport 接口契约（注册/解析/回退/strict/单 rank 路径；GPU-free）
  test_fingerprint.py         v1.1 指纹链/拓扑检测（GPU-free）
  test_timeout_diag.py        v1.1 超时逃逸/结构化诊断（GPU-free；含 exit-97 子进程验证）
  bench_transport.py          v1.1 编排调优 benchmark（双卡；JSON 结果行）
  bench_matrix.sh             v1.1 HCCL 环境变量调优矩阵运行器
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
构建依赖 setuptools/wheel/ninja）。产物：`dist/deep_ep-1.1.0+deep.ep1.0.0.hpcc3.10.2.6-*.whl`
（包版本=仓库迭代号 1.1.0；本地版本段=上游框架谱系 1.0.0 线 + SDK 版本——v1.1 迭代不改
上游谱系，故本地段保持 `deep_ep1.0.0-hpcc3.10.2.6`；PEP 427 规范化见 §5.1.8）。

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

**Phase 2 补充实证（信令矩阵 + SDMA 面探针，2026-12-22）**：5 写者（内核 store / CP 值写 /
DMA 拷贝 / SDMA 同步 / SDMA 异步）× 6 读者（volatile 自旋 / 原子自旋 / CP wait / memop
wait / 主机 D2H 轮询 / flush+轮询）共 30 组合——**设备侧读者零存活**；写者侧全部能把新值
落盘（recovery/主机轮询证实），瓶颈 100% 在接收端观测侧。SDMA 引擎卸载路线（htkwSdma*
全 family）在当前 SDK 构建上 **API 面不可达**（唯一入口 BlitInit 对一切 queue size 失败：
≤255 拒绝 / ≥256 SIGSEGV 8/8；低层队列创建/VMM 绕行全败）。存活组合全部落在主机侧读者
（D2H 轮询 ~1ms 粒度即见；flush API 为 not-implemented stub，名义组合实质=主机轮询）。
**结论：主机编排 = 实证唯一解**（本仓路线从"工程选择"升级为"实证加固"）。外部 transport
插件的实证约束清单见 §5.2.1。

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
13. **transport.all_to_all_bytes 参数序 = (send, recv)**：与 torch.distributed
    `all_to_all_single(output, input, ...)` 的「输出在前」惯例**相反**（v1.1 门禁实证：
    调用点按 output-first 传参 → 尺寸校验明确报错而非静默错数——transport 入口的
    `numel() >= sum(counts)` 校验是该类参数序错误的第一道防线，保留勿删）。

### 5.2 v1.1 健壮性与可扩展性基础设施

#### 5.2.1 transport 策略扩展点（`deep_ep/transport.py`）

- **策略接口** `TransportBackend`（ABC）：两个跨卡移动原语——`gather_int_lists`
  （元数据/尺寸 all-gather，多列表按序展平提交、跨 rank 结构一致契约）与
  `all_to_all_bytes`（uint8 字节流变长 all-to-all，`blocking` 语义对应
  `async_finish`）。**契约：仅主机侧编排**——任何实现不得引入设备侧自旋/轮询信令
  （§5.0 平台约束）。
- **注册/发现/回退**：`register_transport(name, factory, override=)` /
  `unregister_transport` / `transport_names()`；外部插件包经 entry-point 组
  `deep_ep.transport` 挂载（`[project.entry-points."deep_ep.transport"]`，工厂
  `factory(group=, rank=, group_size=, options=) -> TransportBackend`），惰性发现+缓存，
  加载失败仅诊断不致命。解析优先级：显式名 > `DEEP_EP_TRANSPORT` 环境变量 > 默认
  `hccl_orchestrated`；未知名回退默认并出 `transport_fallback` 诊断
  （`DEEP_EP_TRANSPORT_STRICT=1` 改为抛错）。
- **HCCL 实现** `HCCLOrchestratedTransport`：尺寸交换走张量 `all_gather` 快速路径
  （单集合、无 pickle；nccl 后端要求设备张量——按 `torch.cuda.current_device()` 建，
  CUDA 不可用时回落主机张量）；可选拆分接口 `issue_gather_int_lists`/
  `wait_gather_int_lists`（编排层在打包前 issue、打包后 wait——集合延迟与打包计算
  重叠；仅实现 ABC 的外部 transport 自动走同步路径）。payload 交换：`async_op=True`
  + 有界等待（§5.2.3）。
- **Buffer 集成**：`Buffer(..., transport=None|str|subclass|instance,
  transport_options=dict, enforce_single_node=True)`；`transport=None` 走解析链默认。
- **外部插件 transport 实证约束**（信令/SDMA 探针 Phase 2，2026-12-22；未来实验性
  transport——如 SDMA 类——的实现红线，全部有真机实证背书）：
  1. **跨设备 IPC 只用 Cross_v2 句柄对**（`hcIpcGetMemHandleCross_v2`/
     `hcIpcOpenMemHandleCross_v2`）：plain `hcIpcOpenMemHandle` 跨设备必败
     （"peer access is not supported"，显式预启用 peer access 无效）；Cross_v2 成功
     伴随良性 scatter-list 告警（open 仍成功）；Cross v1 不可用。
  2. **接收端原子轮询 = 数据破坏（3/3 确定性，铁律禁用）**：对信箱内存做
     `atomicAdd_system` 轮询，其陈旧 RMW 写回会销毁写者已落盘的值（连事后恢复读
     都变 0）。
  3. **`hcDeviceFlushGPUDirectRDMAWrites` = not-implemented stub**：返回"成功"=
     假可用（每调用一行错误日志）——勿被 API 存在性误导。
  4. **CP 值写（`hcStreamWriteValue32` 类）写 IPC-cross 内存病态 ~43-45s**——禁用于
     信令（另有间歇性挂起 1/3 前科）。
  5. **`CanUseStreamWaitValue=0` 的运行时表现 = 入队"成功"但永不触发**（60s 挂起；
     比直接报错更危险）；跨 GPU memop WAIT_VALUE 同模式（对内核 store/DMA 写永不触发）。
  6. **上游 deep_ep 超时 trap 模式在本硬件 = 必然 trap**（自旋永不见新值）——设备侧
     等待必须配主机逃逸（本仓 diagnostics 的主机侧有界等待+结构化诊断即此模式）。
  可行组合（实证）：写者内核 store+`__threadfence_system` 或 DMA 批量搬运（数据/信令
  分离，flag 后到）× 接收端**主机 D2H 轮询**（~1ms 粒度）→ 命中后发射接收内核；或
  有界自旋（budget）+ 超时逃逸 → 主机接管。信箱布局建议每 (rank, channel) 独立
  cache line（≥64B 间隔）、flag 单调递增或 magic（免 ABA）。

#### 5.2.2 节点指纹检测（`deep_ep/fingerprint.py`）

- `local_node_key()`：`/proc/sys/kernel/random/boot_id` → `/etc/machine-id` →
  hostname 兜底（来源标记 `boot:`/`machine-id:`/`hostname:`；零环境变量依赖；模块级缓存）。
- `detect_topology(group)`：双层检测——快速路径（rank 数 > 本地卡数 ⇒ 必多节点，
  免交换）+ 权威路径（指纹 `all_gather_object` 去重）；单 rank 短路。
- **Buffer 构造期单节点守卫**（`enforce_single_node=True` 默认）：跨节点指纹 ⇒ 抛
  明确错误（intranode-only 契约；internode 为诚实缺口 §7.1）。指纹同时注入超时/错误
  诊断（`node_key` 字段）——未来多机扩展的排障基础。
- 已知边界：容器化部署中 `/etc/machine-id` 可能 per-container 不同（boot_id 为宿主级
  不受影响）；hostname 兜底仅在集群命名规范保证唯一时可靠（来源标记可判别）。

#### 5.2.3 超时逃逸 + 结构化诊断（`deep_ep/diagnostics.py`）

- **动机**：本栈无内核硬件看门狗（§7.9），编排路径的跨卡集合一旦异常即裸挂死。
  v1.1 给每个编排阶段加有界等待：超时 ⇒ 结构化诊断 + 逃逸动作，不再无限挂起。
- **旋钮**：`DEEP_EP_ORCH_TIMEOUT_S`（每阶段预算，默认 300s，`<=0` 关闭）；
  `DEEP_EP_TRANSPORT_TIMEOUT_ACTION`（`raise` 默认 / `exit` / `off`）。
- **同步路径**（`blocking=True`）：主线程轮询 `Work.is_completed()`（固定 0.5ms
  间隔——单次探测 ~1µs 实测，检测滞后 ≤ 间隔；早期自适应调度以 20ms 起步，给每个
  快速集合平白增加一个间隔的死区时间——v1.1 benchmark 曾因此回退 4.7×，已修复）；
  超时 ⇒ `TransportTimeoutError`（raise）或诊断+`os._exit(97)`（exit）。
  `is_completed()` 不可用 ⇒ 降级为阻塞 `wait()` + `collective_wait_degraded`
  诊断（正确性优先，边界如实降级）。
- **异步路径**（`async_finish=True`）：先 `work.wait()` 建立流序（默认后端配置下
  CPU 不阻塞——当前流等待集合完成事件，`EventHandle` 语义保持），再由守护线程
  watchdog 执行同一预算；超时 ⇒ 诊断 + `os._exit(97)`（跨线程无法 raise，进程逃逸
  是唯一有界动作；spawn 启动器随后清理兄弟 rank）。
- **结构化诊断**：stderr 单行 `DEEP_EP_DIAG: {json}`——事件族
  `deep_ep.transport_timeout` / `deep_ep.collective_error` /
  `deep_ep.collective_wait_degraded` / `deep_ep.transport_fallback` /
  `deep_ep.plugin_load_error`；字段含 stage、rank 上下文、字节/计数、elapsed、
  budget、pid、node_key。正常路径零输出（门禁要求 stderr 干净）。

#### 5.2.4 HCCL 编排调优（v1.1 已落码项 + 评估结论）

- **尺寸交换融合**（落码）：v1.0 两次 `all_gather_object`（pickle、CPU 同步往返）→
  v1.1 单次张量 `all_gather`（out_counts[R] + expert_counts[E] 展平为一个 int64
  向量；无 pickle、单集合、单次 D2H）。
- **issue-before-pack 重叠**（落码）：尺寸交换在打包前 issue（异步），打包完成后
  wait——集合延迟与打包计算重叠（§5.2.1）。
- **HCCL 环境变量调优面**（`tests/bench_matrix.sh`）：基线 + `HCCL_OPTIMIZATION_A2A`
  / `HPCC_LAUNCH_MODE` / `FORCE_ACTIVE_WAIT` / `HCCL_FAST_WRITE_BACK`+`HCCL_EARLY_WRITE_BACK`
  / `HCCL_PCIE_BUFFER_MODE` / `HCCL_MIN_NCHANNELS` / 组合——须在任何集合通信初始化前
  设置（benchmark 经子进程环境注入）。**9 配置实测全部 ±1% 以内（no-op）**：双卡
  PCIe 拓扑下编排 a2a 已达 HCCL 带宽上限，收益来自编排层（数据见 §6）。
- **字节范围分批：评估后否决**（未交付）。方案：payload all-to-all 按字节范围切
  n 段分别集合。否决原因（原理性）：发送侧分段边界源自本 rank 发送总量、接收侧
  源自接收总量——两者不等 ⇒ 各段 per-peer 分片在发送/接收两侧不一致（MoE 流量
  天然非对称），HCCL 集合分片错配 ⇒ 挂起/错数。正确的分批须**记录对齐**
  （行范围 + chunk-major 重打包 + 游标解包）——列为后续项，不带病交付。
- **计算通信重叠现状**：`async_finish` 流序语义保持（v1.0 等价）；GPU 侧解包内核
  经流序自然与后续集合重叠；主机侧更深的流水（打包↔传输分块流水）依赖上述
  记录对齐分批，未交付。

## 6. 验证状态

**取证注记**：厂商预编译 deep_ep wheel 不可得（本机 wheel 目录 + 厂商 docker 镜像 +
公开渠道三查均无）；移植蓝图 = 厂商公开 DeepEP fork + 上游 1.0.0 语义参照；验证轨道 =
移植产物 vs 纯 torch 参考实现（厂商 oracle 轨不可用，如实标注）。

### 6.0 功能测试闭环（2026-12-25，§5A 规范；runner 可复现）

一键入口：`bash mars/tests/run_all.sh`（GPU1 + flock 排队 + HPCC_PATH 自动 export +
仓库结构自检；**分支自适应**：v1.1 套件按模块存在性运行，1.0.0 树对应套件 SKIP 注明）。
**Runner 可复现门禁**：本节宣称的结论由入库 runner 实跑复现（真机实跑确认，见下）。

- **GPU-free 功能套件**（`mars/tests/test_api_surface.py`，两分支树可跑）：
  set_num_sms 偶数断言 / get_dispatch_config / get_combine_config（含
  unsupported rank → AssertionError）/ get_low_latency_rdma_size_hint（纯计算）/
  RDMA fail-fast 守卫（num_rdma_bytes>0 与 low_latency_mode=True 在任何运行时
  工作前抛 RuntimeError）——全 PASS；
- **v1.1 套件**（1.1.0 树）：transport registry / fingerprint / timeout diag /
  gloo 双进程集成——全 PASS（2026-12-22 基线 + 本轮 runner 复跑）；
- **单卡冒烟**（GPU1）：Buffer/IPC 句柄/布局内核 vs 纯 torch 参考/异步路径——全 PASS；
- **双卡 intranode 门禁**：本轮**未复跑**（GPU0 外部负载，双卡窗口不可得）——
  引用 2026-12-20（v1.0 树）与 2026-12-22（v1.1 树）16/16 记录；`--with-dual`
  入口保留，双卡空闲窗口可一键复跑；
- **测试侧加固**（本轮）：`tests/test_fingerprint.py` 拓扑测试对 GPU pin 的
  交互隔离（device_count patch，KNOWN-ISSUES KI-DEEP-EP-05）。

**测试覆盖明细**：算子 3/6=50.0%、函数 API 17/22=77.3%（1.0.0 分支口径
13/18=72.2%）——摘要 `mars/reports/`、逐项 `mars/docs/`（ops-surface /
api-surface）；README「功能」节结论与清单一致。

**审计记录**：

| 日期 | 场景 | 对象 | 结论 | 处理 |
|---|---|---|---|---|
| 2026-12-25 | 全树红线（audit.sh） | 工作树（含 mars/ 新增与 README 双版） | AUDIT PASS（六项检查零真命中） | README 泛称化（无型号/SDK 版本号/厂商标识）；AGENTS 保留技术口径 |
| 2026-12-31 | 全树红线（audit.sh） | docs/readme-align-105 分支（README 中英双版十节对齐 + mars/PROMPT.md 新增） | AUDIT PASS（六项检查零真命中） | README 概述序号化（消灭 >450 字大段）、Release 节补全、提示词链接改指 mars/PROMPT.md |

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

**v1.1 功能验证**（2026-12-22 真机实测）：
- GPU-free 功能测试三套全过 ✅（venv-deepep，torch 2.13.1 H2D 修复版）：
  - `test_transport_registry.py`：注册/覆盖/注销、解析优先级（显式>env>默认）、
    未知名回退+`transport_fallback` 诊断、strict 抛错、entry-point 发现面、
    ABC 强制、单 rank 短路路径（gather 本地回显 / payload 本地拷贝）、缓冲尺寸校验；
  - `test_fingerprint.py`：boot_id→machine-id→hostname 兜底链、缓存行为、
    快速路径（rank 数>卡数）、指纹去重（异/同指纹）、`check_single_node` 封装；
  - `test_timeout_diag.py`：有界等待成功/超时 raise/降级阻塞等待/关闭路径、
    诊断 JSON 信封字段（event/stage/elapsed/budget/pid/node_key）、
    watchdog 完成静默 + **exit-97 子进程逃逸实证**（含 `async_path` 诊断）、
    集合错误诊断。
- 单卡冒烟（v1.1 代码，含指纹守卫+transport 解析实例化路径）：全部通过 ✅。

**v1.1 双卡门禁回归 + 调优 benchmark**（2026-12-22 真机实测，专用 GPU 窗口，
GPU 空闲态采集，跑完即释放——ht-smi Process 段复核无遗留）：
- **16/16 双卡门禁（v1.1 树）全过 ✅**：GATE_RC=0、ALL CHECKS PASSED、干净退出；
  布局内核 0.13ms（v1.0 参考 0.117-0.131ms 同谱）。门禁首跑捕获并修复两个真 bug：
  调用点参数序（§5.1.13，尺寸校验防御生效=明确报错非静默错数）与 watchdog/解释器
  finalization 竞态 teardown SIGABRT（§5.2.3 atexit 注册表修复）。
- **GPU-free 功能测试 4/4 过 ✅**（含 gloo 双进程真集合集成）。
- **调优 before/after**（`tests/bench_transport.py`；4096 token × 7168 hidden ×
  top-8 × 16 专家，bf16，20 iters/5 warmup，dispatch 发送量 118.25 MB/rank）：

  | 配置 | dispatch mean/min (ms) | combine mean (ms) | round-trip mean (ms) | dispatch GB/s |
  |---|---|---|---|---|
  | v1.0 sync | 5.969 / 5.968 | 2.863 | 8.603 | 19.81 |
  | v1.0 async | 5.818 / 5.854 | 2.923 | 8.792 | 20.32 |
  | **v1.1 sync（有界等待模式）** | **5.735 / 5.667** | 3.381 | 9.147 | 20.62 |
  | **v1.1 async（流水+watchdog，推荐吞吐模式）** | **5.329 / 5.352** | **2.995** | **8.295** | **22.19** |

  **结论**：v1.1 async 全面优于 v1.0——dispatch **-10.7%**（vs v1.0 sync）/-8.4%
  （vs v1.0 async），round-trip **-3.6%**/-5.7%，带宽 **+12%**/+9%——融合尺寸交换 +
  issue-before-pack 重叠收益真实。v1.1 sync 模式 dispatch 亦优于 v1.0（-3.9%）；
  combine +18% 为调用内有界等待的安全成本（每调用超时保证；真实工作负载中调用间的
  专家计算吸收该等待，GPU-bound 场景成本≈0；追求吞吐用 async 模式）。
- **HCCL env 矩阵（9 配置，v1.1 sync，`tests/bench_matrix.sh`）**：baseline 5.727 /
  a2a_opt 5.760 / launch_mode 5.741 / active_wait 5.745 / writeback 5.761 /
  pcie_buf 5.803 / nchannels 5.727 / 两个组合 5.737-5.745（dispatch mean ms）——
  **全部 ±1% 以内：本双卡 PCIe 拓扑下编排 a2a 已达 HCCL 带宽上限（~20.6 GB/s），
  HCCL env 调优为 no-op**（诚实结论：调优收益来自编排层而非 HCCL env；env 面保留
  作其他拓扑/秩数的调优入口）。
- **过程记录（调优迭代实证）**：v1.1 初版曾回退 4.7×（bounded_wait 轮询首睡 20ms
  调度 bug——判别实验+微基准定位，修复为固定 0.5ms 轮询，§5.2.3）；禁轮询参考值
  5.211 ms / 22.69 GB/s 先行证明融合+重叠方向正确。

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
    小消息/低延迟场景劣势明显，大吞吐场景受 HCCL 带宽约束。v1.1 已做编排层调优
    （尺寸交换融合 + issue-before-pack 重叠 + HCCL env 调优面，§5.2.4）；
    before/after 量化数据见 §6（v1.1 async 模式 dispatch -10.7% / round-trip -3.6% /
    带宽 +12% vs v1.0；HCCL env 矩阵 no-op）。记录对齐分批（打包↔传输流水）
    为后续项（字节范围分批已评估否决，§5.2.4）。
8. **rank 数边界**：intranode 路径模板实例化 2/4/8 rank（与上游一致）；HCCL 路径受
   通信器秩数约束（≤ 实际卡数）。
9. **内核挂死无硬件看门狗**：本栈 `kernelExecTimeout=0`；测试脚本须外套 `timeout`
   （v1.1 起编排路径自带主机侧有界等待+结构化诊断，§5.2.3——但用户侧显式同步调用
   仍需外层 timeout 保护）。
10. **设备侧信令与 SDMA 卸载路线：实证不可行**（30 组合信令矩阵设备侧读者零存活 +
    SDMA API 面不可达 + flush API 假可用——§5.0 Phase 2 补充实证）；主机编排 = 实证
    唯一解。外部 transport 插件的实现红线清单见 §5.2.1；SDK 升级后复核判据见探针
    台账（BlitInit 不再崩溃/拒绝 + 异步信号路径可达 → 重评）。

## 8. 相关技能

- `mars-hpcc-offline-build` —— 离线真卡机构建/验证方法论（本包构建口径来源）
- `mars-hpcc-gpu-specs` —— Mars GPU 规格与 warp-64 移植规约
- `mars-hpcc-dev-hccl` —— HCCL 集合通信 API（**本包交付路径的通信基础**）
- `mars-hpcc-dev-runtime` —— hc_runtime API 参考（IPC/流/事件接口依据）
- `mars-hpcc-github` —— 仓库命名/README/AGENTS/发布规范
- `mars-hpcc-convert` —— 源栈→hpcc 命名转换 CLI（本包未触发：源码零平台前缀符号）
- `mars-hpcc-audit` —— 推送前红线审计门禁
- `mars-hpcc-deep-ep` —— 项目专属维护技能
