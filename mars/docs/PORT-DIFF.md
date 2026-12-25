# 相对上游差异 — deep-ep-mars

> 人可读的移植差异清单（便于复盘与向上游回馈）。上游 = deepseek-ai/DeepEP
> 1.0.0 线（蓝图 = GPU 厂商公开 fork：基于上游初始提交，仅文档更新 + 3 行
> NVSHMEM 环境变量调整，无平台专有符号——故本仓**未使用**命名转换 CLI）。

## 1. 交付架构差异（最大项）

| 上游 | 本仓 | 原因 |
|---|---|---|
| 设备侧 IPC 队列通信（intranode.cu/runtime.cu 内核，NVSHMEM 式自旋信令） | torch.distributed（HCCL 后端）Python 层编排（`_orchestrated_dispatch/_orchestrated_combine`：all_gather 尺寸交换 + all_to_all_single uint8 字节流 + torch 算子打包/解包/归约） | KI-DEEP-EP-01：设备侧自旋信令在本硬件原理性死锁（运行时语义约束） |
| low_latency_dispatch/combine（NVSHMEM IBGDA 纯 RDMA + 隐式 FP8） | 明确报错存根（csrc + Python 层） | NVSHMEM 谱系不存在；诚实缺口（AGENTS §7.2） |
| internode_dispatch/combine（NVSHMEM IBRC 跨节点队列） | 明确报错存根 | 同上（AGENTS §7.1） |
| `csrc/kernels/internode.cu`（含 NVSHMEM/IBGDA/FP8 头） | `csrc/kernels/layout.cu`（仅 get_dispatch_layout 计数内核迁出，无 NVSHMEM 依赖）；configs.cuh 移除 NVSHMEM/IBGDA/FP8 头 | 仅保留本地计算内核 |

## 2. v1.1 新增模块（上游无对应物，本仓自有迭代线）

- `deep_ep/transport.py`：TransportBackend ABC + 注册表（register/unregister/
  names + entry-point 发现）+ HCCLOrchestratedTransport（张量 all_gather 快速
  路径 + issue/wait 拆分接口）。
- `deep_ep/fingerprint.py`：local_node_key（boot_id→machine-id→hostname 兜底）
  + detect_topology（快速路径 + 指纹 all_gather 去重）+ Buffer 构造期单节点守卫。
- `deep_ep/diagnostics.py`：编排阶段有界等待（DEEP_EP_ORCH_TIMEOUT_S，默认
  300s）+ 结构化诊断行（`DEEP_EP_DIAG: {json}`）+ 超时逃逸（raise/exit-97）。
- 编排调优：尺寸交换融合（2×all_gather_object → 1×张量 all_gather）、
  issue-before-pack 重叠；HCCL env 调优面（tests/bench_matrix.sh，实测 no-op）。

## 3. 构建/链接差异

- setup.py：torch CUDAExtension，无 NVSHMEM；`-lruntime_cu` 显式入 NEEDED
  （规避 libtorch_cuda 链接闭包缺 runtime 的 dlopen 问题）；扩展不直接链
  libhccl（跨卡通信经 torch.distributed Python 层）。
- cu-bridge 编译链（nvcc→cucc→htcc）；warp-64 适配仅触及评估阶段产物
  （交付路径 layout.cu 无 warp 敏感构造）。

## 4. 测试差异

- `tests/` 为上游测试结构的 Mars 化：test_smoke_layout / test_intranode 含
  纯 torch 参考实现（厂商 oracle 不可得）；test_transport_registry /
  test_fingerprint / test_timeout_diag / test_transport_gloo 为 v1.1 自有；
  bench_transport / bench_matrix 为调优台账。
- `mars/tests/`：runner（run_all.sh，分支自适应 + flock + 仓库结构自检）+
  API 契约套件（test_api_surface.py，GPU-free，两分支树可跑）。
