# 已知问题与规避 — deep-ep-mars

> 格式：现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态。
> 与「不支持项」（能力缺口，见 reports/）分开：本文件记**缺陷/坑/约束**。
> 工具链与移植层细节坑全清单见根目录 [AGENTS.md](../../AGENTS.md) §5。

## KI-DEEP-EP-01 设备侧自旋信令原理性死锁（架构级约束）

- **现象**：任何「设备内核跨 GPU 自旋轮询 IPC 映射内存标志」的通信协议
  （DeepEP 队列 / FIFO barrier / 自旋锁）在本硬件栈永久死锁（内核 ~100s
  周期超时 trap 兜底，表现为超时而非挂死）。
- **根因**：缓存行在内核边界刷新；单内核内读端缓存某行后对端写永远不可见
  （htcc 无 bypass 缓存读原语；`atomicAdd_system(ptr,0)` 读另有陈旧视图问题）。
  30 组合信令矩阵（5 写者 × 6 读者）实证**设备侧读者零存活**；SDMA 卸载路线
  API 面不可达。属 hc_runtime/硬件运行时语义约束，**非移植缺陷**。
- **规避**：跨卡同步用主机侧编排（HCCL 集合/P2P，本仓交付路径）、流/事件同步、
  或主机 D2H 轮询 + 接收内核发射。外部 transport 插件实现红线清单见
  AGENTS.md §5.2.1。
- **影响版本**：全部（main / 1.0.0 / 1.1.0）。**状态**：已定界（实证加固——
  主机编排从工程选择升级为实证唯一解）；SDK 升级后按探针台账复评。

## KI-DEEP-EP-02 多进程 CUDA 启动期驱动瞬态竞争（htkwCreateQueueBlock timeout）

- **现象**：多进程 CUDA 负载启动期复现
  `[htkwCreateQueueBlock] ioctl create queue block timeout`（gpu_id 为垃圾值）。
- **根因**：驱动级瞬态竞争态（非本仓缺陷）；重试机制可自愈（实测 ~5 分钟）；
  持续数小时以上者多叠加显存泄漏。
- **规避**：遇错先等重试自愈，勿急 reset/kill 无关进程；多进程测试加启动错峰
  （`time.sleep(local_rank * N)`）。双卡门禁脚本已内置 8s/rank 错峰。
- **影响版本**：全部。**状态**：已规避（运维口径，AGENTS.md §5.0）。

## KI-DEEP-EP-03 transport 参数序陷阱（已修复，防御保留）

- **现象**：v1.1 门禁首跑，调用点按 torch.distributed「输出在前」惯例传
  `all_to_all_bytes` → 尺寸校验明确报错（非静默错数）。
- **根因**：`transport.all_to_all_bytes` 参数序 = (send, recv)，与
  `all_to_all_single(output, input)` 惯例相反（AGENTS.md §5.1.13）。
- **规避/处置**：调用点已修正；transport 入口 `numel() >= sum(counts)` 校验
  为第一道防线，**保留勿删**。
- **影响版本**：v1.1 初版。**状态**：已修复（16/16 门禁回归通过）。

## KI-DEEP-EP-04 watchdog/finalization 竞态 teardown SIGABRT（已修复）

- **现象**：v1.1 双卡门禁干净退出路径偶发 SIGABRT。
- **根因**：watchdog 守护线程与解释器 finalization 竞态（AGENTS.md §5.2.3）。
- **规避/处置**：atexit 注册表修复；exit-97 子进程逃逸语义实证保留。
- **影响版本**：v1.1 初版。**状态**：已修复（16/16 门禁回归通过）。

## KI-DEEP-EP-05 指纹拓扑测试与 GPU pin 的交互（测试侧修复）

- **现象**：共享真机上以单卡 pin（CUDA_VISIBLE_DEVICES=1）运行
  `test_detect_topology` 时，`detect_topology` 快速路径（rank 数 > 本地卡数
  ⇒ 判多节点）对合成 2-rank 组误判。
- **根因**：测试用合成指纹组，但 device_count 来自真实 torch.cuda——runner
  钉卡后 device_count=1 < world_size=2 触发快速路径。
- **规避/处置**：测试块内临时 patch `torch.cuda.device_count`（tests/
  test_fingerprint.py，2026-12-25 runner 化时加固）；生产路径不受影响。
- **影响版本**：仅测试代码。**状态**：已修复。

## 平台相关（调用方须知，非本仓缺陷）

- **mars torch H2D 布局 bug**：CPU 生成的首维为 1 的 4D 张量经 `.to("cuda")`
  后 stride 转置（值对布局错）→ 依赖连续布局的 kernel 读越界。规避：张量直接
  在 CUDA 上生成或传输后 `.contiguous()`（本仓测试已加固；跨项目现象，见
  flashinfer-mars AGENTS §5.1 同型记录）。
