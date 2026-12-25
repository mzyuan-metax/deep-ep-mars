# 函数 API 逐项清单 — deep-ep-mars（main / 1.1.0 树）

> 五类覆盖之**函数 API** 类逐项明细（四态 + 原因）。摘要与覆盖率公式见
> [../reports/api-coverage.md](../reports/api-coverage.md)；测试代码
> [../tests/](../tests/)（runner：`mars/tests/run_all.sh`）；真机数据与复现
> 入口见根目录 AGENTS.md §6。
>
> **分母口径**：`deep_ep/__init__.py` 公开导出（Buffer 公开方法 14 + 模块级
> 导出 8 = 22 项）。构造参数面（group/num_ranks 等）与 `Config` 成员面随
> Buffer/Config 项承载，不单列。
>
> 状态四态：支持 ✅ / 不支持 ❌（原因具体）/ 初判不支持 ⏳（不计分母）/ 转支持 ⬆️。

## 支持（✅，17 项）

### Buffer 方法（9 项）

| # | 项 | 说明 | 验证方式 / 结果 |
|---|---|---|---|
| 1 | `Buffer.get_dispatch_layout` | token 路由布局计算（每 rank/每专家 token 数、is_token_in_rank）；设备内核 | 单卡冒烟 == 纯 torch 参考逐元素相等（4096×16×top-8）；双卡门禁 16/16 布局校验 |
| 2 | `Buffer.dispatch` | intranode dispatch（HCCL 编排式：all_gather_object 尺寸交换 + all_to_all_single uint8 字节流；top-k/async/event 全语义） | 双卡门禁 16/16 组合（bf16/fp32 × top-k × async/sync × event/无）；数据同一性逐行校验 |
| 3 | `Buffer.combine` | intranode combine（解包 + 归约；往返恒等式与 top-k 加权归约） | 双卡门禁：calc_diff < 5e-6（往返）/ < 1e-6（加权）——16/16 |
| 4 | `Buffer.get_dispatch_config` | intranode Config（num_ranks→SM 数/线程配置；unsupported rank → AssertionError） | API 契约套件（GPU-free，两分支树可跑） |
| 5 | `Buffer.get_combine_config` | 同上（combine 路径） | API 契约套件 |
| 6 | `Buffer.set_num_sms` | 偶数 SM 数断言 + set/restore | API 契约套件（奇数拒绝实证） |
| 7 | `Buffer.capture` | 异步捕获 → EventOverlap 句柄 | 单卡冒烟（异步路径 + 等待） |
| 8 | `Buffer.get_local_buffer_tensor` | IPC 缓冲张视图 | 单卡冒烟 |
| 9 | `Buffer.get_low_latency_rdma_size_hint` | 纯计算 C++ 尺寸估计（无 GPU 可调用；low-latency 数据面不可用但估计函数在位） | API 契约套件 |

### 模块级导出（8 项）

| # | 项 | 说明 | 验证方式 / 结果 |
|---|---|---|---|
| 10 | `EventOverlap` | 异步事件句柄（wait 语义） | 单卡冒烟 |
| 11 | `Config`（deep_ep_cpp） | 内核配置载体 | API 契约套件（成员值断言） |
| 12 | `TransportBackend` | transport 策略 ABC（v1.1 扩展点；强制接口） | GPU-free 套件（注册/覆盖/注销/ABC 强制） |
| 13 | `HCCLOrchestratedTransport` | 默认 HCCL 编排 transport（交付实现） | 双卡门禁 16/16 承载 |
| 14 | `local_node_key` | 节点指纹（boot_id→machine-id→hostname 兜底链 + 缓存） | GPU-free 套件 |
| 15 | `detect_topology` | 拓扑检测（rank 数 vs 卡数快速路径；单节点契约） | GPU-free 套件（含 gloo 双进程集成） |
| 16 | `check_single_node` | 单节点守卫封装 | GPU-free 套件 |
| 17 | `TransportTimeoutError` | 编排阶段有界等待超时异常（诊断 JSON 信封；watchdog 逃逸） | GPU-free 套件（超时 raise/降级/exit-97 逃逸实证） |

## 不支持（❌，5 项，原因具体）

| # | 项 | 原因 |
|---|---|---|
| 18 | `Buffer.low_latency_dispatch` | NVSHMEM IBGDA 纯 RDMA 谱系在本栈不存在（无 NVSHMEM、无内核级 RDMA 队列语义等价物；HCCL 仅集合/P2P）；调用即抛明确错误——诚实缺口（AGENTS.md §7.2） |
| 19 | `Buffer.low_latency_combine` | 同上 |
| 20 | `Buffer.internode_dispatch` | NVSHMEM IBRC 跨节点队列谱系不存在；调用即抛明确错误——诚实缺口（AGENTS.md §7.1） |
| 21 | `Buffer.internode_combine` | 同上 |
| 22 | `Buffer.clean_low_latency_buffer` | 依附 low-latency 路径（其数据面即 ❌ #18/#19 的 NVSHMEM 缓冲）；单独清理语义无交付载体 |

## 初判不支持（⏳，待深挖，不计分母）

本轮无。

## 转支持（⬆️）

本轮无。（设备侧 IPC 队列架构不属转支持候选：30 组合信令矩阵实证原理性死锁——
运行时语义约束而非移植缺口，KI-DEEP-EP-01；交付替代 = HCCL 编排式等价实现，
语义等价性由 ✅ #2/#3 承载。）

## 覆盖率

**函数 API 覆盖率 = 17/(17+5) = 77.3%**（不含初判不支持 0 项）。

> ❌ 5 项全部为 NVSHMEM/RDMA 谱系的平台能力缺口（非移植缺陷）；intranode
> 主路径（dispatch/combine/layout/config/异步/transport/指纹/诊断）全数支持。

## 1.0.0 分支口径

1.0.0 树无 transport/fingerprint/diagnostics 模块（v1.1 新增面）——❌/✅ 中
对应 #12/#14–#17 四项在 1.0.0 树不存在（不计分母）；其余项两分支同构。
1.0.0 分母 = 18（Buffer 14 + EventOverlap + Config + 无 transport 三件），
✅ = 13，❌ = 5 → **13/18 = 72.2%**。验证证据：12-20 双卡门禁 16/16（v1.0 树）
+ 本轮 runner 在 1.0.0 树复跑（API 契约面 + 单卡冒烟，v1.1 套件按分支能力
自适应 SKIP）。
