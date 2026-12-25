# 算子逐项清单 — deep-ep-mars（main / 1.1.0 树）

> 五类覆盖之**算子**类逐项明细（四态 + 原因）。摘要与覆盖率公式见
> [../reports/ops-coverage.md](../reports/ops-coverage.md)；测试代码
> [../tests/](../tests/)（runner：`mars/tests/run_all.sh`）；真机数据与复现
> 入口见根目录 AGENTS.md §6。
>
> **取证注记**：厂商预编译 deep_ep wheel 不可得（三查均无）——验证轨道 =
> 移植产物 vs 纯 torch 参考实现（AGENTS.md §6）。
>
> 状态四态：支持 ✅（真卡/实测验证通过）/ 不支持 ❌（已确认能力缺口，原因
> 具体）/ 初判不支持 ⏳（待深挖，不计分母）/ 转支持 ⬆️。

## 支持（✅，3 项）

| # | 项 | 说明 | 验证方式 / 结果 |
|---|---|---|---|
| 1 | `get_dispatch_layout` 计数内核 | 唯一交付的自定义设备内核（`csrc/kernels/layout.cu`，自上游 internode.cu 迁出、无 NVSHMEM 依赖）：每 rank token 数 / 每专家 token 数 / is_token_in_rank；布局契约对齐上游 intranode（按源 rank 分组、组内 token 升序、rank_prefix_matrix [src][dst] 包含前缀） | 单卡冒烟：内核 == 纯 torch 参考（4096 token × 16 专家 × top-8，逐元素相等，2026-12-25 runner 复跑 ✅）；双卡门禁布局校验 16/16（2026-12-20 v1.0 树 / 2026-12-22 v1.1 树）；性能参考 0.117–0.131 ms（4096 token 单卡） |
| 2 | dispatch 主机侧打包原语 | 编排层字节流打包（uint8 payload；top-k 索引/权重/-1 槽位语义、FP8 scale 缓冲布局、expert_alignment 对齐）；torch 算子实现，warp-64 无关 | 双卡门禁数据同一性校验：按源 rank 分组逐行校验（x = ones×(rank+1)）、接收行数 == 全局参考、top-k 本地索引范围/计数/权重掩码语义——16/16 组合（bf16/fp32 × top-k × async/sync × event/无） |
| 3 | combine 主机侧解包与归约原语 | 解包 + 归约：无加权往返恒等式（combined_x / 途经 rank 数 == 原始 x）、top-k 加权归约；归约 dtype BF16/FP32（上游 `SWITCH_TYPES` 一致） | 双卡门禁：往返恒等式 calc_diff < 5e-6、加权归约 calc_diff < 1e-6——16/16 组合 |

## 不支持（❌，3 项，原因具体）

| # | 项 | 原因 |
|---|---|---|
| 4 | FP8/FP4 计算算子 | 硬件门控：本硬件栈无 FP8/FP4 计算通路；上游 low-latency 模式的隐式 FP8 转换随之不可用。FP8 量化 token 在 dispatch 中仅作**不透明字节**传输（含 per-token scale 通路），消费侧 FP8 计算不在本库范围（AGENTS.md §7.3） |
| 5 | 低延迟内核族（NVSHMEM IBGDA 纯 RDMA + 隐式 FP8） | NVSHMEM 在本栈不存在，亦无一侧 RDMA 语义等价物（HCCL 仅集合/P2P 语义，无法复现内核级队列协议）；调用即抛明确错误——诚实缺口（AGENTS.md §7.2） |
| 6 | internode 内核族（NVSHMEM IBRC 跨节点队列） | 同上：NVSHMEM IBRC 不可用；调用即抛明确错误——诚实缺口（AGENTS.md §7.1） |

## 初判不支持（⏳，待深挖，不计分母）

本轮无。

## 转支持（⬆️）

本轮无。（上游原生**设备侧 IPC 队列通信架构**不属"转支持"候选：经 30 组合
信令矩阵实证在本硬件原理性死锁——运行时语义约束而非移植缺口，见
[KNOWN-ISSUES.md](KNOWN-ISSUES.md) KI-DEEP-EP-01；交付替代 = HCCL 编排式
等价实现，其语义等价性由上表 #2/#3 的验证承载。）

## 覆盖率

**算子覆盖率 = 3/(3+3) = 50.0%**（不含初判不支持 0 项）。

> 口径说明：本项目算子面 = 自定义设备内核（1 项）+ 编排层主机侧计算原语
> （2 项）；❌ 三项均为平台能力缺口（硬件门控 / NVSHMEM 谱系不存在），
> 非移植缺陷。设备侧通信架构死锁实证见 KNOWN-ISSUES.md KI-DEEP-EP-01
> （架构级约束，不计入算子分母，避免与 API 面重复计数）。

## 1.0.0 分支口径

算子面与 1.1.0 相同（csrc/ 两分支零差异；Python 编排层同构）：
**3/6 = 50.0%**。验证证据：12-20 双卡门禁 16/16（v1.0 树）+ 本轮 runner
在 1.0.0 树复跑单卡冒烟与 API 契约面（2026-12-25，见 AGENTS.md §6）。
