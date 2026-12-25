# 函数 API 覆盖清单（摘要）— deep-ep-mars

> 五类覆盖之**函数 API** 类（本项目涉及；算子类见 [ops-coverage.md](ops-coverage.md)；
> CLI/服务 API/Web 不涉及，整行不写）。逐项明细（四态 + 原因）见
> [../docs/api-surface.md](../docs/api-surface.md)；测试代码 [../tests/](../tests/)
> （runner：`run_all.sh`）；真机数据与复现入口见根目录 AGENTS.md §6。

## 覆盖率结论（2026-12-25 功能测试闭环）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 17 | — |
| 不支持 ❌ | 5 | — |
| 初判不支持 ⏳ | 0 | — |
| **覆盖率 = 17/(17+5)** | — | **77.3%** |

分母口径：`deep_ep/__init__.py` 公开导出 22 项（Buffer 公开方法 14 + 模块级
导出 8）。

## 支持（✅，17 项摘要）

- **Buffer 主路径（9）**：get_dispatch_layout / dispatch / combine（intranode
  HCCL 编排式）/ get_dispatch_config / get_combine_config / set_num_sms /
  capture（EventOverlap）/ get_local_buffer_tensor /
  get_low_latency_rdma_size_hint（纯计算）。
- **模块级（8）**：EventOverlap、Config、TransportBackend（ABC）、
  HCCLOrchestratedTransport、local_node_key、detect_topology、check_single_node、
  TransportTimeoutError。

## 不支持（❌，5 项，原因具体）

| 项 | 原因 |
|---|---|
| low_latency_dispatch / low_latency_combine | NVSHMEM IBGDA 纯 RDMA 谱系不存在；调用即抛明确错误 |
| internode_dispatch / internode_combine | NVSHMEM IBRC 跨节点队列不存在；调用即抛明确错误 |
| clean_low_latency_buffer | 依附 low-latency 数据面（其载体即上两项） |

> ❌ 全部为 NVSHMEM/RDMA 谱系平台能力缺口（非移植缺陷）；intranode 主路径 +
> v1.1 健壮性基础设施（transport/指纹/诊断）全数支持。

## 1.0.0 分支口径

1.0.0 树无 transport/fingerprint/diagnostics 模块（v1.1 新增面，不计分母）：
分母 18、支持 13 → **72.2%**。详见 [../docs/api-surface.md](../docs/api-surface.md)。
