# 算子覆盖清单（摘要）— deep-ep-mars

> 五类覆盖之**算子**类（本项目涉及；函数 API 类见 [api-coverage.md](api-coverage.md)；
> CLI/服务 API/Web 不涉及，整行不写）。逐项明细（四态 + 原因）见
> [../docs/ops-surface.md](../docs/ops-surface.md)；测试代码 [../tests/](../tests/)
> （runner：`run_all.sh`）；真机数据与复现入口见根目录 AGENTS.md §6。

## 覆盖率结论（2026-12-25 功能测试闭环）

| 状态 | 数量 |
|---|---|
| 支持 ✅ | 3 |
| 不支持 ❌ | 3 |
| 初判不支持 ⏳ | 0 |
| **覆盖率 = 3/(3+3)** | **50.0%** |

## 支持（✅，3 项摘要）

- **get_dispatch_layout 计数内核**（唯一交付自定义设备内核）：== 纯 torch 参考
  逐元素相等（4096 token × 16 专家 × top-8）；双卡门禁布局校验 16/16；
  性能参考 0.117–0.131 ms。
- **dispatch 主机侧打包原语**：按源 rank 分组数据同一性逐行校验、接收行数 ==
  全局参考、top-k 语义——16/16 组合（bf16/fp32 × top-k × async/sync × event/无）。
- **combine 解包与归约原语**：往返恒等式 calc_diff < 5e-6、top-k 加权归约
  < 1e-6——16/16。

## 不支持（❌，3 项，原因具体）

| 项 | 原因 |
|---|---|
| FP8/FP4 计算算子 | 硬件门控：本硬件栈无 FP8/FP4 计算通路；FP8 量化 token 仅作不透明字节传输 |
| 低延迟内核族（NVSHMEM IBGDA + 隐式 FP8） | NVSHMEM 不存在且无 RDMA 队列语义等价物；调用即抛明确错误 |
| internode 内核族（NVSHMEM IBRC） | 同上 |

> 口径：❌ 均为平台能力缺口（硬件门控 / NVSHMEM 谱系不存在），非移植缺陷。
> 设备侧通信架构死锁实证（KI-DEEP-EP-01）为架构级约束，不计入算子分母。

## 验证轨道注记

厂商预编译 deep_ep wheel 不可得（三查均无）——验证轨道 = 移植产物 vs 纯 torch
参考实现（厂商 oracle 轨不可用，如实标注，AGENTS.md §6）。
