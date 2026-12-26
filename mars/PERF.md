# PERF — deep-ep-mars 性能台账（2026-12-26 优化轮 #33）

> 方法：`mars/benchmarks/mars_perf.py`（HCCL 编排式 transport 的 dispatch/combine
> 时延中位 n=10；64 token × 4096 hidden bf16；world=1 单进程口径——双卡分布式面待
> 后续轮）。真机：Mars GPU0 pin，fa-venv（deep_ep wheel）。
> **契约流入档**（本轮核心运维资产）：`get_dispatch_layout(topk_idx, num_experts)`
> 返回 5 元组 (num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert,
> is_token_in_rank, event) → `dispatch(x, topk_idx=, topk_weights=, num_tokens_per_rank=,
> is_token_in_rank=, num_tokens_per_expert=)` → handle = ret[4]（6 元组）→
> `combine(recv_x, handle=handle)`。此前"handle arity 不一致"判记录为 **API 误用**
> （handle 位参 vs layout 关键字三件流），非 wheel 缺陷。
> 复现：`MASTER_ADDR=127.0.0.1 RANK=0 WORLD_SIZE=1 CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。

## 基线（2026-12-26 实测，world=1）

| 面 | 时延中位 ms |
|---|---|
| dispatch（all_to_all 编排路径） | **0.464** |
| combine | **0.132** |

## 解读与优化结论

1. **编排式 dispatch/combine 亚毫秒**（world=1 回环口径）——HCCL 编排等价实现在
   Mars 栈健康；MoE 分发面非瓶颈（单 rank 回环无真实跨卡流量——双卡面待补得真实
   all_to_all 时延）。
2. 契约流三件（layout 5 元 / dispatch 关键字 / handle 6 元）入档防再误用；设备侧 IPC
   队列死锁定界（AGENTS 在案）维持——编排式为交付路径。
3. 双卡分布式面（world=2 真实 all_to_all 时延/带宽）待 GPU 双卡空闲窗补录。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc MASTER_ADDR=127.0.0.1 RANK=0 WORLD_SIZE=1
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```
