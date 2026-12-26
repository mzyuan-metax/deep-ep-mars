#!/usr/bin/env python3
"""deep-ep-mars perf baseline (HCCL-orchestrated dispatch/combine latency)."""
import statistics
import time

import torch
import torch.distributed as dist
import deep_ep

dist.init_process_group("nccl", rank=0, world_size=1)
buf = deep_ep.Buffer(group=dist.group.WORLD, num_nvl_bytes=1 << 24, num_rdma_bytes=0)
x = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16)
topk_idx = torch.randint(0, 8, (64, 1), device="cuda", dtype=torch.int64)
topk_w = torch.randn(64, 1, device="cuda", dtype=torch.float32)

# contract flow: layout 5-tuple -> dispatch keywords -> handle = ret[4] -> combine
ntpr, ntrrd, ntpe, itr, ev = buf.get_dispatch_layout(topk_idx, 8)

def disp():
    return buf.dispatch(x, topk_idx=topk_idx, topk_weights=topk_w,
                        num_tokens_per_rank=ntpr, is_token_in_rank=itr,
                        num_tokens_per_expert=ntpe)

r = disp()
handle = r[4]
ts = []
for _ in range(10):
    t0 = time.perf_counter(); rr = disp(); torch.cuda.synchronize()
    ts.append((time.perf_counter() - t0) * 1000)
print(f"dispatch_ms={statistics.median(ts):.3f} (64 tok x 4096 hidden bf16, world=1)")
ts2 = []
for _ in range(10):
    t0 = time.perf_counter(); buf.combine(rr[0], handle=handle); torch.cuda.synchronize()
    ts2.append((time.perf_counter() - t0) * 1000)
print(f"combine_ms={statistics.median(ts2):.3f}")
dist.destroy_process_group()
print("DEEPEP_PERF_OK")
