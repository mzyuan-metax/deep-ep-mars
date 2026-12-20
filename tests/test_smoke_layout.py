"""Single-GPU smoke test (Mars HTHPCC): exercises the host runtime path
without cross-rank communication.

Covers: Buffer construction (device query, buffer alloc, IPC handle
generation, mapped-host MoE counters, 32 MiB workspace), runtime `sync`
(single-rank handle validation), cooperative kernel launch through
`hcLaunchKernelEx`, the `get_dispatch_layout` counting kernel, and event
capture / stream-wait plumbing.

Run:  python tests/test_smoke_layout.py   (uses GPU 0 only, ~1 GiB)
"""
import os
import sys
import torch

# Keep torch from grabbing every visible GPU in shared-machine scenarios.
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

import deep_ep
import torch.distributed as dist


class SingleRankGroup:
    """Minimal stand-in for `dist.ProcessGroup` (rank 0 of 1)."""
    def rank(self):
        return 0

    def size(self):
        return 1


def main():
    assert torch.cuda.is_available(), 'CUDA device required'
    torch.cuda.set_device(0)

    # Single-process "group": all_gather_object is a no-op gather of one.
    def fake_all_gather_object(obj_list, obj, group=None):
        obj_list[0] = obj
    dist.all_gather_object = fake_all_gather_object

    num_nvl_bytes = 256 * 1024 * 1024
    buffer = deep_ep.Buffer(SingleRankGroup(), num_nvl_bytes)
    assert buffer.runtime.is_available()
    print('[smoke] Buffer constructed + synced (1 rank, IPC handle generated)', flush=True)

    # get_local_buffer_tensor over the raw IPC buffer
    t = buffer.get_local_buffer_tensor(torch.uint8)
    assert t.numel() == num_nvl_bytes and t.device.type == 'cuda'
    print('[smoke] get_local_buffer_tensor ok', flush=True)

    # dispatch layout kernel vs pure-torch reference
    torch.manual_seed(0)
    num_tokens, num_experts, num_topk, num_ranks = 4096, 16, 8, 1
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda').abs() + 1
    topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)[1]

    experts_per_rank = num_experts // num_ranks
    rank_of_expert = torch.where(topk_idx >= 0, topk_idx // experts_per_rank,
                                 torch.full_like(topk_idx, -1))
    in_rank = (rank_of_expert.unsqueeze(-1) == torch.arange(num_ranks, device='cuda')).any(dim=1)
    ref_num_tokens_per_rank = in_rank.sum(dim=0).to(torch.int32)
    ref_num_tokens_per_expert = torch.stack(
        [(topk_idx == e).sum() for e in range(num_experts)]).to(torch.int32)

    got_per_rank, got_per_rdma, got_per_expert, got_is_in_rank, event = \
        buffer.get_dispatch_layout(topk_idx, num_experts)
    assert torch.equal(got_per_rank, ref_num_tokens_per_rank), \
        f'{got_per_rank} != {ref_num_tokens_per_rank}'
    assert got_per_rdma is None
    assert torch.equal(got_per_expert, ref_num_tokens_per_expert), \
        f'{got_per_expert} != {ref_num_tokens_per_expert}'
    assert torch.equal(got_is_in_rank, in_rank)
    print('[smoke] get_dispatch_layout kernel == torch reference (4096 tokens, 16 experts, top-8)', flush=True)

    # async path + event plumbing
    got_per_rank, _, got_per_expert, _, event = \
        buffer.get_dispatch_layout(topk_idx, num_experts, async_finish=True)
    event.current_stream_wait()
    assert torch.equal(got_per_rank, ref_num_tokens_per_rank)
    print('[smoke] async get_dispatch_layout + event wait ok', flush=True)

    # capture() plumbing
    ev = deep_ep.Buffer.capture()
    ev.current_stream_wait()
    print('[smoke] Buffer.capture() ok', flush=True)

    print('[smoke] ALL SMOKE CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()