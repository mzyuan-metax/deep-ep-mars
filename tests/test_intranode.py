"""Mars HTHPCC intranode dispatch/combine test (single node, 2 ranks).

Adapted from the upstream DeepEP `tests/test_intranode.py` with these scope
changes (see AGENTS.md for the honest-gap list):
  - 2 ranks on a single node (upstream: 8 per node);
  - BF16 and FP32 payloads (FP8 quantized dispatch not exercised: FP8 compute
    is not hardware-supported here; the intranode path only transports FP8
    bytes opaquely);
  - no low-latency / internode coverage (NVSHMEM/IBGDA unavailable);
  - correctness gate only (no performance tuning loop).

Reference semantics (pure torch):
  - `get_dispatch_layout`: per-rank/per-expert counts of THIS rank's tokens
    (local counts — the kernel is per-rank; cross-rank sums happen later in
    `notify_dispatch`).
  - dispatch received rows: grouped by source rank (ascending token order
    within a group); payload x is `ones * src_rank`, so every received row is
    constant and equals its source rank.
  - combine: sums the UNWEIGHTED copies of each dispatched token back to its
    origin — combined_x[t] = (#ranks token t went to) * x[t]; combined
    top-k weights sum the per-slot masked weights, which reconstructs
    `where(topk_idx >= 0, topk_weights, 0)` exactly.

Run:  python tests/test_intranode.py   (spawns 2 ranks, one per GPU)
"""
import os
import torch
import torch.distributed as dist

import deep_ep
from utils_mars import init_dist, bench, calc_diff


def local_reference_layout(topk_idx, num_experts, num_ranks):
    """Pure-torch reference for THIS rank's tokens (local counts)."""
    experts_per_rank = num_experts // num_ranks
    rank_of_expert = torch.where(topk_idx >= 0,
                                 topk_idx // experts_per_rank,
                                 torch.full_like(topk_idx, -1))
    in_rank = (rank_of_expert.unsqueeze(-1) ==
               torch.arange(num_ranks, device=topk_idx.device)).any(dim=1)
    num_tokens_per_rank = in_rank.sum(dim=0).to(torch.int32)
    num_tokens_per_expert = torch.stack(
        [(topk_idx == e).sum() for e in range(num_experts)]).to(torch.int32)
    return num_tokens_per_rank, num_tokens_per_expert, in_rank


def test_main(num_sms: int, local_rank: int, num_ranks: int, rank: int,
              buffer: deep_ep.Buffer, group: dist.ProcessGroup):
    # Settings (upstream: 4096 x 7168, top-8; experts scaled to 2 ranks:
    # 16 experts = 8 local experts per rank, top-8 <= num_experts)
    num_tokens, hidden, num_topk = 4096, 7168, 8
    num_experts = 8 * num_ranks
    if local_rank == 0:
        print(f'[config] num_tokens={num_tokens}, hidden={hidden}, num_topk={num_topk}, '
              f'num_experts={num_experts}, num_ranks={num_ranks}', flush=True)

    # ---- data ----
    torch.manual_seed(1234 + rank)
    # NOTE: scale by (rank+1), not rank — an all-zero base payload on rank 0
    # makes calc_diff's denominator zero (nan). Values stay rank-distinguishable.
    x_bf16 = torch.ones((num_tokens, hidden), dtype=torch.bfloat16, device='cuda') * (rank + 1)
    x_fp32 = torch.ones((num_tokens, hidden), dtype=torch.float32, device='cuda') * (rank + 1)
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device='cuda').abs() + 1
    topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)[1]
    topk_weights_const = torch.ones((num_tokens, num_topk), dtype=torch.float32, device='cuda') * (rank + 1)
    topk_weights_rand = torch.randn((num_tokens, num_topk), dtype=torch.float32, device='cuda')

    # ---- local reference + global (cross-rank) sums ----
    loc_per_rank, loc_per_expert, loc_is_in_rank = local_reference_layout(topk_idx, num_experts, num_ranks)
    gbl_per_rank = loc_per_rank.clone()
    gbl_per_expert = loc_per_expert.clone()
    dist.all_reduce(gbl_per_rank, group=group)
    dist.all_reduce(gbl_per_expert, group=group)

    # ---- 1. dispatch layout kernel vs torch reference (local counts) ----
    got_per_rank, got_per_rdma, got_per_expert, got_is_in_rank, _ = \
        buffer.get_dispatch_layout(topk_idx, num_experts)
    assert torch.equal(got_per_rank, loc_per_rank), f'{got_per_rank} != {loc_per_rank}'
    assert got_per_rdma is None
    assert torch.equal(got_per_expert, loc_per_expert), f'{got_per_expert} != {loc_per_expert}'
    assert torch.equal(got_is_in_rank, loc_is_in_rank)
    t = bench(lambda: buffer.get_dispatch_layout(topk_idx, num_experts))[0]
    if local_rank == 0:
        print(f'[layout] kernel time: {t * 1000:.3f} ms', flush=True)
    group.barrier()

    # ---- 2/3/4/5. dispatch (+ cached) and combine round-trip ----
    nvl_buffer_size = 256

    def check_grouped_rows(check_x, rank_prefix_matrix):
        # x = ones * src_rank => every received row is constant, equal to its
        # source rank; rows are grouped by source rank (ascending tokens).
        assert torch.allclose(check_x.amin(dim=1), check_x.amax(dim=1)), 'row not constant'
        check_start = 0
        for i in range(num_ranks):
            check_end = rank_prefix_matrix[i][rank].item()
            assert (check_x[check_start:check_end, :].float() - (i + 1)).abs().sum().item() == 0, \
                f'rows for source rank {i} mismatch'
            check_start = check_end
        assert check_start == check_x.size(0), 'row count mismatch vs prefix matrix'

    for dtype_tag, base_x, base_weights in (('bf16', x_bf16, topk_weights_const),
                                            ('fp32', x_fp32, topk_weights_rand)):
        for async_mode in (False, True):
            for previous_mode in (False, True):
                for with_topk in (False, True):
                    if local_rank == 0:
                        print(f'[testing] {dtype_tag}, topk={with_topk}, '
                              f'async={async_mode}, previous={previous_mode} ...', flush=True, end='')
                    config = deep_ep.Config(num_sms, 8, nvl_buffer_size)
                    dispatch_args = {
                        'x': base_x.clone(),
                        # LOCAL counts: notify_dispatch fills the cross-rank
                        # matrix with each writer's own counts, then prefix-sums.
                        'num_tokens_per_rank': loc_per_rank,
                        'is_token_in_rank': loc_is_in_rank,
                        'num_tokens_per_expert': loc_per_expert,
                        'config': config,
                        'async_finish': async_mode,
                    }
                    if with_topk:
                        dispatch_args.update({'topk_idx': topk_idx,
                                              'topk_weights': base_weights.clone()})
                    if previous_mode:
                        dispatch_args.update({'previous_event': buffer.capture()})

                    recv_x, recv_topk_idx, recv_topk_weights, recv_num_tokens_per_expert_list, handle, event = \
                        buffer.dispatch(**dispatch_args)
                    if async_mode:
                        event.current_stream_wait()

                    # (2a) received row count == global tokens sent to this rank
                    assert recv_x.size(0) == gbl_per_rank[rank].item(), \
                        f'{recv_x.size(0)} != {gbl_per_rank[rank].item()}'
                    # (2b) per-local-expert received counts
                    assert recv_num_tokens_per_expert_list == \
                        gbl_per_expert.view(num_ranks, -1)[rank].tolist(), \
                        f'{recv_num_tokens_per_expert_list} vs ' \
                        f'{gbl_per_expert.view(num_ranks, -1)[rank].tolist()}'
                    # (2c) data identity by source-rank grouping
                    rank_prefix_matrix = handle[0]
                    check_grouped_rows(recv_x.float(), rank_prefix_matrix)
                    # (2d) top-k transform: local expert indices in range,
                    # per-expert counts, weights masked to zero for -1 slots.
                    if with_topk:
                        local_experts = num_experts // num_ranks
                        assert (recv_topk_idx.eq(-1) |
                                ((recv_topk_idx >= 0) & (recv_topk_idx < local_experts))
                                ).sum().item() == recv_topk_idx.numel()
                        for i, count in enumerate(recv_num_tokens_per_expert_list):
                            assert recv_topk_idx.eq(i).sum().item() == count
                        src_tok = handle[3]  # recv_src_idx
                        assert (src_tok >= 0).all() and (src_tok < num_tokens).all()

                    # (3) cached dispatch (no top-k staffs allowed).
                    # NOTE: cached-handle dispatch is unsupported by the HCCL
                    # transport (host-orchestrated path always CPU-syncs);
                    # deep_ep.Buffer.dispatch raises for cached handles. Skip.
                    CACHED_DISPATCH_SUPPORTED = False
                    if not with_topk and CACHED_DISPATCH_SUPPORTED:
                        cached_args = {'x': base_x.clone(), 'handle': handle, 'config': config,
                                       'async_finish': async_mode}
                        if previous_mode:
                            cached_args.update({'previous_event': buffer.capture()})
                        recv_x2, _, _, _, _, event = buffer.dispatch(**cached_args)
                        if async_mode:
                            event.current_stream_wait()
                        check_grouped_rows(recv_x2.float(), rank_prefix_matrix)
                        assert torch.equal(recv_x2, recv_x)

                    # (4/5) combine round-trip
                    combine_args = {'x': recv_x, 'handle': handle, 'config': config,
                                    'async_finish': async_mode}
                    if with_topk:
                        combine_args.update({'topk_weights': recv_topk_weights})
                    combined_x, combined_topk_weights, event = buffer.combine(**combine_args)
                    if async_mode:
                        event.current_stream_wait()

                    # combine sums unweighted copies: combined_x[t] = counts[t] * x[t]
                    counts = loc_is_in_rank.sum(dim=1, keepdim=True).clamp(min=1).float()
                    check_x = combined_x.float() / counts
                    assert calc_diff(check_x, base_x.float()) < 5e-6, \
                        f'combine x mismatch: diff={calc_diff(check_x, base_x.float()):.3e}'
                    if with_topk:
                        # per-slot masked weights reconstruct exactly:
                        # combined_w[t][j] = w[t][j] if topk_idx[t][j] >= 0 else 0
                        ref_w = torch.where(topk_idx >= 0, base_weights,
                                            torch.zeros_like(base_weights))
                        assert calc_diff(combined_topk_weights, ref_w) < 1e-6, \
                            f'combine topk_weights mismatch: ' \
                            f'diff={calc_diff(combined_topk_weights, ref_w):.3e}'

                    if local_rank == 0:
                        print(' passed', flush=True)

    if local_rank == 0:
        print('[intranode] ALL CHECKS PASSED', flush=True)


def test_loop(local_rank: int, num_local_ranks: int):
    # Mars HTHPCC ops note: stagger concurrent context/queue creation across
    # ranks — simultaneous multi-process CUDA context init can hit transient
    # driver "htkwCreateQueueBlock" contention (self-heals via retries, but
    # staggering avoids it). See AGENTS.md §5.
    import time as _time
    _time.sleep(local_rank * 8)
    os.environ['RANK'] = str(local_rank)
    os.environ['WORLD_SIZE'] = str(num_local_ranks)
    os.environ['LOCAL_RANK'] = str(local_rank)
    rank, num_ranks, group = init_dist(num_local_ranks)

    # 512 MiB intranode buffer (multiple of the 128 B alignment)
    buffer = deep_ep.Buffer(group, 512 * 1024 * 1024)
    test_main(24, local_rank, num_ranks, rank, buffer, group)
    dist.destroy_process_group()


if __name__ == '__main__':
    torch.multiprocessing.spawn(test_loop, args=(2,), nprocs=2)