"""v1.1 HCCL-orchestrated transport benchmark (2 ranks, one GPU each).

Measures dispatch/combine latency and effective bandwidth of the
orchestrated dispatch/combine path, under configurable HCCL environment
profiles (set BEFORE launch — HCCL reads them at communicator init) and
transport options. Emits one machine-parseable JSON line per run (rank 0)
so before/after tables can be assembled mechanically.

The script is version-agnostic: it uses only the public deep_ep API
(`Buffer`/`get_dispatch_layout`/`dispatch`/`combine`/`Config`), so the same
harness measures the v1.0 baseline (installed wheel) and the v1.1 tree.

Env knobs:
    BENCH_TOKENS   tokens per rank            (default 4096)
    BENCH_HIDDEN   hidden dimension           (default 7168)
    BENCH_TOPK     top-k                      (default 8)
    BENCH_EXPERTS  total experts              (default 16 = 8 per rank)
    BENCH_ITERS    timed iterations           (default 20)
    BENCH_WARMUP   warmup iterations          (default 5)
    BENCH_DTYPE    bf16 | fp32                (default bf16)
    BENCH_TAG      free-form label for the run
    BENCH_PORT     torch.distributed port     (default 29531)

Run:  python tests/bench_transport.py    (spawns 2 ranks, staggered 8 s)
"""
import json
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import deep_ep  # noqa: E402
from utils_mars import init_dist, calc_diff  # noqa: E402

HCCL_ENV_SNAPSHOT = (
    'HCCL_OPTIMIZATION_A2A', 'HCCL_BUFFSIZE', 'HCCL_MIN_NCHANNELS',
    'HCCL_MAX_NCHANNELS', 'HCCL_PCIE_BUFFER_MODE', 'HCCL_FAST_WRITE_BACK',
    'HCCL_EARLY_WRITE_BACK', 'HCCL_PROTO', 'HCCL_ALGO', 'HCCL_RINGS',
    'FORCE_ACTIVE_WAIT', 'HPCC_LAUNCH_MODE', 'HPCC_LAUNCH_BLOCKING',
)


def sanity_roundtrip(buffer, group, x, topk_idx, loc_per_rank, loc_is_in_rank,
                     loc_per_expert, topk_weights, num_ranks, rank):
    """One dispatch+combine round with the grouped-identity check (x = ones*
    (rank+1) => every received row equals its source rank). Fails loudly if
    the tuned path is broken — benchmarks must never time a wrong path."""
    num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank, _ = \
        buffer.get_dispatch_layout(topk_idx, loc_per_expert.shape[0])
    config = deep_ep.Config(24, 8, 256)
    recv_x, recv_topk_idx, recv_topk_weights, recv_list, handle, event = \
        buffer.dispatch(x=x.clone(), num_tokens_per_rank=num_tokens_per_rank,
                        is_token_in_rank=is_token_in_rank,
                        num_tokens_per_expert=num_tokens_per_expert,
                        topk_idx=topk_idx, topk_weights=topk_weights,
                        config=config)
    if event.event is not None:
        event.current_stream_wait()
    gbl = loc_per_rank.clone()
    dist.all_reduce(gbl, group=group)
    assert recv_x.size(0) == gbl[rank].item(), \
        f'sanity: recv rows {recv_x.size(0)} != {gbl[rank].item()}'
    # grouped identity: rows for source rank i equal i+1
    rpm = handle[0]
    start = 0
    for i in range(num_ranks):
        end = rpm[i][rank].item()
        assert (recv_x[start:end].float() - (i + 1)).abs().max().item() < 1e-3, \
            f'sanity: source-rank-{i} group mismatch'
        start = end
    assert start == recv_x.size(0)
    combined_x, _, event = buffer.combine(x=recv_x, handle=handle, config=config)
    if event.event is not None:
        event.current_stream_wait()
    counts = loc_is_in_rank.sum(dim=1, keepdim=True).clamp(min=1).float()
    assert calc_diff(combined_x.float() / counts, x.float()) < 5e-6, 'sanity: combine mismatch'
    dist.barrier(group=group)


def timed_loop(fn, iters):
    """Wall-clock loop mean (single sync at the end — throughput view)."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def timed_single(fn):
    """Individually synchronized iteration (latency view)."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def bench_main(local_rank, num_local_ranks):
    # stagger context creation (driver transient-contention mitigation)
    time.sleep(local_rank * 8)
    os.environ['RANK'] = str(local_rank)
    os.environ['WORLD_SIZE'] = str(num_local_ranks)
    os.environ['LOCAL_RANK'] = str(local_rank)
    os.environ.setdefault('MASTER_PORT', os.environ.get('BENCH_PORT', '29531'))
    rank, num_ranks, group = init_dist(num_local_ranks)

    num_tokens = int(os.environ.get('BENCH_TOKENS', 4096))
    hidden = int(os.environ.get('BENCH_HIDDEN', 7168))
    num_topk = int(os.environ.get('BENCH_TOPK', 8))
    num_experts = int(os.environ.get('BENCH_EXPERTS', 16))
    iters = int(os.environ.get('BENCH_ITERS', 20))
    warmup = int(os.environ.get('BENCH_WARMUP', 5))
    dtype = torch.bfloat16 if os.environ.get('BENCH_DTYPE', 'bf16') == 'bf16' else torch.float32

    buffer = deep_ep.Buffer(group, 512 * 1024 * 1024)

    # ---- data ----
    torch.manual_seed(1234 + rank)
    x = torch.ones((num_tokens, hidden), dtype=dtype, device='cuda') * (rank + 1)
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32,
                         device='cuda').abs() + 1
    topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)[1]
    topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32,
                              device='cuda') + 0.1

    # local layout (this rank's counts) + per-rank send totals
    experts_per_rank = num_experts // num_ranks
    rank_of_expert = torch.where(topk_idx >= 0, topk_idx // experts_per_rank,
                                 torch.full_like(topk_idx, -1))
    loc_is_in_rank = (rank_of_expert.unsqueeze(-1) ==
                      torch.arange(num_ranks, device='cuda')).any(dim=1)
    loc_per_rank = loc_is_in_rank.sum(dim=0).to(torch.int32)
    loc_per_expert = torch.stack(
        [(topk_idx == e).sum() for e in range(num_experts)]).to(torch.int32)

    # ---- sanity (never time a wrong path) ----
    sanity_roundtrip(buffer, group, x, topk_idx, loc_per_rank, loc_is_in_rank,
                     loc_per_expert, topk_weights, num_ranks, rank)

    config = deep_ep.Config(24, 8, 256)
    async_mode = os.environ.get('BENCH_ASYNC', '0') == '1'
    dispatch_kwargs = dict(num_tokens_per_rank=loc_per_rank,
                           is_token_in_rank=loc_is_in_rank,
                           num_tokens_per_expert=loc_per_expert,
                           topk_idx=topk_idx, topk_weights=topk_weights,
                           config=config, async_finish=async_mode)

    def _await(ev_overlap):
        # async mode: stream-level wait per iteration (EventHandle waits are
        # stream-ordered, CPU stays pipelined); no-op in sync mode.
        if async_mode and ev_overlap.event is not None:
            ev_overlap.current_stream_wait()

    def do_dispatch():
        out = buffer.dispatch(x=x.clone(), **dispatch_kwargs)
        _await(out[5])
        return out

    def do_combine(rx, rw, h):
        out = buffer.combine(x=rx, handle=h, topk_weights=rw, config=config,
                             async_finish=async_mode)
        _await(out[2])
        return out

    # ---- layout kernel reference ----
    layout_t = timed_loop(lambda: buffer.get_dispatch_layout(topk_idx, num_experts),
                          max(5, iters // 4))

    # ---- warmup (round-trip: covers dispatch + combine paths) ----
    for _ in range(warmup):
        out = do_dispatch()
        do_combine(out[0], out[2], out[4])
    torch.cuda.synchronize()
    dist.barrier(group=group)

    # ---- dispatch-only ----
    dispatch_mean = timed_loop(do_dispatch, iters)
    dispatch_lat = sorted(timed_single(do_dispatch) for _ in range(5))

    # ---- combine-only (fixed handle from one dispatch) ----
    out = do_dispatch()
    recv_x, recv_w, handle = out[0], out[2], out[4]
    combine_mean = timed_loop(lambda: do_combine(recv_x, recv_w, handle), iters)
    combine_lat = sorted(timed_single(lambda: do_combine(recv_x, recv_w, handle))
                         for _ in range(5))

    # ---- round trip ----
    def do_roundtrip():
        out = do_dispatch()
        do_combine(out[0], out[2], out[4])

    rt_mean = timed_loop(do_roundtrip, iters)

    # ---- payload accounting (this rank's dispatch send volume) ----
    rec = hidden * x.element_size() + 4 + 12 * num_topk  # record bytes
    send_tokens = int(loc_per_rank.sum().item())
    send_bytes = send_tokens * rec
    recv_x_rows = None
    gbl = loc_per_rank.clone()
    dist.all_reduce(gbl, group=group)
    recv_bytes = int(gbl[rank].item()) * rec

    if local_rank == 0:
        env_snapshot = {k: os.environ.get(k) for k in HCCL_ENV_SNAPSHOT
                        if os.environ.get(k) is not None}
        result = {
            'bench': {
                'tag': os.environ.get('BENCH_TAG', ''),
                'torch': torch.__version__,
                'tokens': num_tokens, 'hidden': hidden, 'topk': num_topk,
                'experts': num_experts, 'dtype': str(dtype).split('.')[-1],
                'iters': iters, 'warmup': warmup, 'async_mode': async_mode,
                'layout_ms': round(layout_t * 1e3, 3),
                'dispatch_mean_ms': round(dispatch_mean * 1e3, 3),
                'dispatch_min_ms': round(dispatch_lat[0] * 1e3, 3),
                'dispatch_med_ms': round(dispatch_lat[len(dispatch_lat) // 2] * 1e3, 3),
                'combine_mean_ms': round(combine_mean * 1e3, 3),
                'combine_min_ms': round(combine_lat[0] * 1e3, 3),
                'combine_med_ms': round(combine_lat[len(combine_lat) // 2] * 1e3, 3),
                'roundtrip_mean_ms': round(rt_mean * 1e3, 3),
                'dispatch_send_mb': round(send_bytes / 1e6, 2),
                'dispatch_recv_mb': round(recv_bytes / 1e6, 2),
                'dispatch_send_gbps': round(send_bytes / dispatch_mean / 1e9, 2),
                'roundtrip_gbps': round((send_bytes + recv_bytes) / rt_mean / 1e9, 2),
                'hccl_env': env_snapshot,
            }
        }
        print('BENCH_RESULT ' + json.dumps(result), flush=True)

    dist.barrier(group=group)
    dist.destroy_process_group()


if __name__ == '__main__':
    torch.multiprocessing.spawn(bench_main, args=(2,), nprocs=2)
