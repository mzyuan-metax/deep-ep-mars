"""v1.1 transport integration test over a CPU/gloo process group (GPU-free).

Exercises `HCCLOrchestratedTransport`'s real collective path — the fused
tensor all_gather fast path (with bounded wait on a real Work handle) and
the variable-length byte-stream all_to_all — without GPUs, via torch's gloo
backend. If this torch build's gloo backend lacks `all_to_all_single`, the
payload section reports SKIP (the metadata-gather sections still run).

Run:  python tests/test_transport_gloo.py   (spawns 2 CPU ranks)
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(local_rank):
    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    os.environ['MASTER_PORT'] = os.environ.get('GLOO_TEST_PORT', '29537')
    os.environ['RANK'] = str(local_rank)
    os.environ['WORLD_SIZE'] = '2'
    dist.init_process_group(backend='gloo', rank=local_rank, world_size=2)
    group = dist.group.WORLD

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    from deep_ep.transport import HCCLOrchestratedTransport

    tr = HCCLOrchestratedTransport(group=group, rank=local_rank, group_size=2,
                                   options={'timeout_s': 30})

    # --- 1. fused metadata gather (two lists of different widths) ---
    my = [[local_rank + 1, local_rank + 2], [10 * (local_rank + 1)]]
    gathered = tr.gather_int_lists(my, stage_tag='test.gather')
    assert len(gathered) == 2, gathered
    # contract: per-rank entries are the submitted lists FLATTENED in order
    flat_my = [local_rank + 1, local_rank + 2, 10 * (local_rank + 1)]
    assert gathered[local_rank] == flat_my, (gathered, local_rank, flat_my)
    # cross-check: the other rank's entry is its own submission (flattened)
    peer = 1 - local_rank
    assert gathered[peer] == [peer + 1, peer + 2, 10 * (peer + 1)]

    # --- 2. issue/wait split path (same result) ---
    handle = tr.issue_gather_int_lists(my, stage_tag='test.gather_split')
    gathered2 = tr.wait_gather_int_lists(handle, stage_tag='test.gather_split')
    assert gathered2 == gathered

    # --- 3. payload all_to_all (asymmetric byte streams) ---
    # rank r sends (64 + 8r) bytes to its peer, marked 100 + peer;
    # self-exchange counts are zero (peer-only exchange).
    to_peer_len = 64 + 8 * local_rank
    from_peer_len = 64 + 8 * peer
    send = torch.empty(to_peer_len, dtype=torch.uint8)
    send.fill_(100 + peer)
    send_counts = [0, 0]
    send_counts[peer] = to_peer_len
    recv = torch.zeros(from_peer_len, dtype=torch.uint8)
    recv_counts = [0, 0]
    recv_counts[peer] = from_peer_len

    a2a_ok = True
    try:
        tr.all_to_all_bytes(send, recv, send_counts, recv_counts,
                            stage_tag='test.a2a', blocking=True)
        assert torch.all(recv == 100 + local_rank), \
            f'a2a payload mismatch: uniq={recv.unique().tolist()}'
        # async path: work.wait() inside establishes completion on gloo
        recv2 = torch.zeros(from_peer_len, dtype=torch.uint8)
        tr.all_to_all_bytes(send, recv2, send_counts, recv_counts,
                            stage_tag='test.a2a_async', blocking=False)
        assert torch.all(recv2 == 100 + local_rank)
    except (NotImplementedError, TypeError, RuntimeError) as exc:
        if 'alltoall' in str(exc).lower() or 'all_to_all' in str(exc).lower():
            a2a_ok = False
        else:
            raise

    if local_rank == 0:
        if a2a_ok:
            print('[gloo-integration] gather (fused+split) + all_to_all '
                  '(sync+async) ALL PASSED', flush=True)
        else:
            print('[gloo-integration] gather (fused+split) PASSED; '
                  'all_to_all SKIPPED (gloo backend unsupported)', flush=True)

    dist.destroy_process_group()


if __name__ == '__main__':
    mp.spawn(worker, nprocs=2, join=True)
    print('[gloo-integration] DONE')
