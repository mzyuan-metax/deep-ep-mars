import time
import torch
import torch.distributed as dist
import os


def init_dist(num_local_ranks: int):
    """Mars adaptation of upstream `init_dist`: 1 rank per GPU on a single
    node, `nccl` backend (mapped to HCCL on the Mars HTHPCC stack)."""
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    rank = int(os.environ['RANK'])
    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    os.environ.setdefault('MASTER_PORT', '29520')
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl', init_method='env://')
    group = dist.group.WORLD
    assert group.size() == num_local_ranks
    return rank, group.size(), group


def bench(fn, num_warmups: int = 4, num_tests: int = 16):
    for _ in range(num_warmups):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(num_tests):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / num_tests, None


def calc_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    return 2 * ((x - y) ** 2).sum() / denominator