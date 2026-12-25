"""v1.1 node fingerprint detection tests (GPU-free).

Covers: fingerprint source chain (boot_id -> machine-id -> hostname),
caching, multi-node fast path (world_size > local device count), single-rank
short-circuit, and fingerprint-exchange topology detection.

Run:  python tests/test_fingerprint.py   (no GPU needed)
"""
import builtins
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import torch.distributed as dist  # noqa: E402
from deep_ep import fingerprint as F  # noqa: E402

_REAL_OPEN = builtins.open


def _patched_open(files):
    """Fake open: paths in `files` return the given content; ALL other paths
    raise FileNotFoundError (simulating unreadable fingerprint sources)."""
    def fake_open(path, *args, **kwargs):
        if path in files:
            return io.StringIO(files[path])
        raise FileNotFoundError(f'simulated missing: {path}')
    return fake_open


def test_source_chain():
    # 1. boot_id wins when present and non-empty
    F._CACHED_KEY = None
    builtins.open = _patched_open({'/proc/sys/kernel/random/boot_id': 'BOOT-UUID-123\n',
                                   '/etc/machine-id': 'MID\n'})
    try:
        assert F.local_node_key() == 'boot:BOOT-UUID-123'
    finally:
        builtins.open = _REAL_OPEN

    # 2. empty/missing boot_id -> machine-id
    F._CACHED_KEY = None
    builtins.open = _patched_open({'/proc/sys/kernel/random/boot_id': '  \n',
                                   '/etc/machine-id': 'MID-456\n'})
    try:
        assert F.local_node_key() == 'machine-id:MID-456'
    finally:
        builtins.open = _REAL_OPEN

    # 3. both unavailable -> hostname fallback (tagged)
    F._CACHED_KEY = None
    builtins.open = _patched_open({})  # both sources raise -> skipped
    try:
        key = F.local_node_key()
        assert key.startswith('hostname:'), key
    finally:
        builtins.open = _REAL_OPEN

    # 4. caching: second call returns the same object content without re-reading
    F._CACHED_KEY = None
    calls = []
    def counting_open(path, *args, **kwargs):
        calls.append(path)
        return _REAL_OPEN(path, *args, **kwargs)
    builtins.open = counting_open
    try:
        k1 = F.local_node_key()
        n_after_first = len(calls)
        k2 = F.local_node_key()
        assert k1 == k2
        assert len(calls) == n_after_first, 'cached key re-read the filesystem'
    finally:
        builtins.open = _REAL_OPEN
        F._CACHED_KEY = None  # leave clean for downstream tests
    print('[fingerprint/source-chain] OK')


class FakeGroup:
    def __init__(self, size, rank=0):
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def test_detect_topology():
    # fast path: world_size > local device count => multi-node, no exchange
    n, keys = F.detect_topology(FakeGroup(4), device_count=2)
    assert n == 4 and keys == [None] * 4

    # single rank: short-circuit, own fingerprint
    F._CACHED_KEY = None
    n, keys = F.detect_topology(FakeGroup(1), device_count=8)
    assert n == 1 and len(keys) == 1 and keys[0] is not None

    # exchange path: distinct fingerprints => multi-node
    F._CACHED_KEY = None
    real_gather = dist.all_gather_object
    try:
        dist.all_gather_object = lambda out, obj, group=None: out.__setitem__(
            slice(None), [f'boot:A' if i == 0 else 'boot:B' for i in range(len(out))])
        n, keys = F.detect_topology(FakeGroup(2), device_count=2)
        assert n == 2, n
        # same fingerprints => single node
        dist.all_gather_object = lambda out, obj, group=None: out.__setitem__(
            slice(None), ['boot:SAME'] * len(out))
        n, keys = F.detect_topology(FakeGroup(2), device_count=2)
        assert n == 1, n
    finally:
        dist.all_gather_object = real_gather
        F._CACHED_KEY = None

    # check_single_node wrapper agrees.
    # Isolate the host GPU visibility: check_single_node -> detect_topology
    # auto-derives device_count from torch.cuda; the fast path
    # (world_size > device_count => multi-node) must not fire here regardless
    # of how the runner pins CUDA_VISIBLE_DEVICES (e.g. single-GPU pin on the
    # shared real machine would otherwise misjudge the synthetic 2-rank group
    # as cross-node). Patch the device count for this block only.
    import torch
    F._CACHED_KEY = None
    real_gather = dist.all_gather_object
    real_device_count = torch.cuda.device_count
    torch.cuda.device_count = lambda: 8
    try:
        dist.all_gather_object = lambda out, obj, group=None: out.__setitem__(
            slice(None), ['boot:X', 'boot:X'])
        single, num_nodes, my_key = F.check_single_node(FakeGroup(2))
        assert single and num_nodes == 1 and my_key.startswith(('boot:', 'machine-id:', 'hostname:'))
    finally:
        dist.all_gather_object = real_gather
        torch.cuda.device_count = real_device_count
        F._CACHED_KEY = None
    print('[fingerprint/topology] OK')


if __name__ == '__main__':
    test_source_chain()
    test_detect_topology()
    print('[fingerprint] ALL PASSED')
