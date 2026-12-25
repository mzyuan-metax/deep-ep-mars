"""API surface contract tests (GPU-free) — config / pure-computation surface
and the RDMA fail-fast guard.

Covers the parts of the public API surface that the GPU suites and the
2-GPU gate do not exercise:
  - ``Buffer.set_num_sms`` (even-count assertion + set/restore);
  - ``Buffer.get_dispatch_config`` / ``Buffer.get_combine_config`` (intranode
    path, Config member values, unsupported rank -> AssertionError);
  - ``Buffer.get_low_latency_rdma_size_hint`` (pure-computation C++ size
    estimation — callable without any GPU);
  - ``Buffer.__init__`` RDMA fail-fast guards (``num_rdma_bytes > 0`` /
    ``low_latency_mode=True`` -> RuntimeError before any runtime work).

The config surface and the RDMA guards exist on both the 1.0.0 and 1.1.0
trees, so this suite runs on both branches (unlike the v1.1 transport /
fingerprint / diagnostics suites).

Run:  python mars/tests/test_api_surface.py   (no GPU needed)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import deep_ep  # noqa: E402  (package under test)
from deep_ep import Buffer  # noqa: E402


class _DummyGroup:
    """Never touched: the RDMA guards raise before the group is used."""

    def rank(self):
        raise AssertionError('group must not be reached')

    def size(self):
        raise AssertionError('group must not be reached')


def test_set_num_sms():
    old = Buffer.num_sms
    try:
        Buffer.set_num_sms(24)
        assert Buffer.num_sms == 24
        raised = False
        try:
            Buffer.set_num_sms(21)  # odd count must be rejected
        except AssertionError:
            raised = True
        assert raised, 'odd SM count should raise'
    finally:
        Buffer.num_sms = old
    print('[api-surface/set_num_sms] OK')


def test_config_getters():
    # intranode path (num_ranks <= 8): Config(num_sms, 6, 256, 6, 128).
    # NOTE: the Config constructor aligns num_max_rdma_chunked_recv_tokens up
    # to a multiple of num_max_rdma_chunked_send_tokens (csrc/config.hpp),
    # so the received value is align(128, 6) = 132, not the nominal 128.
    for ranks in (1, 2, 4, 8):
        c = Buffer.get_dispatch_config(ranks)
        assert c.num_sms == Buffer.num_sms
        assert c.num_max_nvl_chunked_send_tokens == 6
        assert c.num_max_nvl_chunked_recv_tokens == 256
        assert c.num_max_rdma_chunked_send_tokens == 6
        assert c.num_max_rdma_chunked_recv_tokens == 132
        c2 = Buffer.get_combine_config(ranks)
        assert c2.num_sms == Buffer.num_sms
        assert c2.num_max_nvl_chunked_send_tokens == 6
        assert c2.num_max_nvl_chunked_recv_tokens == 256
        assert c2.num_max_rdma_chunked_send_tokens == 6
        assert c2.num_max_rdma_chunked_recv_tokens == 132
    # ranks outside the internode map must be rejected
    for bad in (9, 15, 100):
        for getter in (Buffer.get_dispatch_config, Buffer.get_combine_config):
            raised = False
            try:
                getter(bad)
            except AssertionError:
                raised = True
            assert raised, f'{getter.__name__}({bad}) should raise'
    print('[api-surface/config-getters] OK')


def test_size_hint():
    size = Buffer.get_low_latency_rdma_size_hint(128, 7168, 8, 16)
    assert isinstance(size, int) and size > 0
    size2 = Buffer.get_low_latency_rdma_size_hint(256, 7168, 8, 16)
    assert size2 > size, 'size hint must grow with the token budget'
    print('[api-surface/size-hint] OK (pure computation, GPU-free)')


def test_rdma_fail_fast_guards():
    raised = 0
    try:
        Buffer(_DummyGroup(), 0, num_rdma_bytes=1)
    except RuntimeError:
        raised += 1
    try:
        Buffer(_DummyGroup(), 256 * 1024 * 1024, low_latency_mode=True)
    except RuntimeError:
        raised += 1
    assert raised == 2, f'expected 2 fail-fast RuntimeErrors, got {raised}'
    print('[api-surface/rdma-guards] OK (num_rdma_bytes / low_latency_mode rejected)')


if __name__ == '__main__':
    test_set_num_sms()
    test_config_getters()
    test_size_hint()
    test_rdma_fail_fast_guards()
    print('[api-surface] ALL PASSED')
