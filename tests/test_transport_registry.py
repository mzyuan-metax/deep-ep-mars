"""v1.1 transport strategy interface contract tests (GPU-free).

Covers: registry register/unregister/override, resolution precedence
(explicit > env > default), unknown-name fallback with structured diagnostic,
strict mode, external entry-point discovery surface, ABC enforcement, and
HCCLOrchestratedTransport option parsing.

Run:  python tests/test_transport_registry.py   (no GPU / no dist needed)
"""
import io
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import deep_ep  # noqa: E402  (package under test)
from deep_ep import transport as T  # noqa: E402


class FakeBackend(T.TransportBackend):
    name = 'fake_test_backend'

    def gather_int_lists(self, local_lists, stage_tag='gather', timeout_s=None):
        return [list(lst) for lst in local_lists]

    def all_to_all_bytes(self, send_buffer, recv_buffer, send_counts, recv_counts,
                         stage_tag='all_to_all', timeout_s=None, blocking=True):
        n = sum(send_counts)
        recv_buffer.narrow(0, 0, n).copy_(send_buffer.narrow(0, 0, n))


def test_registry():
    assert T.DEFAULT_TRANSPORT_NAME in T.transport_names()
    T.register_transport(FakeBackend.name, FakeBackend)
    assert FakeBackend.name in T.transport_names()
    # duplicate registration without override must fail
    try:
        T.register_transport(FakeBackend.name, FakeBackend)
        raise AssertionError('duplicate register should raise')
    except KeyError:
        pass
    # override=True replaces
    T.register_transport(FakeBackend.name, FakeBackend, override=True)
    T.unregister_transport(FakeBackend.name)
    assert FakeBackend.name not in T.transport_names()
    try:
        T.unregister_transport(FakeBackend.name)
        raise AssertionError('unregister of absent name should raise')
    except KeyError:
        pass
    print('[registry] OK')


def test_resolution():
    # default -> builtin HCCL transport
    assert T.resolve_transport() is T.HCCLOrchestratedTransport
    assert T.resolve_transport('hccl_orchestrated') is T.HCCLOrchestratedTransport

    # env precedence below explicit name
    os.environ['DEEP_EP_TRANSPORT'] = 'hccl_orchestrated'
    assert T.resolve_transport() is T.HCCLOrchestratedTransport
    del os.environ['DEEP_EP_TRANSPORT']

    # unknown name -> fallback to default + structured diagnostic on stderr
    buf = io.StringIO()
    old_stderr = sys.stderr
    sys.stderr = buf
    try:
        resolved = T.resolve_transport('no_such_transport_xyz')
    finally:
        sys.stderr = old_stderr
    assert resolved is T.HCCLOrchestratedTransport
    diags = [json.loads(l[len('DEEP_EP_DIAG: '):])
             for l in buf.getvalue().splitlines() if l.startswith('DEEP_EP_DIAG: ')]
    assert any(d['event'] == 'deep_ep.transport_fallback'
               and d['requested'] == 'no_such_transport_xyz' for d in diags), diags

    # strict mode -> raise instead of fallback
    os.environ['DEEP_EP_TRANSPORT_STRICT'] = '1'
    try:
        T.resolve_transport('no_such_transport_xyz')
        raise AssertionError('strict mode should raise for unknown transport')
    except KeyError:
        pass
    finally:
        del os.environ['DEEP_EP_TRANSPORT_STRICT']
    print('[resolution] OK (precedence + fallback + strict)')


def test_entry_point_discovery():
    # external entry points appear in names and resolve (simulated cache)
    sentinel = lambda **kw: None  # noqa: E731
    T._EXTERNAL_CACHE = {'ext_sim_backend': sentinel}
    try:
        assert 'ext_sim_backend' in T.transport_names()
        assert T.resolve_transport('ext_sim_backend') is sentinel
    finally:
        T._EXTERNAL_CACHE = None  # reset; real discovery runs next time

    # real discovery path must not raise and must return a dict
    found = T._external_transports(force=True)
    assert isinstance(found, dict)
    print('[entry-points] OK (discovery surface; simulated external backend)')


def test_abc_and_options():
    # abstract methods enforced
    try:
        T.TransportBackend(None, 0, 1)
        raise AssertionError('abstract class instantiation should raise')
    except TypeError:
        pass

    be = T.HCCLOrchestratedTransport(group=None, rank=0, group_size=2,
                                     options={'timeout_s': 42.0})
    assert be.timeout_s == 42.0
    assert 'gather_int_lists' in be.capabilities
    assert 'all_to_all_bytes' in be.capabilities

    # defaults come from the diagnostics knobs
    be2 = T.HCCLOrchestratedTransport(group=None, rank=0, group_size=2)
    from deep_ep import diagnostics as D
    assert be2.timeout_s == D.timeout_s()
    print('[abc/options] OK')


def test_single_rank_paths():
    """GPU-free: group_size==1 short-circuits (no collectives, no CUDA)."""
    be = T.HCCLOrchestratedTransport(group=None, rank=0, group_size=1)

    # gather: local echo of submitted lists (flattened in order — same
    # contract as the multi-rank path)
    got = be.gather_int_lists([[1, 2], [3, 4, 5]])
    assert got == [[1, 2, 3, 4, 5]]

    # split issue/wait path (v1.1 overlap extension)
    handle = be.issue_gather_int_lists([[7, 8]])
    assert be.wait_gather_int_lists(handle) == [[7, 8]]
    # degenerate empty-lists case
    assert be.gather_int_lists([]) == [[]]
    assert be.wait_gather_int_lists(be.issue_gather_int_lists([])) == [[]]

    # payload: single-rank "exchange" is a local copy (CPU tensors fine)
    import torch
    send = torch.arange(6, dtype=torch.uint8)
    recv = torch.zeros(6, dtype=torch.uint8)
    be.all_to_all_bytes(send, recv, [6], [6])
    assert torch.equal(recv, send)
    print('[single-rank] OK')


def test_buffer_size_check():
    """GPU-free: undersized buffers rejected before any collective."""
    import torch
    be = T.HCCLOrchestratedTransport(group=None, rank=0, group_size=2)
    send = torch.zeros(4, dtype=torch.uint8)
    recv = torch.zeros(4, dtype=torch.uint8)
    try:
        be.all_to_all_bytes(send, recv, [10], [0])  # needs 10 send bytes
        raise AssertionError('undersized buffer should raise')
    except ValueError:
        pass
    print('[buffer-size-check] OK')


if __name__ == '__main__':
    test_registry()
    test_resolution()
    test_entry_point_discovery()
    test_abc_and_options()
    test_single_rank_paths()
    test_buffer_size_check()
    print('[transport-registry] ALL PASSED')
