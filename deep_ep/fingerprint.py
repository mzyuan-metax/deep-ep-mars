"""Node fingerprint detection for the Mars HTHPCC HCCL-orchestrated path.

Provides a dependency-free per-node identity used to:
  - guard the intranode-only contract (all ranks must share one node;
    internode mode is an honest gap — see AGENTS.md §7);
  - tag structured transport diagnostics (see `diagnostics.py`) so a future
    multi-node extension can correlate timeouts per physical node;
  - support future multi-node work (node-count detection is the first
    building block for any RDMA/internode transport strategy).

The fingerprint is a best-effort stable key derived, in order, from:
  1. `/proc/sys/kernel/random/boot_id` — Linux per-boot random UUID
     (changes on reboot; stable within a boot session);
  2. `/etc/machine-id` — persistent per-installation identity;
  3. `hostname` — last-resort fallback (only unique if the cluster naming
     convention guarantees it; tagged so consumers can discount it).

No environment variables are consulted. Values are read raw (they are
node-local random/persistent identifiers, not secrets); the returned key is
tagged with its source, e.g. ``"boot:<uuid>"`` / ``"machine-id:<id>"`` /
``"hostname:<name>"``.
"""

import os
import socket
from typing import List, Optional, Tuple

_FINGERPRINT_SOURCES = (
    ('boot', '/proc/sys/kernel/random/boot_id'),
    ('machine-id', '/etc/machine-id'),
)

_CACHED_KEY: Optional[str] = None


def local_node_key() -> str:
    """Return this process's node fingerprint key (cached after first call).

    Returns a source-tagged key: ``"boot:<value>"``, ``"machine-id:<value>"``
    or ``"hostname:<value>"``. The first readable source wins; empty files
    are skipped. Never raises (falls back to ``"hostname:unknown"``).
    """
    global _CACHED_KEY
    if _CACHED_KEY is not None:
        return _CACHED_KEY

    for tag, path in _FINGERPRINT_SOURCES:
        try:
            with open(path, 'r') as f:
                value = f.read().strip()
        except OSError:
            continue
        if value:
            _CACHED_KEY = f'{tag}:{value}'
            return _CACHED_KEY

    try:
        _CACHED_KEY = f'hostname:{socket.gethostname()}'
    except Exception:
        _CACHED_KEY = 'hostname:unknown'
    return _CACHED_KEY


def detect_topology(group=None, device_count: Optional[int] = None) -> Tuple[int, List[str]]:
    """Detect how many distinct physical nodes the group's ranks span.

    Two-layer detection (cheap fast path first, authoritative exchange
    second):
      1. fast path: ``world_size > local device count`` implies multiple
         nodes without any exchange;
      2. authoritative: all-gather every rank's `local_node_key()` and count
         distinct values.

    Arguments:
        group: an initialized ``torch.distributed.ProcessGroup`` (or any
            object with ``rank()``/``size()`` and a WORLD-equivalent
            ``all_gather_object`` available through `torch.distributed`).
            ``None`` means the default WORLD group. Single-rank groups skip
            the exchange and report one node.
        device_count: override for the local device count (tests). Defaults
            to ``torch.cuda.device_count()``; if CUDA is unavailable the
            fast path is skipped (treated as unknown, count 1).

    Returns:
        (num_nodes, per_rank_node_keys): `num_nodes` is the number of
        distinct fingerprints observed; `per_rank_node_keys[i]` is the
        fingerprint of rank ``i`` (``None`` entries only possible when the
        exchange was skipped).
    """
    import torch.distributed as dist

    if device_count is None:
        try:
            import torch
            device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except Exception:
            device_count = 0

    # Duck-typed groups (test stand-ins) expose rank()/size() directly;
    # real ProcessGroups go through the dist queries.
    if group is not None and hasattr(group, 'size') and hasattr(group, 'rank'):
        world_size = group.size()
    else:
        world_size = dist.get_world_size(group) if group is not None else dist.get_world_size()

    # Fast path: more ranks than local devices => necessarily multi-node.
    if device_count > 0 and world_size > device_count:
        return world_size, [None] * world_size  # type: ignore[list-item]

    if world_size == 1:
        return 1, [local_node_key()]

    keys: List[Optional[str]] = [None] * world_size
    dist.all_gather_object(keys, local_node_key(), group)
    num_nodes = len({k for k in keys if k is not None})
    return max(num_nodes, 1), keys


def check_single_node(group=None) -> Tuple[bool, int, str]:
    """Guard helper: is the group confined to a single physical node?

    Returns ``(is_single_node, num_nodes, my_node_key)``. Callers that only
    support the intranode contract (the delivered HCCL-orchestrated path)
    should raise when `is_single_node` is False.
    """
    num_nodes, _ = detect_topology(group)
    return num_nodes == 1, num_nodes, local_node_key()