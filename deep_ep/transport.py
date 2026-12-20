"""Pluggable transport backends for orchestrated dispatch/combine (v1.1).

The HCCL-orchestrated transport — host-side orchestration over
``torch.distributed`` collectives (HCCL backend) — is the delivered default
and the first implementation of this strategy interface. Upstream's
device-side IPC-queue architecture is non-viable on this stack (AGENTS.md
§5.0: device-side spin signaling over IPC mappings deadlocks), so the
transport contract below is **host-orchestrated only**: implementations must
not introduce device-side waiting/spinning of any kind.

Strategy interface
------------------
A transport backend moves two logical streams between the ranks of an EP
group:

  1. **metadata / size exchange** — ``gather_int_lists``: an all-gather of
     per-rank integer lists (dispatch counts, expert counts, ...). Lists are
     uniform across ranks by contract (the orchestration layer constructs
     them from fixed-shape layout tensors);
  2. **payload exchange** — ``all_to_all_bytes``: a variable-length
     all-to-all over flat ``uint8`` byte streams with per-peer byte counts.

External plugin packages
------------------------
Backends may ship as external packages (no modification of this tree) via
the ``deep_ep.transport`` entry-point group::

    [project.entry-points."deep_ep.transport"]
    my_backend = "mypkg.mymodule:make_my_backend"

``make_my_backend(**kwargs)`` must return an object satisfying
:class:`TransportBackend`. Entry points are discovered lazily (first use,
cached); a failing entry point is skipped with a structured diagnostic
rather than breaking import. Selection precedence:

    explicit name (Buffer/resolve arg)
      > ``DEEP_EP_TRANSPORT`` environment variable
      > default (``hccl_orchestrated``)

An unknown name falls back to the default with a warning diagnostic, unless
``DEEP_EP_TRANSPORT_STRICT=1`` (then it raises).
"""

import os
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, FrozenSet, List, Optional

import torch
import torch.distributed as dist

from . import diagnostics
from .diagnostics import bounded_wait, emit_diagnostic, watchdog_wait

__all__ = [
    'TransportBackend',
    'HCCLOrchestratedTransport',
    'register_transport',
    'unregister_transport',
    'transport_names',
    'resolve_transport',
    'set_default_transport',
    'get_default_transport',
]

DEFAULT_TRANSPORT_NAME = 'hccl_orchestrated'
_ENTRY_POINT_GROUP = 'deep_ep.transport'
_ENV_TRANSPORT = 'DEEP_EP_TRANSPORT'
_ENV_STRICT = 'DEEP_EP_TRANSPORT_STRICT'

# ---------------------------------------------------------------------------
# Strategy interface
# ---------------------------------------------------------------------------


class TransportBackend(ABC):
    """Abstract strategy for cross-rank EP payload/metadata movement.

    Implementations are constructed per :class:`deep_ep.Buffer` with the
    group, rank, group size and an options dict::

        backend = Factory(group=group, rank=rank, group_size=size,
                          options={...})

    Contract (all methods):
      - collective-consistent: every rank of the group must call the same
        methods in the same order with matching shapes/counts;
      - host-orchestrated: no device-side spin signaling (AGENTS.md §5.0);
      - failures surface as Python exceptions after a structured diagnostic
        emission (see :mod:`deep_ep.diagnostics`).
    """

    #: registry name (unique)
    name: str = ''
    #: advertised capabilities (subset of the method names below)
    capabilities: FrozenSet[str] = frozenset()

    def __init__(self, group: Any, rank: int, group_size: int,
                 options: Optional[Dict[str, Any]] = None) -> None:
        self.group = group
        self.rank = rank
        self.group_size = group_size
        self.options: Dict[str, Any] = dict(options or {})

    @abstractmethod
    def gather_int_lists(self, local_lists: List[List[int]],
                         stage_tag: str = 'gather',
                         timeout_s: Optional[float] = None) -> List[List[int]]:
        """All-gather per-rank integer lists.

        Arguments:
            local_lists: this rank's lists (e.g. ``[out_counts, expert_counts]``).
                Contract: the per-list structure is identical across ranks
                (same number of lists, same width per position); the lists
                are submitted flattened in order. An empty outer list is a
                no-op (no collective).
            stage_tag: diagnostic stage label.
            timeout_s: per-stage deadline override (``None``: transport
                default; ``<= 0``: unbounded).

        Returns:
            List indexed by source rank; element ``i`` is rank ``i``'s
            submitted lists flattened in submission order.
        """

    @abstractmethod
    def all_to_all_bytes(self, send_buffer: torch.Tensor, recv_buffer: torch.Tensor,
                         send_counts: List[int], recv_counts: List[int],
                         stage_tag: str = 'all_to_all',
                         timeout_s: Optional[float] = None,
                         blocking: bool = True) -> None:
        """Variable-length all-to-all over flat uint8 byte streams.

        Arguments:
            send_buffer / recv_buffer: flat ``torch.uint8`` CUDA tensors
                (``sum(send_counts)`` / ``sum(recv_counts)`` bytes);
            send_counts / recv_counts: per-peer byte counts (length
                ``group_size``), identical across ranks by construction;
            blocking: ``True`` waits (under the timeout bound) in the caller
            thread before returning; ``False`` returns immediately after
            enqueue — a watchdog still enforces the deadline (diagnostic +
            process escape, since a cross-thread ``raise`` is not possible).
        """

    def close(self) -> None:
        """Release backend resources (default: no-op)."""


# ---------------------------------------------------------------------------
# Default implementation: torch.distributed (HCCL backend) orchestration
# ---------------------------------------------------------------------------


class HCCLOrchestratedTransport(TransportBackend):
    """torch.distributed (HCCL backend) host-orchestrated transport.

    Options (constructor ``options`` dict / constructor kwargs):
        timeout_s (float): per-stage deadline; default from
            ``DEEP_EP_ORCH_TIMEOUT_S`` (300 s), ``<= 0`` disables bounding.
    """

    name = 'hccl_orchestrated'
    capabilities = frozenset({'gather_int_lists', 'all_to_all_bytes'})

    def __init__(self, group: Any, rank: int, group_size: int,
                 options: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(group, rank, group_size, options)
        self.timeout_s = self.options.get('timeout_s', diagnostics.timeout_s())

    # -- metadata exchange ---------------------------------------------------

    def gather_int_lists(self, local_lists: List[List[int]],
                         stage_tag: str = 'gather',
                         timeout_s: Optional[float] = None) -> List[List[int]]:
        handle = self.issue_gather_int_lists(local_lists, stage_tag, timeout_s)
        return self.wait_gather_int_lists(handle, stage_tag, timeout_s)

    def issue_gather_int_lists(self, local_lists: List[List[int]],
                               stage_tag: str = 'gather',
                               timeout_s: Optional[float] = None) -> Any:
        """Enqueue the metadata all-gather WITHOUT waiting (HCCL extension).

        Lets the orchestration layer overlap the collective's latency with
        independent host-side work (token packing) before awaiting it via
        :meth:`wait_gather_int_lists`. Returns an opaque handle (``None``
        for the degenerate empty-lists case).
        """
        if not local_lists:
            return None

        if self.group_size == 1:
            # Same flattening contract as the multi-rank path: per-rank
            # entries are the submitted lists concatenated in order.
            flat = [v for lst in local_lists for v in lst]
            return {'kind': 'local', 'lists': [flat]}

        budget = self.timeout_s if timeout_s is None else timeout_s
        context = {'stage_tag': stage_tag,
                   'total_width': sum(len(lst) for lst in local_lists),
                   'op': 'gather_int_lists'}

        # Tensor fast path: one packed int64 tensor per rank, a single
        # `all_gather` (no pickle, one collective for all lists). Tensor
        # device must match the backend: nccl (HCCL) requires device
        # tensors (use the rank's current device); other backends (e.g.
        # gloo in CPU tests) require host tensors.
        packed = torch.tensor([v for lst in local_lists for v in lst],
                              dtype=torch.int64)
        try:
            backend = str(dist.get_backend(self.group)
                          if self.group is not None else dist.get_backend())
        except Exception:
            backend = ''
        if torch.cuda.is_available() and 'nccl' in backend.lower():
            packed = packed.to(torch.device('cuda', torch.cuda.current_device()))
        gathered_cuda = [torch.empty_like(packed) for _ in range(self.group_size)]
        try:
            work = dist.all_gather(gathered_cuda, packed, group=self.group,
                                   async_op=True)
        except Exception as exc:
            diagnostics.collect_error_diagnostic(exc, stage_tag, context)
            raise
        return {'kind': 'remote', 'work': work, 'gathered': gathered_cuda,
                'budget': budget, 'context': context}

    def wait_gather_int_lists(self, handle: Any, stage_tag: str = 'gather',
                              timeout_s: Optional[float] = None) -> List[List[int]]:
        """Await a handle from :meth:`issue_gather_int_lists` (bounded)."""
        if handle is None:
            return [[] for _ in range(self.group_size)]
        if handle['kind'] == 'local':
            return handle['lists']

        work = handle['work']
        budget = handle['budget'] if timeout_s is None else timeout_s
        context = handle['context']
        if budget is not None and budget > 0:
            bounded_wait(work, stage_tag, budget_s=budget, context=context)
        else:
            work.wait()

        # Single D2H for the whole gathered matrix, then slice per rank.
        stacked = torch.stack(handle['gathered']).cpu()
        return [row for row in stacked.tolist()]

    # -- payload exchange ----------------------------------------------------

    def all_to_all_bytes(self, send_buffer: torch.Tensor, recv_buffer: torch.Tensor,
                         send_counts: List[int], recv_counts: List[int],
                         stage_tag: str = 'all_to_all',
                         timeout_s: Optional[float] = None,
                         blocking: bool = True) -> None:
        total_send = sum(send_counts)
        total_recv = sum(recv_counts)
        if send_buffer.numel() < total_send or recv_buffer.numel() < total_recv:
            raise ValueError(
                'DeepEP transport: buffer smaller than requested exchange '
                f'(send {send_buffer.numel()} < {total_send}, '
                f'recv {recv_buffer.numel()} < {total_recv})')

        if self.group_size == 1:
            # Single rank: payload "exchange" is a local copy.
            if total_send:
                recv_buffer.narrow(0, 0, total_send).copy_(
                    send_buffer.narrow(0, 0, total_send))
            return

        budget = self.timeout_s if timeout_s is None else timeout_s
        context = {'stage_tag': stage_tag, 'op': 'all_to_all',
                   'send_bytes': total_send, 'recv_bytes': total_recv,
                   'send_counts': list(send_counts),
                   'recv_counts': list(recv_counts)}

        # NOTE: a single collective per exchange. Byte-range chunking was
        # evaluated and rejected: sender/receiver chunk edges derive from
        # different totals (send vs recv), so per-peer splits mismatch on
        # asymmetric MoE traffic (hang/corruption). Correct batching would
        # require record-aligned (row-range) chunk-major repacking — left as
        # a documented follow-up (AGENTS.md), not shipped half-right.
        keeps = []  # keep buffer references alive until completion
        try:
            work = dist.all_to_all_single(
                recv_buffer, send_buffer,
                output_split_sizes=recv_counts, input_split_sizes=send_counts,
                async_op=True)
            keeps.append((send_buffer, recv_buffer))
        except Exception as exc:
            diagnostics.collect_error_diagnostic(exc, stage_tag, context)
            raise

        if blocking:
            if budget is not None and budget > 0:
                bounded_wait(work, stage_tag, budget_s=budget, context=context)
            else:
                work.wait()
        else:
            # Async contract: establish stream ordering only (the current
            # stream waits on the collectives — non-blocking on CPU with the
            # default backend config), then return. The captured EventHandle
            # therefore fires after the payloads land. The watchdog enforces
            # the deadline (diagnostic + process escape on expiry).
            work.wait()
            watchdog_wait(work, stage_tag, budget_s=budget, context=context)


# ---------------------------------------------------------------------------
# Registry: registration / discovery / resolution (with fallback)
# ---------------------------------------------------------------------------

_REGISTRY: Dict[str, Callable[..., TransportBackend]] = {}
_EXTERNAL_CACHE: Optional[Dict[str, Callable[..., TransportBackend]]] = None
_DEFAULT_NAME: str = DEFAULT_TRANSPORT_NAME


def register_transport(name: str, factory: Callable[..., TransportBackend],
                       *, override: bool = False) -> None:
    """Register a transport factory under ``name``.

    The factory is called as ``factory(group=..., rank=..., group_size=...,
    options=...)`` and must return a :class:`TransportBackend`.
    """
    if not name:
        raise ValueError('transport name must be non-empty')
    if name in _REGISTRY and not override:
        raise KeyError(f'transport "{name}" already registered '
                       '(pass override=True to replace)')
    _REGISTRY[name] = factory


def unregister_transport(name: str) -> None:
    """Remove a previously registered transport (KeyError if absent)."""
    if name not in _REGISTRY:
        raise KeyError(f'transport "{name}" not registered')
    del _REGISTRY[name]


def set_default_transport(name: str) -> None:
    """Set the fallback/default transport name used when none is given."""
    global _DEFAULT_NAME
    _DEFAULT_NAME = name


def get_default_transport() -> str:
    return _DEFAULT_NAME


def _external_transports(force: bool = False) -> Dict[str, Callable[..., TransportBackend]]:
    """Lazily discover ``deep_ep.transport`` entry points (cached).

    Entry points from external plugin packages. Load failures are skipped
    with a structured diagnostic (a broken plugin must not break import or
    the default transport).
    """
    global _EXTERNAL_CACHE
    if _EXTERNAL_CACHE is not None and not force:
        return _EXTERNAL_CACHE

    found: Dict[str, Callable[..., TransportBackend]] = {}
    try:
        from importlib.metadata import entry_points
        eps = entry_points(group=_ENTRY_POINT_GROUP)
        for ep in eps:
            try:
                factory = ep.load()
                found[ep.name] = factory
            except Exception as exc:
                emit_diagnostic('plugin_load_error', plugin=ep.name,
                                error_type=type(exc).__name__, error=str(exc))
    except Exception:
        # importlib.metadata unavailable or broken: no external transports.
        pass
    _EXTERNAL_CACHE = found
    return found


def transport_names() -> List[str]:
    """All visible transport names (builtin + registered + entry points)."""
    names = set(_REGISTRY) | set(_external_transports())
    return sorted(names)


def resolve_transport(name: Optional[str] = None) -> Callable[..., TransportBackend]:
    """Resolve a transport factory by name, with fallback.

    Precedence: explicit ``name`` > ``DEEP_EP_TRANSPORT`` env > default.
    Unknown names fall back to the default transport with a warning
    diagnostic, unless ``DEEP_EP_TRANSPORT_STRICT=1`` (raise instead).
    """
    if name is None:
        name = os.environ.get(_ENV_TRANSPORT) or _DEFAULT_NAME

    if name in _REGISTRY:
        return _REGISTRY[name]

    external = _external_transports()
    if name in external:
        return external[name]

    if os.environ.get(_ENV_STRICT, '').strip().lower() in ('1', 'true', 'yes'):
        raise KeyError(
            f'DeepEP transport "{name}" not found (strict mode). '
            f'Known: {transport_names()}')

    emit_diagnostic('transport_fallback', requested=name,
                    resolved=_DEFAULT_NAME,
                    known=transport_names(),
                    hint='unknown transport name; falling back to default '
                         '(set DEEP_EP_TRANSPORT_STRICT=1 to forbid)')
    return _REGISTRY[_DEFAULT_NAME]


# ---------------------------------------------------------------------------
# Builtin registration
# ---------------------------------------------------------------------------

register_transport(HCCLOrchestratedTransport.name, HCCLOrchestratedTransport)
