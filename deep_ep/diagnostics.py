"""Structured diagnostics and bounded-wait escape for orchestrated transports.

Design goals (robustness iteration, v1.1):
  - **No naked deadlock**: every cross-rank stage of the HCCL-orchestrated
    path runs under a deadline. When a stage exceeds its budget, the failure
    is converted into a *bounded* event: structured diagnostic emission +
    a configured escape action (raise / process exit), instead of an
    unbounded hang. (The platform has no kernel watchdog — AGENTS.md §7.9 —
    so the bound must be enforced in the host-side orchestration layer.)
  - **Structured diagnostics**: failures/ time-outs emit one machine-parseable
    JSON line on stderr (prefix ``DEEP_EP_DIAG: ``) carrying the full stage
    state — event kind, stage label, rank/group, byte/count payloads, elapsed
    time, node fingerprint, pid — so a hang can be triaged from logs alone.
    The same structured envelope is emitted for non-timeout collective errors.

Platform note: device-side spin signaling over IPC mappings is non-viable on
this stack (AGENTS.md §5.0). All waits here are **host-side** (polling a
``torch.distributed`` Work handle), which is the only sanctioned waiting
route; nothing in this module introduces device-side waiting.
"""

import json
import os
import atexit
import sys
import time
import threading
from typing import Any, Callable, Dict, Optional

# --- knobs (read lazily so tests can monkeypatch) --------------------------

DEFAULT_TIMEOUT_S = 300.0
_TIMEOUT_ENV = 'DEEP_EP_ORCH_TIMEOUT_S'
_ACTION_ENV = 'DEEP_EP_TRANSPORT_TIMEOUT_ACTION'  # 'raise' | 'exit' | 'off'
# Fixed small poll interval: a Work.is_completed() probe costs ~1us on this
# stack (measured), so a tight fixed cadence keeps timeout detection lag
# <= the interval without meaningful CPU load. (An earlier adaptive schedule
# starting at 20ms added a full interval of dead time to every fast
# collective — v1.1 bench regression, fixed.)
_POLL_INTERVAL_S = 0.0005

_DIAG_PREFIX = 'DEEP_EP_DIAG: '


def timeout_s(default: float = DEFAULT_TIMEOUT_S) -> float:
    """Per-stage deadline in seconds; ``<= 0`` disables the bound."""
    raw = os.environ.get(_TIMEOUT_ENV)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def timeout_action() -> str:
    """Escape action on timeout: 'raise' (default), 'exit', or 'off'."""
    action = os.environ.get(_ACTION_ENV, 'raise').strip().lower()
    return action if action in ('raise', 'exit', 'off') else 'raise'


# --- structured diagnostic emission ----------------------------------------

def emit_diagnostic(event: str, **fields: Any) -> None:
    """Emit one structured diagnostic line on stderr.

    Format: ``DEEP_EP_DIAG: {json}`` — a stable prefix followed by a single
    JSON object, so both humans and log pipelines can consume it. Emission
    never raises (diagnostics must not mask the original failure).
    """
    record: Dict[str, Any] = {'event': f'deep_ep.{event}'}
    record.update(fields)
    # Attach process/node identity cheaply; keep failures silent.
    try:
        record.setdefault('pid', os.getpid())
    except Exception:
        pass
    try:
        from .fingerprint import local_node_key
        record.setdefault('node_key', local_node_key())
    except Exception:
        pass
    try:
        sys.stderr.write(_DIAG_PREFIX + json.dumps(record, separators=(',', ':'),
                                                    default=str) + '\n')
        sys.stderr.flush()
    except Exception:
        pass


class TransportTimeoutError(RuntimeError):
    """Raised (action='raise') when a collective stage exceeds its budget."""

    def __init__(self, stage: str, elapsed_s: float, budget_s: float,
                 context: Optional[Dict[str, Any]] = None):
        self.stage = stage
        self.elapsed_s = elapsed_s
        self.budget_s = budget_s
        self.context = context or {}
        super().__init__(
            f'DeepEP orchestrated transport stage "{stage}" did not complete '
            f'within {budget_s:.1f}s (elapsed {elapsed_s:.1f}s); see the '
            f'DEEP_EP_DIAG line emitted with this failure for stage state.')


# --- bounded wait -----------------------------------------------------------

def bounded_wait(work: Any, stage: str, budget_s: Optional[float] = None,
                 context: Optional[Dict[str, Any]] = None,
                 poll_interval_s: float = _POLL_INTERVAL_S,
                 on_timeout: Optional[Callable[[], None]] = None) -> None:
    """Wait for a ``torch.distributed`` Work handle under a deadline.

    Host-side polling loop (no device-side spinning, no watchdog thread):
    polls ``work.is_completed()`` until the deadline, then escapes per the
    configured action after emitting a structured diagnostic.

    Arguments:
        work: the object returned by an ``async_op=True`` collective (any
            object exposing ``is_completed()``/``wait()``; e.g.
            ``torch.distributed.Work``).
        stage: human-readable stage label for diagnostics (e.g.
            ``"dispatch.payload_exchange"``).
        budget_s: deadline in seconds; ``None`` reads the env knob;
            ``<= 0`` disables bounding (waits indefinitely).
        context: extra structured fields for the diagnostic (counts, bytes,
            operation name, ...).
        poll_interval_s: polling granularity.
        on_timeout: optional hook invoked right before the escape action
            (tests use it to record the event).

    Raises:
        TransportTimeoutError: on timeout when the action is ``'raise'``.
        SystemExit: on timeout when the action is ``'exit'``.
    """
    if budget_s is None:
        budget_s = timeout_s()
    context = dict(context or {})

    if budget_s <= 0:
        # Bounding disabled: plain wait.
        work.wait()
        return

    deadline = time.monotonic() + budget_s
    started = time.monotonic()
    interval = max(poll_interval_s, 0.0001)
    while True:
        try:
            done = work.is_completed()
        except Exception as exc:
            # Backend cannot report completion non-blockingly (or surfaced an
            # async error): degrade to a plain blocking wait — correctness
            # first; the bound is reported as degraded rather than faked.
            emit_diagnostic('collective_wait_degraded', stage=stage,
                            error_type=type(exc).__name__, error=str(exc),
                            elapsed_s=round(time.monotonic() - started, 3),
                            **context)
            work.wait()
            return
        if done:
            work.wait()  # stream-ordering completion (cheap once done)
            return
        if time.monotonic() >= deadline:
            elapsed = time.monotonic() - started
            if on_timeout is not None:
                on_timeout()
            emit_diagnostic('transport_timeout', stage=stage,
                            elapsed_s=round(elapsed, 3), budget_s=budget_s,
                            **context)
            action = timeout_action()
            if action == 'exit':
                # Escape a hang that the library cannot cancel: terminate this
                # rank with a non-zero code (spawn launchers then tear down
                # sibling ranks). Documented escape hatch, not a silent death.
                os._exit(97)
            raise TransportTimeoutError(stage, elapsed, budget_s, context)
        time.sleep(interval)


def collect_error_diagnostic(exc: BaseException, stage: str,
                             context: Optional[Dict[str, Any]] = None) -> None:
    """Emit a structured diagnostic for a non-timeout collective failure."""
    emit_diagnostic('collective_error', stage=stage,
                    error_type=type(exc).__name__, error=str(exc),
                    **(context or {}))


def watchdog_wait(works: Any, stage: str, budget_s: Optional[float] = None,
                  context: Optional[Dict[str, Any]] = None,
                  poll_interval_s: float = 0.05) -> None:
    """Deadline watchdog for fire-and-forget collectives (async path).

    Used when the orchestration returns without waiting (``async_finish``
    contract): a daemon thread polls the Work handles' completion under the
    same budget as :func:`bounded_wait`. On expiry it emits the structured
    timeout diagnostic and escapes via the configured action — but since a
    ``raise`` cannot cross threads, the async path's only escape is process
    termination (``os._exit(97)``); ``'off'`` disables even that. The thread
    is a daemon: it never outlives the process and never blocks teardown.

    **Teardown safety**: watchdog threads are registered in a module-level
    registry and joined from an ``atexit`` hook (with a stop event), so no
    thread is inside a pybind/C++ call when the interpreter finalizes —
    daemon threads racing finalization inside extension calls are a known
    C++ ``terminate``/SIGABRT source (observed on this stack; the registry
    makes process exit deterministic).

    ``budget_s <= 0`` disables the watchdog entirely.
    """
    if budget_s is None:
        budget_s = timeout_s()
    if budget_s <= 0:
        return

    if isinstance(works, (list, tuple)):
        handles = list(works)
    else:
        handles = [works]
    if not handles:
        return

    context = dict(context or {})
    deadline = time.monotonic() + budget_s
    started = time.monotonic()

    def _watch() -> None:
        while not _WATCHDOG_STOP.is_set():
            try:
                if all(h.is_completed() for h in handles):
                    return
            except Exception:
                return  # completion/error surfaced elsewhere; stay silent
            if time.monotonic() >= deadline:
                emit_diagnostic('transport_timeout', stage=stage,
                                elapsed_s=round(time.monotonic() - started, 3),
                                budget_s=budget_s, async_path=True, **context)
                if timeout_action() != 'off':
                    os._exit(97)
                return
            time.sleep(poll_interval_s)

    t = threading.Thread(target=_watch, name='deep-ep-transport-watchdog',
                         daemon=True)
    _register_watchdog_thread(t)
    t.start()


# --- watchdog thread lifecycle (teardown-safe) ------------------------------

_WATCHDOG_LOCK = threading.Lock()
_WATCHDOG_THREADS: list = []
_WATCHDOG_STOP = threading.Event()
_WATCHDOG_ATEXIT_DONE = False


def _register_watchdog_thread(t: threading.Thread) -> None:
    global _WATCHDOG_ATEXIT_DONE
    with _WATCHDOG_LOCK:
        _WATCHDOG_THREADS.append(t)
    if not _WATCHDOG_ATEXIT_DONE:
        _WATCHDOG_ATEXIT_DONE = True
        atexit.register(_shutdown_watchdogs)


def _shutdown_watchdogs() -> None:
    """atexit hook: stop + join watchdog threads before interpreter teardown."""
    _WATCHDOG_STOP.set()
    with _WATCHDOG_LOCK:
        threads = list(_WATCHDOG_THREADS)
    for t in threads:
        if t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
