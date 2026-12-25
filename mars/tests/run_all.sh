#!/usr/bin/env bash
# deep-ep-mars functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh                 # default: GPU-free suites + single-GPU smoke
#   bash mars/tests/run_all.sh --with-dual     # additionally run the 2-GPU intranode gate
#                                              # (needs BOTH GPUs free; auto-skipped otherwise)
#
# Conditions / behavior:
# - Branch-adaptive: the v1.1 suites (transport registry / fingerprint /
#   timeout diagnostics / gloo integration) run only when the corresponding
#   modules exist; on the 1.0.0 tree they are SKIPPED with a note (the 1.0.0
#   gate evidence is the 2-rank intranode run recorded in AGENTS.md).
# - Auto-exports HPCC_PATH=/opt/hpcc when unset and present, and extends
#   LD_LIBRARY_PATH with the SDK runtime dirs.
# - Pins CUDA_VISIBLE_DEVICES (default GPU1 on the shared real machine, where
#   GPU0 may serve external workloads) and takes the GPU queue lock via
#   `flock -w $GPU_LOCK_TIMEOUT` (default 7200s) on $GPU_LOCK (default
#   $HOME/.gpu-test.lock); re-execs itself under the lock.
# - Repo-root self-check: this script lives in <repo>/mars/tests, so the repo
#   root is two levels up; it must contain setup.py and deep_ep/. A failed
#   self-check exits 4 (guards against wrong relative-depth assumptions).
# - Interpreter: $PYTHON override, else $HOME/venv-deepep/bin/python (the
#   project venv with the deep_ep wheel installed), else python3.
# - Every suite runs under `timeout $SUITE_TIMEOUT` (default 900s); the
#   2-GPU gate uses $DUAL_TIMEOUT (default 1800s).
# - Exit codes: 0 = all executed suites passed; 1 = a suite failed;
#   2 = environment/precondition failure (no interpreter, deep_ep_cpp
#   missing, ...); 3 = unused; 4 = repo-root self-check failed.
# - Run log is written to mars/reports/run-<UTC timestamp>.log (gitignored).
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WITH_DUAL=0
[ "${1:-}" = "--with-dual" ] && WITH_DUAL=1

# ---- repo-root self-check (relative depth guard) ---------------------------
if [ ! -f "$ROOT/setup.py" ] || [ ! -d "$ROOT/deep_ep" ] || [ ! -d "$ROOT/tests" ]; then
    echo "run_all.sh: repo-root self-check FAILED (expected setup.py + deep_ep/ + tests/ under $ROOT;" >&2
    echo "            script at $HERE — check the mars/tests relative depth)" >&2
    exit 4
fi

# ---- run log (outermost invocation only; survives the flock re-exec) -------
if [ "${_DEEP_EP_TEE:-0}" != "1" ]; then
    export _DEEP_EP_TEE=1
    LOGFILE="$ROOT/mars/reports/run-$(date -u +%Y%m%dT%H%M%SZ).log"
    mkdir -p "$(dirname "$LOGFILE")"
    exec > >(tee -a "$LOGFILE") 2>&1
    echo "run_all.sh: log -> $LOGFILE"
fi

# ---- environment -----------------------------------------------------------
if [ -z "${HPCC_PATH:-}" ] && [ -d /opt/hpcc ]; then
    export HPCC_PATH=/opt/hpcc
fi
if [ -n "${HPCC_PATH:-}" ]; then
    export LD_LIBRARY_PATH="${HPCC_PATH}/ompi/lib:${HPCC_PATH}/lib64:${HPCC_PATH}/lib:${HPCC_PATH}/htgpu_llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

PY="${PYTHON:-}"
if [ -z "$PY" ] && [ -x "$HOME/venv-deepep/bin/python" ]; then
    PY="$HOME/venv-deepep/bin/python"
fi
if [ -z "$PY" ]; then
    for c in python3 python; do
        if command -v "$c" >/dev/null 2>&1; then PY="$(command -v "$c")"; break; fi
    done
fi
if [ -z "$PY" ]; then
    echo "run_all.sh: no python interpreter found (set PYTHON=...)" >&2
    exit 2
fi
if ! "$PY" -c "import torch, deep_ep_cpp" >/dev/null 2>&1; then
    echo "run_all.sh: precondition FAILED — '$PY' cannot import torch + deep_ep_cpp;" >&2
    echo "            install the deep_ep wheel into this interpreter first" >&2
    exit 2
fi

# Test the repo tree's Python layer (the compiled deep_ep_cpp extension is
# supplied by the installed wheel; the C++ layer is identical across the
# 1.0.0/1.1.0 trees). This also makes the single-GPU smoke exercise the
# checked-out branch's buffer.py rather than only the installed wheel.
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# GPU pin: default GPU1 on the shared 2-GPU real machine (GPU0 may serve
# external workloads); override via CUDA_VISIBLE_DEVICES.
if [ "$WITH_DUAL" -eq 1 ]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
fi

SUITE_TIMEOUT="${SUITE_TIMEOUT:-900}"
DUAL_TIMEOUT="${DUAL_TIMEOUT:-1800}"

# ---- GPU queue lock (real machine only; re-exec under flock) ---------------
GPU_LOCK="${GPU_LOCK:-$HOME/.gpu-test.lock}"
if [ "${_DEEP_EP_LOCKED:-0}" != "1" ] && command -v flock >/dev/null 2>&1 \
        && [ -d "$(dirname "$GPU_LOCK")" ]; then
    export _DEEP_EP_LOCKED=1
    exec flock -w "${GPU_LOCK_TIMEOUT:-7200}" "$GPU_LOCK" bash "$0" "${1:-}"
fi

# ---- GPU idle precheck (informational; hard gate is the lock) --------------
if command -v ht-smi >/dev/null 2>&1; then
    echo "== ht-smi (pre-run) =="
    ht-smi 2>/dev/null | tail -8 || true
fi

# ---- suite execution -------------------------------------------------------
declare -a RESULTS=()
overall=0

# -- GPU-free functional suites ----------------------------------------------
# tests/test_api_surface.py runs on every branch (config/pure-computation
# surface + RDMA guards exist on both 1.0.0 and 1.1.0 trees); the v1.1
# suites run only when their modules exist (skipped with a note on 1.0.0).
for s in mars/tests/test_api_surface.py \
         tests/test_transport_registry.py tests/test_fingerprint.py \
         tests/test_timeout_diag.py tests/test_transport_gloo.py; do
    mod="$(echo "$s" | sed 's#.*test_##; s#\.py##')"
    case "$mod" in
        api_surface)                     need="" ;;  # branch-independent
        transport_registry|transport_gloo) need="deep_ep/transport.py" ;;
        fingerprint)                       need="deep_ep/fingerprint.py" ;;
        timeout_diag)                      need="deep_ep/diagnostics.py" ;;
    esac
    echo
    echo "===== $s ====="
    if [ -n "$need" ] && [ ! -f "$ROOT/$need" ]; then
        echo "SKIP: $need not present on this branch (v1.1 module) — nothing to test here"
        RESULTS+=("SKIP $s (branch lacks $need)")
        continue
    fi
    if ! timeout "$SUITE_TIMEOUT" "$PY" "$ROOT/$s"; then
        rc=$?
        echo "----- $s: runner-observed failure (rc=$rc)" >&2
        RESULTS+=("FAIL $s")
        overall=1
    else
        RESULTS+=("PASS $s")
    fi
done

# -- single-GPU smoke (layout kernel vs pure-torch reference) ----------------
echo
echo "===== tests/test_smoke_layout.py (GPU: $CUDA_VISIBLE_DEVICES) ====="
if ! timeout "$SUITE_TIMEOUT" "$PY" "$ROOT/tests/test_smoke_layout.py"; then
    rc=$?
    echo "----- test_smoke_layout.py: runner-observed failure (rc=$rc)" >&2
    RESULTS+=("FAIL tests/test_smoke_layout.py")
    overall=1
else
    RESULTS+=("PASS tests/test_smoke_layout.py")
fi

# -- optional 2-GPU intranode gate (needs both GPUs free) --------------------
echo
if [ "$WITH_DUAL" -eq 1 ]; then
    n_gpu="$("$PY" -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 0)"
    if [ "$n_gpu" -lt 2 ]; then
        echo "SKIP tests/test_intranode.py: only $n_gpu GPU(s) visible — 2-GPU gate needs a dual-free window"
        RESULTS+=("SKIP tests/test_intranode.py (needs 2 GPUs)")
    else
        echo "===== tests/test_intranode.py (2 ranks, GPUs: $CUDA_VISIBLE_DEVICES) ====="
        if ! timeout "$DUAL_TIMEOUT" "$PY" "$ROOT/tests/test_intranode.py"; then
            rc=$?
            echo "----- test_intranode.py: runner-observed failure (rc=$rc)" >&2
            RESULTS+=("FAIL tests/test_intranode.py")
            overall=1
        else
            RESULTS+=("PASS tests/test_intranode.py")
        fi
    fi
else
    echo "SKIP tests/test_intranode.py (2-GPU gate): not requested (pass --with-dual;"
    echo "     requires a window where BOTH GPUs are free). Recorded gate evidence:"
    echo "     16/16 combos, 2026-12-20 (v1.0 tree) and 2026-12-22 (v1.1 tree) — see AGENTS.md §6."
    RESULTS+=("SKIP tests/test_intranode.py (default; --with-dual to run)")
fi

# ---- summary ---------------------------------------------------------------
echo
echo "===== RUNNER SUMMARY ====="
for r in "${RESULTS[@]}"; do echo "  $r"; done
if [ "$overall" -eq 0 ]; then
    echo "OVERALL: ALL EXECUTED SUITES PASS"
else
    echo "OVERALL: FAIL (see per-suite output above and the run log)"
fi

# ---- GPU release recheck (informational) -----------------------------------
if command -v ht-smi >/dev/null 2>&1; then
    echo
    echo "== ht-smi (post-run; Process section must show no leftover processes) =="
    ht-smi 2>/dev/null | tail -8 || true
fi

exit "$overall"
