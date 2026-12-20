#!/usr/bin/env bash
# v1.1 HCCL orchestration tuning matrix runner.
#
# Runs tests/bench_transport.py once per HCCL environment profile. HCCL_*
# variables must be set BEFORE the process group is created (the benchmark
# spawns ranks internally, so profiles are applied via the child environment
# here). Results: one BENCH_RESULT {json} line per config, tee'd per-config
# logs under results/.
#
# Usage:  bash tests/bench_matrix.sh [results_dir]     (default: ./bench_results)
# Notes:  - staggered starts are handled inside the benchmark;
#         - run one config at a time (shared GPUs);
#         - all variables below are documented SDK/HCCL tuning knobs;
#           unset = HCCL default.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
RESULTS="${1:-"$HERE/../bench_results"}"
mkdir -p "$RESULTS"
COMMON_ENV=(BENCH_TOKENS="${BENCH_TOKENS:-4096}" BENCH_HIDDEN="${BENCH_HIDDEN:-7168}"
            BENCH_ITERS="${BENCH_ITERS:-20}" BENCH_WARMUP="${BENCH_WARMUP:-5}")

run_config() {
    local tag="$1"; shift
    local log="$RESULTS/${tag}.log"
    echo "=== [bench-matrix] config: ${tag} ==="
    env "${COMMON_ENV[@]}" BENCH_TAG="$tag" "$@" \
        python "$HERE/bench_transport.py" >"$log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "=== [bench-matrix] config ${tag} FAILED (rc=$rc); see $log ==="
        return $rc
    fi
    grep '^BENCH_RESULT ' "$log" | sed 's/^BENCH_RESULT //' \
        >>"$RESULTS/results.jsonl"
    grep '^BENCH_RESULT ' "$log"
}

: >"$RESULTS/results.jsonl"

# 1. baseline (HCCL defaults; the v1.0 comparison point)
run_config baseline

# 2. AllToAll optimization switch (SDK manual: AllToAll-heavy workloads)
run_config a2a_opt HCCL_OPTIMIZATION_A2A=1

# 3. baseline + launch-mode tuning (skip redundant L2 flush; small-kernel
#    latency) — may affect co-located BLAS kernels, A/B here only
run_config launch_mode HPCC_LAUNCH_MODE=1

# 4. active wait (lower CPU latency, higher CPU load)
run_config active_wait FORCE_ACTIVE_WAIT=2

# 5. write-back cache behavior tuning
run_config writeback HCCL_FAST_WRITE_BACK=1 HCCL_EARLY_WRITE_BACK=15

# 6. PCIe buffer mode (open the PCIe link path)
run_config pcie_buf HCCL_PCIE_BUFFER_MODE=1

# 7. channel count floor (more channels for small messages)
run_config nchannels HCCL_MIN_NCHANNELS=8

# 8. combination of the manual's "extreme performance" set
run_config combo_a2a_launch HCCL_OPTIMIZATION_A2A=1 HPCC_LAUNCH_MODE=1
run_config combo_full HCCL_OPTIMIZATION_A2A=1 HPCC_LAUNCH_MODE=1 \
    FORCE_ACTIVE_WAIT=2 HCCL_FAST_WRITE_BACK=1 HCCL_EARLY_WRITE_BACK=15

echo "=== [bench-matrix] done; aggregate: $RESULTS/results.jsonl ==="