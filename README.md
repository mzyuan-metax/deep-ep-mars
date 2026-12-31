[中文版](README_CN.md)

# deep-ep-mars

## 1. Overview

DeepEP is a communication library for Mixture-of-Experts (MoE) models and
expert parallelism (EP), providing high-throughput, low-latency all-to-all
GPU kernels (MoE dispatch / combine) with SM-count control and
communication-computation overlap. This repository is its **Mars HTHPCC
(hpcc) source port** on the 1.0.0 version line:

1. **Delivery architecture**: the intranode dispatch/combine path is a
   **torch.distributed (HCCL backend) orchestrated** equivalent implementation
   — size exchange via `all_gather`, payload via `all_to_all_single` (uint8
   byte stream) at the Python layer, packing/unpacking/reduction with torch
   operators;
2. **Why not the upstream architecture**: the upstream device-side IPC queue
   architecture is empirically infeasible on this hardware stack (device-side
   spin signalling deadlocks — a runtime semantic constraint, not a porting
   defect; evidence chain in [AGENTS.md](AGENTS.md) §5.0);
3. **Device kernel retained**: `get_dispatch_layout` stays a device kernel
   (local computation, verified against a pure-torch reference);
4. **API alignment**: the public Python surface (`deep_ep.Buffer`:
   `get_dispatch_layout` / `dispatch` / `combine`, async event overlap) is
   aligned with upstream; the layout contract matches upstream intranode
   (grouped by source rank, ascending tokens within group);
5. **v1.1 iteration line**: pluggable transport strategy, node fingerprint
   detection, timeout escape with structured diagnostics, and orchestration
   tuning (details in [AGENTS.md](AGENTS.md) §5.2).

> Upstream source: [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP) (MIT license).

### Versions

| Upstream version | Branch | Status | Highlights |
|---|---|---|---|
| 1.0.0 | `main` (default) | Ported & verified | HCCL-orchestrated intranode dispatch/combine; v1.1 iteration (transport / fingerprint / diagnostics / tuning); perf baseline |
| 1.0.0 | `1.0.0` | Released (tag `v1.0.0`) | Initial port baseline of the 1.0.0 line |
| 1.0.0 (v1.1 iteration) | `1.1.0` | Released (tag `v1.1.0`) | v1.1 iteration tree, equivalent to `main` (tag `v1.1.0` marks the v1.1 baseline) |

## 2. Features

**Supported**:

1. Intranode EP dispatch/combine (2/4/8 ranks) via HCCL-orchestrated
   cross-GPU communication; layout contract aligned with upstream intranode
   (grouped by source rank, ascending tokens within group);
2. `get_dispatch_layout` device kernel (per-rank / per-expert token counts,
   is_token_in_rank);
3. Payload: BF16, FP32 (combine reduction types); arbitrary-dtype token data
   transported byte-transparently; FP8-quantized tokens as opaque bytes
   (incl. per-token scale path);
4. Async path with event overlap (`EventOverlap`, `Buffer.capture()`);
5. v1.1: pluggable transport registry (entry-point plugins), node fingerprint
   single-node guard, bounded-wait timeout escape + structured diagnostics,
   orchestration tuning (fused size exchange, issue-before-pack overlap).

**Not supported** (honest gaps, explicit errors on call):

1. Low-latency mode (NVSHMEM IBGDA pure RDMA lineage absent on this stack);
2. Internode mode (NVSHMEM IBRC cross-node queues absent);
3. FP8/FP4 **compute** (hardware gating; byte-level transport only);
4. Cached-handle re-dispatch and `num_worst_tokens > 0` (HCCL path requires
   host-side size sync).

Details and per-item lists: [AGENTS.md](AGENTS.md) §7 and
[mars/reports/](mars/reports/).

## 3. Functionality

Core capabilities: MoE expert-parallel dispatch/combine for inference and
training stacks (intranode EP), layout computation for token routing, async
communication-computation overlap.

**Test coverage** (real-machine verified; four-state lists in
[mars/reports/](mars/reports/), itemized in [mars/docs/](mars/docs/),
reproducible via [mars/tests/run_all.sh](mars/tests/run_all.sh)):

1. Operators: 3/6 verified (coverage 50.0%) — device layout kernel +
   dispatch packing / combine unpack-reduce primitives, all verified against
   pure-torch reference (dual-GPU gate 16/16 combinations); the 3 unsupported
   items are platform capability gaps (hardware gating / NVSHMEM lineage);
2. Function API: 17/22 verified (coverage 77.3%) — intranode main path +
   v1.1 transport/fingerprint/diagnostics surface fully supported; the 5
   unsupported items are all NVSHMEM/RDMA lineage (explicit errors);
3. Vendor-oracle track unavailable (no vendor prebuilt wheel; verification
   track = port vs pure-torch reference, honestly noted).

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints:
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Port DeepEP to Mars HTHPCC. Execute the steps in order, report each step,
stop on failure:
1. Detect environment: Mars GPU driver / HTHPCC SDK in place (htcc, cu-bridge, HCCL);
2. Get source: clone this repository (or use the provided source tree);
3. Build: cu-bridge chain (nvcc->cucc->htcc); export env vars;
   python setup.py bdist_wheel;
4. Install: into an isolated venv — pip install --no-index --no-deps dist/deep_ep-*.whl;
5. Run Demo & verify: bash mars/tests/run_all.sh (one-click);
   dual-GPU gate adds --with-dual.
```

## 5. Build

```bash
export CUDA_HOME=$HOME/fa-cudir
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
python setup.py bdist_wheel
```

Details: [mars/QUICK_START.md](mars/QUICK_START.md) §1.

## 6. Verify

```bash
bash mars/tests/run_all.sh
```

Details: [mars/QUICK_START.md](mars/QUICK_START.md) §2.

## 7. Run (Demo)

```bash
torchrun --nproc-per-node=2 your_moe_script.py
```

Minimal intranode dispatch/combine usage pattern:
[mars/QUICK_START.md](mars/QUICK_START.md) §3.

## 8. Requirements

1. Hardware: Mars GPU (intranode gate verified on 2 GPUs; 2/4/8-rank paths);
2. Software: HTHPCC SDK ≥ 3.10.2.6 (htcc/cu-bridge + HCCL);
3. Key dependencies (full pinned versions in the dependency file):

| Dependency | Version | Notes |
|---|---|---|
| Mars PyTorch | 2.13.1 | torch.distributed, nccl backend = HCCL |

Dependency single source of truth: [mars/DEPS.md](mars/DEPS.md);
installer: `mars/scripts/install_deps.sh`.

## 9. Release Status

1. Each version line is released as a tag with a GitHub Release carrying the
   prebuilt wheel attachment — see the
   [Releases](https://github.com/mzyuan-metax/deep-ep-mars/releases) page
   for the current tag / Release matrix;
2. License: MIT (upstream DeepEP); if this work helps your research, please
   cite the original paper (bibtex per upstream README / AGENTS.md).

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.