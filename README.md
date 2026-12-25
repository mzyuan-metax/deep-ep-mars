[中文版](README_CN.md)

# deep-ep-mars

## 1. Overview

DeepEP is a communication library for Mixture-of-Experts (MoE) models and
expert parallelism (EP), providing high-throughput, low-latency all-to-all
GPU kernels (MoE dispatch / combine) with SM-count control and
communication-computation overlap. This repository is its **Mars HTHPCC
(hpcc) source port** on the 1.0.0 version line: the intranode
dispatch/combine path is delivered as a **torch.distributed (HCCL backend)
orchestrated** equivalent implementation — the upstream device-side IPC queue
architecture is empirically infeasible on this hardware stack (device-side
spin signalling deadlocks; a runtime semantic constraint, not a porting
defect), so size exchange uses `all_gather` and payload uses
`all_to_all_single` (uint8 byte stream) at the Python layer, with
`get_dispatch_layout` kept as a device kernel. The public Python API surface
(`deep_ep.Buffer`: `get_dispatch_layout` / `dispatch` / `combine`, async
event overlap) is aligned with upstream. A v1.1 iteration line adds a
pluggable transport strategy, node fingerprint detection, timeout escape with
structured diagnostics, and orchestration tuning.

> Upstream source: [deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP) (MIT license).
> Upstream README backup: not applicable (this README is the port document;
> upstream tree carries no separate README backup need — see AGENTS.md).

### Versions

| Upstream version | Branch | Status | Highlights |
|---|---|---|---|
| 1.0.0 line | `main` + `1.0.0` + `1.1.0` | Ported & verified | HCCL-orchestrated intranode dispatch/combine; device layout kernel; v1.1 transport/fingerprint/diagnostics/tuning (1.1.0 tree == main) |

## 2. Features

**Supported**:
- Intranode EP dispatch/combine (2/4/8 ranks) via HCCL-orchestrated
  cross-GPU communication; layout contract aligned with upstream intranode
  (grouped by source rank, ascending tokens within group);
- `get_dispatch_layout` device kernel (per-rank / per-expert token counts,
  is_token_in_rank);
- Payload: BF16, FP32 (combine reduction types); arbitrary-dtype token data
  transported byte-transparently; FP8-quantized tokens as opaque bytes
  (incl. per-token scale path);
- Async path with event overlap (`EventOverlap`, `Buffer.capture()`);
- v1.1: pluggable transport registry (entry-point plugins), node fingerprint
  single-node guard, bounded-wait timeout escape + structured diagnostics,
  orchestration tuning (fused size exchange, issue-before-pack overlap).

**Not supported** (honest gaps, explicit errors on call):
- Low-latency mode (NVSHMEM IBGDA pure RDMA lineage absent on this stack);
- Internode mode (NVSHMEM IBRC cross-node queues absent);
- FP8/FP4 **compute** (hardware gating; byte-level transport only);
- Cached-handle re-dispatch and `num_worst_tokens > 0` (HCCL path requires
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

- Operators: 3/6 verified (coverage 50.0%) — device layout kernel +
  dispatch packing / combine unpack-reduce primitives, all verified against
  pure-torch reference (dual-GPU gate 16/16 combinations); the 3 unsupported
  items are platform capability gaps (hardware gating / NVSHMEM lineage).
- Function API: 17/22 verified (coverage 77.3%) — intranode main path +
  v1.1 transport/fingerprint/diagnostics surface fully supported; the 5
  unsupported items are all NVSHMEM/RDMA lineage (explicit errors).
- Vendor-oracle track unavailable (no vendor prebuilt wheel; verification
  track = port vs pure-torch reference, honestly noted).

## 4. Prompt

```text
Port DeepEP to Mars HTHPCC.
Build: cu-bridge chain (nvcc->cucc->htcc), python setup.py bdist_wheel.
Verify: bash mars/tests/run_all.sh  (GPU1 + flock; one-click)
Dual-GPU gate: bash mars/tests/run_all.sh --with-dual
```

Full prompt and constraints: [mars/QUICK_START.md](mars/QUICK_START.md).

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

- Hardware: Mars GPU (intranode gate verified on 2 GPUs; 2/4/8-rank paths);
- Software: HTHPCC SDK ≥ 3.10.2.6 (htcc/cu-bridge + HCCL);
- Key dependencies:

| Dependency | Version |
|---|---|
| Mars PyTorch | 2.13.1 (torch.distributed, nccl backend = HCCL) |
| Python | 3.12 |

Dependency single source of truth: [mars/DEPS.md](mars/DEPS.md);
installer: `mars/scripts/install_deps.sh`.

## 9. Release

- Tag `v1.0.0` + GitHub Release (prebuilt wheel attachment);
  Releases page: https://github.com/mzyuan-metax/deep-ep-mars/releases
- License: MIT (upstream DeepEP); citation per upstream bibtex (see
  AGENTS.md / upstream README).

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
