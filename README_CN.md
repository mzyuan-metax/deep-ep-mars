[English](README.md)

# deep-ep-mars

## 1. 概述

DeepEP 是面向混合专家模型（MoE）与专家并行（EP）的通信库，提供高吞吐、低延迟的
all-to-all GPU 内核（即 MoE dispatch / combine），并支持 SM 数量控制与通信-计算重叠。
本仓库是 DeepEP 1.0.0 版本线在 Mars HTHPCC 软件栈上的源码移植：节点内（intranode）
dispatch/combine 通路采用 **HCCL 编排式**实现（torch.distributed HCCL 后端：张量
all_gather 尺寸交换 + all_to_all_single 字节流，主机侧打包/解包/归约），Python API 面
（`deep_ep.Buffer` 的 `get_dispatch_layout` / `dispatch` / `combine`、异步事件重叠）与
上游对齐。上游的设备侧 IPC 队列通信架构经实证在本硬件栈上不可行（设备侧自旋信令死锁，
属运行时语义约束），故以 HCCL 集合通信实现语义等价替代——结论、证据链与影响面详见
[AGENTS.md](AGENTS.md) §5.0。v1.1 在此基础上增强：跨卡移动抽象为**可插拔 transport
策略**（注册/发现/回退，外部插件包可挂载实验性后端）、**节点指纹检测**（单节点契约
守卫）、**超时逃逸 + 结构化诊断**（编排阶段有界等待，不再裸死锁）与编排层调优
（尺寸交换融合/重叠）——详见 [AGENTS.md](AGENTS.md) §5.2。

> 上游源：[deepseek-ai/DeepEP](https://github.com/deepseek-ai/DeepEP)（MIT 许可证）。

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 1.0.0 线 | `main` + `1.0.0` + `1.1.0` | 已移植并验证 | HCCL 编排式 intranode dispatch/combine；设备布局内核；v1.1 transport/指纹/诊断/调优（1.1.0 树与 main 等价） |

## 2. 特性

**支持**：
- 节点内 EP dispatch/combine（intranode 模式）：2/4/8 rank，HCCL 编排式跨卡通信
  （torch.distributed HCCL 后端：all_gather 尺寸交换 + all_to_all_single 字节流），
  布局契约与上游 intranode 对齐（按源 rank 分组、组内 token 升序）；
- `get_dispatch_layout`：token 路由布局计算内核（每 rank token 数 / 每专家 token 数 /
  is_token_in_rank）；
- dispatch/combine 载荷：BF16、FP32（combine 归约类型）；任意 dtype 的 token 数据按
  字节透明传输；FP8 量化 token 仅作**不透明字节**传输（含 per-token scale 通路；
  FP8 计算本身不在本栈支持范围）；
- 异步路径 + 事件重叠（`EventOverlap`、`Buffer.capture()`）；
- v1.1：可插拔 transport 注册表（entry-point 插件）、节点指纹单节点守卫、
  有界等待超时逃逸 + 结构化诊断、编排调优（尺寸交换融合、issue-before-pack 重叠）。

**不支持**（诚实缺口，调用即抛明确错误）：
- 低延迟模式（NVSHMEM IBGDA 纯 RDMA 谱系本栈不存在）；
- 跨节点模式（NVSHMEM IBRC 跨节点队列不存在）；
- FP8/FP4 **计算**（硬件门控；仅字节级传输）；
- 缓存句柄二次 dispatch 与 `num_worst_tokens > 0`（HCCL 路径必然主机侧尺寸同步）。

逐项清单与细节：[AGENTS.md](AGENTS.md) §7 与 [mars/reports/](mars/reports/)。

## 3. 功能

核心能力：面向推理/训练栈的 MoE 专家并行 dispatch/combine（intranode EP）、
token 路由布局计算、通信-计算异步重叠。

**测试覆盖**（真机验证；四态清单见 [mars/reports/](mars/reports/)，逐项明细见
[mars/docs/](mars/docs/)，可复现入口 [mars/tests/run_all.sh](mars/tests/run_all.sh)）：

- 算子：3/6 验证通过（覆盖率 50.0%）——设备布局内核 + dispatch 打包/combine
  解包归约原语，纯 torch 参考对拍（双卡门禁 16/16 组合）；3 项不支持均为平台
  能力缺口（硬件门控 / NVSHMEM 谱系）。
- 函数 API：17/22 验证通过（覆盖率 77.3%）——intranode 主路径 + v1.1
  transport/指纹/诊断面全数支持；5 项不支持均为 NVSHMEM/RDMA 谱系（明确报错）。
- 厂商 oracle 轨不可用（厂商预编译 wheel 不可得；验证轨道 = 移植产物 vs 纯
  torch 参考，如实标注）。

## 4. 提示词

```text
将 DeepEP 移植到 Mars HTHPCC。
构建：cu-bridge 链（nvcc→cucc→htcc），python setup.py bdist_wheel。
验证：bash mars/tests/run_all.sh  （GPU1 + flock；一键）
双卡门禁：bash mars/tests/run_all.sh --with-dual
```

完整版与约束见 [mars/QUICK_START.md](mars/QUICK_START.md)。

## 5. 编译

```bash
export CUDA_HOME=$HOME/fa-cudir
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
python setup.py bdist_wheel
```

详细步骤见 [mars/QUICK_START.md](mars/QUICK_START.md) §1。

## 6. 验证

```bash
bash mars/tests/run_all.sh
```

详细见 [mars/QUICK_START.md](mars/QUICK_START.md) §2。

## 7. 运行（Demo）

```bash
torchrun --nproc-per-node=2 your_moe_script.py
```

intranode dispatch/combine 最小使用模式见 [mars/QUICK_START.md](mars/QUICK_START.md) §3。

## 8. Requirements

- 硬件：Mars GPU（双卡门禁 2 卡验证；2/4/8 rank 路径）；
- 软件门槛：HTHPCC SDK ≥ 3.10.2.6（htcc/cu-bridge + HCCL）；
- 关键依赖：

| 依赖 | 版本 |
|---|---|
| Mars PyTorch | 2.13.1（torch.distributed，nccl 后端=HCCL） |
| Python | 3.12 |

依赖单一事实源：[mars/DEPS.md](mars/DEPS.md)；安装脚本：`mars/scripts/install_deps.sh`。

## 9. Release 情况

- tag `v1.0.0` + GitHub Release（预编译 wheel 附件）；Releases 页：
  https://github.com/mzyuan-metax/deep-ep-mars/releases
- 许可：MIT（上游 DeepEP）；引用见上游 bibtex（AGENTS.md / 上游 README）。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
