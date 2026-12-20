# deep-ep-mars

## 概述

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
> **Mars 版本**：`deep_ep1.0.0-hpcc3.10.2.6` —— 本仓发布版本标识；其余版本线信息见
> tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 节点内 EP dispatch/combine（intranode 模式）：2/4/8 rank，HCCL 编排式跨卡通信
  （torch.distributed HCCL 后端：all_gather 尺寸交换 + all_to_all_single 字节流），
  布局契约与上游 intranode 对齐（按源 rank 分组、组内 token 升序）；
- `get_dispatch_layout`：token 路由布局计算内核（每 rank token 数 / 每专家 token 数 / is_token_in_rank）；
- dispatch/combine 载荷：BF16、FP32（combine 归约类型）；任意 dtype 的 token 数据按字节透明传输；
- FP8 量化 token 的**字节级传输**（含 per-token scale 通路；FP8 计算本身不在本栈支持范围，见下）；
- top-k 索引/权重随 token 分发与归约（本地专家索引变换、-1 槽位语义与上游一致）；
- `async_finish` 异步完成、`previous_event` 事件重叠、`Buffer.capture()`；
- 专家对齐（`expert_alignment`）与每专家接收计数回传；
- INT8/FP16/BF16 规格内数据类型（通信域按字节搬运，不受计算精度门控影响）；
- **v1.1**：可插拔 transport 策略接口（`TransportBackend`；默认 `hccl_orchestrated`；
  外部插件经 `deep_ep.transport` entry-point 组挂载；`DEEP_EP_TRANSPORT` 选择/回退）；
- **v1.1**：节点指纹检测（boot_id → machine-id → hostname；拓扑双层检测；Buffer
  构造期单节点守卫）；
- **v1.1**：超时逃逸 + 结构化诊断（`DEEP_EP_ORCH_TIMEOUT_S` 有界等待；stderr
  `DEEP_EP_DIAG: {json}` 诊断行；`DEEP_EP_TRANSPORT_TIMEOUT_ACTION` 逃逸动作）；
- **v1.1**：编排调优（尺寸交换融合为单集合 + 尺寸交换/打包重叠；HCCL 环境变量
  调优矩阵脚本 `tests/bench_matrix.sh`）。

**不支持 / 已知限制**：
- 跨节点（internode）dispatch/combine：依赖 NVSHMEM，本栈不存在——调用即报明确错误（诚实缺口）；
- 低延迟模式（low-latency mode）：依赖 NVSHMEM IBGDA 纯 RDMA 通路——同上（诚实缺口）；
- 缓存句柄（cached handle）二次 dispatch 与 `num_worst_tokens > 0`：HCCL 编排路径为主机侧
  同步尺寸，相应优化不适用——调用即报明确错误；
- 设备侧 IPC 队列通信（上游原生架构）：经实证在本硬件栈上死锁（运行时语义约束），不交付
  ——评估证据见 AGENTS.md §5.0；
- FP8/FP4 计算：非本硬件支持范围（量化门控）；FP8 仅作为不透明字节在 dispatch 中传输；
- MNNVL（多节点 NVLink）：不适用；
- combine 归约类型仅 BF16/FP32（与上游 1.0.0 的 `SWITCH_TYPES` 一致）；
- 性能谱与上游不同（主机侧集合通信编排，无设备侧自旋流水），未做参数调优，详见 AGENTS.md。
  （更正：此为 v1.0 状态；v1.1 已做编排层调优——融合尺寸交换/重叠/HCCL env 调优面，
  量化数据与后续项见 AGENTS.md §5.2.4/§6。）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 1.1.0 | v1.0.0 全部 + transport 策略扩展点 + 节点指纹 + 超时逃逸/结构化诊断 + 编排调优；验证状态见 AGENTS.md §6 |
| `main` | 1.0.0 | intranode dispatch/combine + 布局内核 + 缓存句柄/异步事件通路；internode/低延迟模式为诚实缺口 |
| `1.0.0` | 1.0.0 | 与 `main` 同内容（版本分支） |

## 编译

前置条件：Mars HTHPCC 软件栈（SDK 含 cu-bridge 工具链）、Python 3.12 venv（含 Mars 版
PyTorch）、构建依赖（setuptools/wheel/ninja）。完整环境变量与包装目录见 [AGENTS.md](AGENTS.md)。

```bash
export CUDA_HOME=$HOME/fa-cudir HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
MAX_JOBS=16 python setup.py bdist_wheel
```

## 验证

```bash
# 单卡冒烟（Buffer 构造 / IPC 句柄 / 布局内核对拍 torch 参考）
python tests/test_smoke_layout.py

# 双卡 intranode dispatch/combine 正确性（2 rank，各占一卡）
python tests/test_intranode.py

# v1.1 功能测试（GPU-free：transport 接口契约/节点指纹/超时诊断）
python tests/test_transport_registry.py
python tests/test_fingerprint.py
python tests/test_timeout_diag.py

# v1.1 编排调优 benchmark（双卡；JSON 结果行 / HCCL env 矩阵）
python tests/bench_transport.py
bash tests/bench_matrix.sh
```

测试条件：2 × Mars GPU（单机）、Mars 版 PyTorch 与 HPCC SDK 环境；双卡门禁 16/16
组合通过（bf16/fp32 × top-k × 异步 × 事件前置），逐项测试数据在
[AGENTS.md](AGENTS.md)。

## 运行

```bash
pip install deep_ep-1.1.0+deep.ep1.0.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
```

- Demo 案例：`torch.distributed` 初始化 EP 组后构造 `deep_ep.Buffer(group, num_nvl_bytes)`，
  调用 `buffer.get_dispatch_layout(topk_idx, num_experts)` 获取路由布局，`buffer.dispatch(x, ...)`
  分发 token、专家计算后 `buffer.combine(x, handle, ...)` 归约回原 rank（完整可运行示例见
  `tests/test_intranode.py`）；
- 模型：通信库本身与模型无关；验证使用合成 MoE 路由数据（4096 token × 7168 hidden × top-8）；
- 算子性能：正确性门控优先，性能基线待调优（见 AGENTS.md「已知限制」）。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作：

```bibtex
@misc{deepep2025,
      title={DeepEP: an efficient expert-parallel communication library},
      author={Chenggang Zhao and Shangyan Zhou and Liyue Zhang and Chengqi Deng and Zhean Xu and Yuxuan Liu and Kuai Yu and Jiashi Li and Liang Zhao},
      year={2025},
      publisher = {GitHub},
      howpublished = {\url{https://github.com/deepseek-ai/DeepEP}},
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.