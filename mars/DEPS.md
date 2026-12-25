# DEPS — 依赖清单 — deep-ep-mars

> C++/Python 混合项目依赖单一事实源（上游 requirements 不适用：本包无独立
> Python 依赖，运行依赖即 Mars torch + SDK）。精确版本锁定以此文件为准。

## 运行依赖

| 依赖 | 版本 | 说明 |
|---|---|---|
| Mars 版 PyTorch | 2.13.1+torch2.13.1-hpcc3.10.2.6 | torch.distributed（nccl 后端=HCCL）编排路径的通信与算子基础 |
| HTHPCC SDK | ≥ 3.10.2.6 | `/opt/hpcc`：htcc/cu-bridge 工具链 + hccl.h/libhccl.so + hc_runtime |
| deep_ep wheel | 本仓构建产物 | `deep_ep-1.1.0+deep.ep1.0.0.hpcc3.10.2.6-*.whl`（包名保持上游 `deep_ep`） |

## 构建依赖

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | 3.12 | conda-py312 |
| setuptools / wheel / ninja | 任意近期版 | torch CUDAExtension 构建 |
| cu-bridge 包装目录 | `$HOME/fa-cudir` | bin/nvcc、bin/gnu → cucc；include/lib64 符号链接（AGENTS §4） |

安装：`bash mars/scripts/install_deps.sh`（离线感知：真机 `pip install
--no-index --find-links <wheelhouse>`；本包运行依赖随 Mars torch 栈在位，
脚本主要做前置校验）。
