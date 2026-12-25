# ENV — 真机环境快照 — deep-ep-mars

> 真卡机环境事实口径（无 IP/凭据）。编译复现对照此文件；约束与过程见
> 根目录 AGENTS.md。

| 项 | 值 |
|---|---|
| GPU | Mars GPU ×2（本活动统一 GPU1；GPU0 可能有外部负载） |
| SDK | HTHPCC SDK 3.10.2.6（`/opt/hpcc`） |
| 工具链 | cu-bridge 包装目录 `$HOME/fa-cudir`（bin/nvcc、bin/gnu → cucc → htcc） |
| Python | 3.12（conda-py312） |
| 框架 | Mars 版 PyTorch 2.13.1（`+torch2.13.1-hpcc3.10.2.6`） |
| 项目 venv | `~/venv-deepep`（deep_ep wheel 已装；--system-site-packages 桥接构建 venv） |
| HCCL | `/opt/hpcc/include/hccl.h` + `libhccl.so`（经 torch.distributed nccl 后端使用） |
| 构建依赖 | setuptools / wheel / ninja |
| GPU 锁 | `flock -w 7200 ~/.gpu-test.lock`（跨项目互斥；runner 内置） |
| 资源纪律 | 编译 `taskset -c 0-7 nice -n 10`、MAX_JOBS 相应调低；测毕 ht-smi 复核释放 |

## 环境变量（完整 export 块见 AGENTS.md §4 / QUICK_START §1）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
```
