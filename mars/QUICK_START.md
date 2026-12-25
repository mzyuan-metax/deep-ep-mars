# QUICK_START — deep-ep-mars

> 根目录 README「编译/验证/运行」三节只留可复制代码块；详细步骤与注意事项
> 统一在此。环境口径见 [ENV.md](ENV.md)；约束与踩坑见根目录 AGENTS.md §5。

## 1. 编译（离线真机，cu-bridge 链）

```bash
export CUDA_HOME=$HOME/fa-cudir            # cu-bridge 包装目录（bin/nvcc -> cucc -> htcc）
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export MAX_JOBS=16
export TORCH_CUDA_ARCH_LIST=9.0

python setup.py bdist_wheel
# 产物：dist/deep_ep-1.1.0+deep.ep1.0.0.hpcc3.10.2.6-*.whl
```

安装到隔离 venv（**严禁**装进构建 venv）：

```bash
python -m venv --system-site-packages ~/venv-deepep
echo <build-venv>/lib/python3.12/site-packages > ~/venv-deepep/lib/python3.12/site-packages/_fa_venv.pth
pip install --no-index --no-deps dist/deep_ep-*.whl
```

依赖安装（离线感知）：`bash mars/scripts/install_deps.sh`。

## 2. 验证（功能测试闭环）

一键 runner（GPU1 + flock 排队 + HPCC_PATH 自动 export + 仓库结构自检；
分支自适应：v1.1 套件按模块存在性运行，1.0.0 树对应套件 SKIP 注明）：

```bash
bash mars/tests/run_all.sh                  # GPU-free 套件 + 单卡冒烟
bash mars/tests/run_all.sh --with-dual      # 追加双卡 intranode 门禁（需双卡空闲）
```

- 退出码：0 = 全过；1 = 有套件失败；2 = 环境/前置失败；4 = 仓库结构自检失败。
- 运行日志：`mars/reports/run-<UTC>.log`（gitignored）。
- 双卡门禁运行条件：双卡各 1 rank、torch.distributed nccl 后端（HCCL）、
  启动错峰 8s/rank（驱动瞬态竞争规避，AGENTS §5.0）。
- 单套件直跑：`python tests/test_smoke_layout.py`（单卡冒烟）、
  `python tests/test_intranode.py`（双卡门禁）、`python mars/tests/test_api_surface.py`
  （API 契约，GPU-free，任意分支树可跑）。

## 3. 运行（使用）

intranode dispatch/combine 最小示例（2 rank，torchrun 启动）：

```bash
torchrun --nproc-per-node=2 your_moe_script.py
# 脚本内：dist.init_process_group("nccl")（HCCL 后端）→
#   buf = deep_ep.Buffer(group, num_ranks, num_experts, ...)
#   layout = buf.get_dispatch_layout(topk_idx, num_experts)
#   recv_x, ... = buf.dispatch(x, topk_idx, num_experts)
#   combined_x, ... = buf.combine(recv_x, handle, ...)
```

调优 benchmark：`python tests/bench_transport.py`（双卡，JSON 结果行）；
HCCL env 矩阵：`bash tests/bench_matrix.sh`。
