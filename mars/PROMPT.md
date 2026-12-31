# PROMPT — deep-ep-mars

> 根 README「提示词」节的完整版与约束。结构化提示词文档（非技能）：把下面的
> 提示词交给 AI agent 即可在 Mars HTHPCC 真机环境完成移植产物的安装与验证。
> 环境与工具链口径见 [ENV.md](ENV.md)；构建/验证/运行细节见
> [QUICK_START.md](QUICK_START.md)；约束与踩坑见根目录 [AGENTS.md](../AGENTS.md)。

## 提示词（完整版）

```text
将 DeepEP 移植产物安装并验证于 Mars HTHPCC 真机环境。按序执行、每步报告结果、
失败即止（不得跳过或臆造结果）：

1. 检测运行环境：
   - Mars GPU 在位（ht-smi 可见设备）；
   - HTHPCC SDK 在位：htcc 编译器、cu-bridge 包装目录（bin/nvcc -> cucc -> htcc）、
     HCCL（$HPCC_PATH 下头文件与库）；
   - 构建用 Python 虚拟环境在位（setuptools/wheel/ninja）。
2. 获取源码：clone 本仓库（或使用提供的源码树），确认根目录含
   setup.py / deep_ep/ / csrc/ / tests/ / mars/。
3. 编译：按 QUICK_START §1 export 环境变量（CUDA_HOME / HPCC_PATH / PATH /
   LD_LIBRARY_PATH / HTCC_TOOLCHAIN_PROGRAM_TIMEOUT），然后
   python setup.py bdist_wheel；产物为 dist/ 下 deep_ep wheel。
4. 安装：创建隔离 venv（严禁装进构建用 venv），
   pip install --no-index --no-deps dist/deep_ep-*.whl。
5. 运行 Demo 并验证：
   - 一键功能测试闭环：bash mars/tests/run_all.sh（GPU-free 套件 + 单卡冒烟）；
   - 双卡 intranode 门禁（需双卡空闲窗口）：bash mars/tests/run_all.sh --with-dual；
   - 最小使用模式：torchrun --nproc-per-node=2 启动 dispatch/combine 脚本
     （QUICK_START §3）。
```

## 约束

1. **诚实报告**：每步给出真实输出摘要；失败即止并如实说明现象，不得以
   「应该可以」类措辞代替实测。
2. **隔离安装**：wheel 只装隔离 venv，严禁污染构建环境。
3. **离线纪律**：安装一律 `--no-index --no-deps`（或依赖脚本的离线感知模式），
   不触网取包。
4. **双卡错峰**：多进程/双卡测试按 rank 错峰启动（驱动瞬态竞争规避，
   AGENTS §5.0 运维经验）。
5. **超时保护**：用户侧显式同步调用外套 `timeout`（本栈无内核硬件看门狗）；
   编排路径自带主机侧有界等待 + 结构化诊断（`DEEP_EP_DIAG` 行，AGENTS §5.2.3）。
6. **范围边界**：仅 intranode 模式；internode / 低延迟模式 / FP8-FP4 计算为
   诚实缺口（调用即抛明确错误，AGENTS §7），不得尝试绕过。