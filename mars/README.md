# mars/ 目录说明 — deep-ep-mars

移植新增文件总目录（源码原始结构不动，只增不改）。维护本目录所依赖的技能：
`mars-hpcc-github`（目录/测试/发布规范）、`mars-hpcc-offline-build`（离线真机
构建验证）、`mars-hpcc-deep-ep`（项目专属）、`mars-hpcc-dev-hccl`（HCCL 背景）。
（技能仅名字，不随仓推送。）

| 路径 | 用途 |
|---|---|
| `README.md` | 本文件（目录总说明） |
| `QUICK_START.md` | 详细编译/验证/运行步骤（根 README 三节只留代码块） |
| `PROMPT.md` | 完整提示词与约束（根 README「提示词」节入口） |
| `ENV.md` | 真机环境快照（无 IP/凭据） |
| `DEPS.md` | 依赖单一事实源（运行/构建） |
| `docs/` | 逐项清单 + PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF / UPSTREAM-TRACK（索引见 docs/README.md） |
| `reports/` | 五类覆盖率摘要（ops-coverage / api-coverage，四态口径） |
| `tests/` | 功能测试代码（runner：`run_all.sh` 一键；API 契约套件） |
| `scripts/` | `install_deps.sh`（离线感知依赖安装/前置校验） |

与仓库根目录的分工：根 `README.md` / `README_CN.md` = 对外门面（十节）；
根 `AGENTS.md` = 约束/踩坑/验证数据全载体；本目录 = 可复现测试 + 覆盖率清单
+ 项目文档。
