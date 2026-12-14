# LeRUA 整体代码结构与模块笔记

> 本文档用于持续维护 `LeRUA` 仓库的代码组织、模块边界、数据流向与演进阶段，方便在 **Windows 3080 Ti（仿真开发）** 与 **Linux 5090（真机联调与训练）** 两地无缝衔接。

---

## 1. 当前仓库代码结构（MVP v0.1）

```text
LeRUA/
├── README.md                              # 项目总览与快速启动说明
├── pyproject.toml                         # 依赖分组管理 (sim / mcp / perception / real / dev)
├── .gitignore
├── architecture/                          # 【架构与里程碑笔记目录】
│   ├── CODE_STRUCTURE.md                  # 本文档：整体代码结构与演进笔记
│   ├── MVP_V0.1_NOTES.md                  # v0.1 笔记：官方 B601-RS 资产 + IK + Shadow-Sim 安全护栏
│   ├── MVP_V0.2_NOTES.md                  # v0.2 笔记：Orchestrator + 仿真感知 + Antigravity MCP Server
│   └── MVP_V0.2.1_NOTES.md                # v0.2.1 笔记：动态 ACM + 抓放物体同步 + 3D 指令可视化与 JSONL 审计
├── notes/                                 # 【工程问题复盘笔记目录】
│   └── ISSUE_001_GRASP_ACM_COLLISION.md   # 抓取抬起误拦碰撞的根因与原始 Log 复盘
├── docs/
│   └── ARCHITECTURE.md                    # 详细架构设计、Shadow-Sim 时序图与 MCP Tool 规范
├── assets/
│   └── robots/b601rs/                     # 【官方 1:1 机械臂资产层】源自 ReBot_Arm_DigitalTwin_RS
│       ├── ATTRIBUTION.md                 # 上游资产归属说明
│       ├── ReBot_Arm_RS.urdf              # 官方 6+1 DoF URDF（供 Pinocchio / Isaac / UE5 使用）
│       ├── rs_arm.xml                     # 官方 B601-RS MuJoCo 模型（RobStride 力矩限制 + 夹爪凸碰撞片）
│       ├── rs_grasp_scene.xml             # 官方抓取场景（桌面 + 顶视/腕部相机 + 红蓝黄物体与放置区）
│       └── meshes/                        # 76 个高精度 STL 网格与凸碰撞体
├── configs/
│   └── b601rs_sim.yaml                    # B601-RS 关节限位、力矩上限、125Hz 控频与安全围栏配置
├── src/lerua/
│   ├── __init__.py
│   ├── core/                              # 【核心抽象与调度层】
│   │   ├── types.py                       # Pydantic 强类型模型 (Pose3D, RobotState, SimCheckResult 等)
│   │   ├── interfaces.py                  # 5 大核心 Protocol (RobotBackend, ShadowSimulator 等)
│   │   └── orchestrator.py                # 中央调度器：串联感知 + Shadow-Sim 拦截 + 执行 + 技能调度
│   ├── sim/                               # 【Shadow-Sim 影子仿真层】
│   │   ├── ik_solver.py                   # MuJoCo 雅可比阻尼最小二乘 IK + 五次多项式平滑轨迹
│   │   └── mujoco_shadow.py               # MuJoCoShadowSim：关节限位 + 碰撞检测 + 工作空间围栏硬拦截
│   ├── agent/                             # 【RUA / MCP 接入层】
│   │   ├── mcp_tools.py                   # 8 个核心 MCP / RUA Tool 的输入输出契约与描述
│   │   └── mcp_server.py                  # mcp 2.x 标准 Server (支持 stdio 与 streamable-http)
│   ├── hardware/                          # 【硬件与执行后端】
│   │   └── mock_backend.py                # MockSimRobotBackend (Windows 仿真执行 + 软急停锁)
│   ├── perception/                        # 【3D 视觉感知】
│   │   └── sim_perception.py              # MuJoCo 相机 PNG 渲染落盘 + 场景 3D 目标定位
│   ├── policy/                            # 【System 1 技能层】
│   │   └── mock_skill.py                  # MockSkillRunner (预留 ACT / SmolVLA 接管接口)
│   └── data/                              # 【数据飞轮层（v0.3 实现）】LeRobotDataset 自动落盘
├── scripts/
│   ├── demo_shadow_sim_visual.py          # MVP v0.1 3D 可视化演示（撞桌拦截 -> 自动修复 -> 丝滑回放）
│   └── live_viewer.py                     # 前台独立 3D 观察窗（UDP 同步世界 qpos + 绿/红 3D 目标球 + 彩色指令流）
└── tests/
    ├── test_shadow_sim_collision.py       # v0.1 Shadow-Sim 碰撞/限位/不可达回归测试
    └── test_orchestrator_e2e.py           # v0.2 Orchestrator + 感知 + MCP 8 工具端到端测试
```

---

## 2. 模块分层与依赖原则

为了避免代码耦合、保证 Windows（无 ROS 2 / 无真机）和 Linux（完整真机 + 5090）共用同一套核心代码，仓库严格遵守**自底向上单向依赖**：

1. **`lerua.core`（最底层，零硬件/仿真依赖）**
   - 只依赖 `pydantic` / `numpy`，定义所有模块通用的数据结构（[types.py](../src/lerua/core/types.py)）和抽象接口（[interfaces.py](../src/lerua/core/interfaces.py)）。
2. **`lerua.sim`（Shadow-Sim 安全护栏层）**
   - 依赖 `lerua.core` + `mujoco`。
   - [ik_solver.py](../src/lerua/sim/ik_solver.py) 负责把笛卡尔 `Pose3D` 解算成平滑的 `JointTrajectory`；
   - [mujoco_shadow.py](../src/lerua/sim/mujoco_shadow.py) 使用隔离的 `MjData` 副本做毫秒级 Dry-Run，按 **「关节限位 $\rightarrow$ MuJoCo 碰撞体穿透 $\rightarrow$ TCP 安全围栏」** 三级检查，输出结构化 `SimCheckResult`。
3. **`lerua.hardware` / `lerua.perception` / `lerua.policy` / `lerua.data`（可插拔执行与感知层）**
   - 各模块均实现 `lerua.core.interfaces` 中的对应 Protocol：
     - Windows 3080 Ti：挂载 `MockSimRobotBackend` + 可选 `UE5VisualBridge`（3DGS + UE5 照片级渲染）；
     - Linux 5090：挂载 `ROS2ReBotBackend`（对接官方 `/rebot_arm_rs` SocketCAN 125Hz 控制）+ 真实 RGB-D 相机 + 5090 本地策略推理。
4. **`lerua.agent`（RUA / MCP Control Harness 对外外壳）**
   - 统一通过 `Orchestrator` 串联上述模块，对外暴露 8 个标准 MCP / CLI 工具（[mcp_tools.py](../src/lerua/agent/mcp_tools.py)），让 Claude Code / Codex / 本地 Qwen 成为可安全操控机械臂的 Robot-Use Agent。

---

## 3. 版本演进路线图

| 版本 | 核心里程碑 | 运行环境 | 状态 |
| :--- | :--- | :--- | :--- |
| **MVP v0.1** | 官方 B601-RS 1:1 资产接入 + `MuJoCoIKSolver` + `MuJoCoShadowSim` 碰撞拦截 + `pytest` + 3D 演示脚本 | Windows 3080 Ti | **已完成** |
| **MVP v0.2** | `LeRUAOrchestrator` + `MockSimRobotBackend` + `SimPerceptionPipeline` + `mcp_server.py` (mcp 2.x)，对接 Antigravity | Windows 3080 Ti | **已完成** |
| **MVP v0.2.1** | 动态 ACM + 抓放物体附着跟随 + UDP 全量 `qpos` + 3D 绿/红目标球 + 彩色指令流 & JSONL 审计日志 | Windows 3080 Ti | **已完成** |
| **v0.2.2** | Top-Down 垂直抓取 6-DoF 姿态约束 + MuJoCo 真实力控/摩擦物理步进 (`mj_step`) | Windows 3080 Ti | 可选下一步 |
| **v0.3** | UE5 + 3DGS 双引擎渲染桥（`UE5VisualBridge`）+ 域随机化自动录制 `LeRobotDataset` | Windows 3080 Ti / Linux 5090 | 下一步 |
| **v1.0** | `ROS2ReBotBackend` + RGB-D 手眼标定 + 5090 ACT/SmolVLA 蒸馏 + B601-RS 真机 Sim2Real 闭环 | Linux 5090 + 真机 | 规划中 |
