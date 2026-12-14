# LeRUA 架构与核心接口设计文档

## 1. 完整代码仓库目录结构

```text
LeRUA/
├── README.md                          # 项目说明、Demo 展示与快速上手
├── pyproject.toml                     # 依赖管理 (uv / hatchling)，按 sim/mcp/perception/real 分组
├── .gitignore
├── assets/                            # 机器人与场景资产（Windows/Linux 共享）
│   └── robots/
│       └── b601rs/
│           ├── b601rs.urdf            # 机械臂运动学模型
│           ├── b601rs.xml             # MuJoCo MJCF 模型（含精细碰撞体与桌面环境）
│           └── meshes/                # STL / OBJ 几何网格
├── configs/                           # 分环境配置（零代码切换仿真/真机）
│   ├── b601rs_sim.yaml                # Windows 3080 Ti 纯仿真开发配置
│   ├── b601rs_real.yaml               # Linux 5090 真机 + Shadow-Sim 联调配置
│   └── camera_extrinsics.yaml         # 手眼标定外参（Camera -> Robot Base 变换矩阵）
├── docs/
│   └── ARCHITECTURE.md                # 本文档：架构图、接口规范与 MCP Tool 定义
├── src/
│   └── lerua/
│       ├── __init__.py
│       ├── core/                      # 【核心抽象层】零外部重依赖，定义全链路数据结构与协议
│       │   ├── __init__.py
│       │   ├── types.py               # Pose3D, RobotState, Trajectory, SimCheckResult, CollisionReport 等
│       │   ├── interfaces.py          # RobotBackend, ShadowSimulator, PerceptionPipeline, PolicyRunner 协议
│       │   └── orchestrator.py        # 中央调度器：串联 Shadow-Sim 校验 -> 真机执行 -> 数据录制
│       ├── sim/                       # 【Shadow-Sim 影子仿真层】你的核心护城河模块
│       │   ├── __init__.py
│       │   ├── mujoco_shadow.py       # MuJoCo 实时数字孪生 + 毫秒级碰撞/限位/奇异点预演
│       │   ├── ik_solver.py           # 数值/解析逆运动学求解 + 轨迹插值 (Min-Jerk / Quintic)
│       │   └── isaac_adapter.py       # (Phase 2) NVIDIA Isaac Lab 并行仿真与域随机化扩展接口
│       ├── hardware/                  # 【硬件适配层】封装 LeRobot 真机与安全护栏
│       │   ├── __init__.py
│       │   ├── mock_backend.py        # 无硬件 Mock/Sim-Only 后端（3080 Ti Windows 本地开发用）
│       │   ├── lerobot_backend.py     # B601RS 主从臂串口驱动封装 + 软急停/力矩保护
│       │   └── rgbd_camera.py         # RealSense / Orbbec RGB-D 对齐取流与内参管理
│       ├── perception/                # 【3D 视觉感知层】把 RGB-D 变成 Agent 可理解的 3D 坐标
│       │   ├── __init__.py
│       │   ├── calibration.py         # AprilTag / ChArUco 自动手眼标定与像素-基坐标反投影
│       │   └── grounding_3d.py        # 开放词汇检测 (GroundingDINO/VLM) + 深度点云 3D BBox 提取
│       ├── policy/                    # 【System 1 技能层】将 LeRobot 策略包装成可调用技能
│       │   ├── __init__.py
│       │   └── lerobot_skill.py       # ACT / Diffusion / SmolVLA 本地 30-50Hz 异步推理器
│       ├── data/                      # 【数据飞轮层】System 2 -> System 1 自动数据落盘
│       │   ├── __init__.py
│       │   └── dataset_recorder.py    # 将验证通过的 RUA 轨迹自动打包为 LeRobotDataset (Parquet + Video)
│       └── agent/                     # 【RUA 接入层】对外暴露 MCP Server & OpenRUA CLI
│           ├── __init__.py
│           ├── mcp_tools.py           # MCP / RUA Tool Schema 与参数校验定义
│           ├── mcp_server.py          # MCP Server 入口（供 Claude Code / Codex / 本地 Qwen 调用）
│           └── cli_workspace.py       # OpenRUA 风格 CLI 工作区（感知即文件 I/O，动作即脚本调用）
├── scripts/                           # 常用运维与标定脚本
│   ├── calibrate_hand_eye.py          # 手眼标定脚本
│   ├── teleop_record.py               # 主从臂遥操作数采脚本
│   └── replay_rerun.py                # 使用 Rerun.io 回放真机+影子仿真轨迹
└── tests/                             # 单元测试与纯仿真回归测试（3080 Ti Windows 可全量跑通）
    ├── test_shadow_sim_collision.py   # 验证故意撞桌/超限轨迹能被 100% 拦截
    ├── test_ik_and_trajectory.py      # 运动学精度与平滑性测试
    └── test_mcp_tool_loop.py          # RUA 工具调用与自愈闭环测试
```

---

## 2. 系统总体架构与 Shadow-Sim 校验闭环

设计灵感直接复用游戏分布式服务端中的 **「客户端预测 + 权威服务端校验」** 思想：
- **RUA（Coding Agent）** = 不可信客户端（擅长推理规划，但可能写出坐标算错或撞桌的动作脚本）
- **Shadow-Sim（MuJoCo 数字孪生）** = 权威物理校验服务器（毫秒级预演碰撞、关节限位与工作空间围栏）
- **B601RS 真机** = 仅接收经过校验的权威轨迹，彻底杜绝硬件炸机风险

```mermaid
sequenceDiagram
    autonumber
    participant Agent as RUA Coding Agent<br/>(Claude/Codex/Local Qwen)
    participant MCP as LeRUA MCP / CLI<br/>(mcp_tools.py)
    participant Orch as LeRUA Orchestrator<br/>(orchestrator.py)
    participant Shadow as Shadow-Sim Guard<br/>(MuJoCo Digital Twin)
    participant HW as RobotBackend<br/>(B601RS Real / Mock)
    participant Data as DatasetRecorder<br/>(LeRobotDataset)

    Agent->>MCP: 1. get_scene_observation(include_3d=true)
    MCP->>HW: 读取当前关节状态 + RGB-D 图像
    HW-->>MCP: RobotState + RGB-D + 3D 物体列表
    MCP-->>Agent: 返回图片路径 + 3D 基坐标系位姿

    Agent->>MCP: 2. move_to_pose(target_pose, dry_run=false)
    MCP->>Orch: 规划关节轨迹 (IK + Quintic 插值)
    Orch->>Shadow: 3. sync_state(current_q) & verify_trajectory(traj)

    alt 校验失败 (碰撞 / 超限 / 奇异点)
        Shadow-->>Orch: SimCheckResult(passed=False, collision_links, t_fail, suggestion)
        Orch-->>MCP: 拦截下发！返回结构化物理报错
        MCP-->>Agent: 报错详情 + 建议安全偏移量
        Note over Agent: RUA 自我反思，修改高度/路径点并重新调用
    else 校验通过 (安全无碰撞)
        Shadow-->>Orch: SimCheckResult(passed=True, min_clearance_m=0.042)
        Orch->>HW: 4. execute_trajectory(verified_traj)
        HW-->>Orch: 执行完成 + 实时状态流
        opt 开启数据飞轮录制
            Orch->>Data: 5. append_step(obs, action) -> LeRobotDataset
        end
        Orch-->>MCP: ExecutionResult(success=True, final_state)
        MCP-->>Agent: 返回执行成功与最新状态
    end
```

---

## 3. 核心 Python 接口设计

完整类型与协议定义位于：
- [src/lerua/core/types.py](../src/lerua/core/types.py)
- [src/lerua/core/interfaces.py](../src/lerua/core/interfaces.py)

核心职责边界如下：

| 抽象协议 (Protocol) | 职责 | Windows 3080 Ti 实现 | Linux 5090 实现 |
| :--- | :--- | :--- | :--- |
| `RobotBackend` | 读取关节状态、执行已校验轨迹、夹爪控制、急停 | `MockSimRobotBackend` (由 MuJoCo 直接驱动) | `LeRobotB601RSBackend` (串口真机) |
| `ShadowSimulator` | 同步关节状态、毫秒级碰撞/限位预演、返回结构化纠错建议 | `MuJoCoShadowSim` | `MuJoCoShadowSim` / `IsaacLabShadowSim` |
| `PerceptionPipeline` | RGB-D 采图、3D 目标检测与基坐标系反投影 | 仿真相机渲染 + 标注提取 | RealSense/Orbbec + GroundingDINO + Depth |
| `PolicyRunner` | System 1 高频本地策略执行（ACT / SmolVLA） | 本地 12GB 轻量级调试 | 5090 TensorRT/PyTorch 30–50Hz 部署 |
| `DatasetRecorder` | 自动将成功轨迹保存为标准 `LeRobotDataset` | 仿真合成数据集录制 | 真机+仿真对齐数据集录制 |

---

## 4. MCP / RUA Tool 定义规范

所有暴露给外部 Coding Agent（Claude Code / Codex / OpenRUA / 本地 Qwen）的工具都定义在 [src/lerua/agent/mcp_tools.py](../src/lerua/agent/mcp_tools.py) 中，遵循 **“感知只读、规划预演、执行必校验、技能可组合”** 四原则：

### 4.1 感知与状态类（只读，安全）
1. **`get_robot_state()`**
   - 返回当前 6-DoF 关节角、末端笛卡尔位姿 `Pose3D`、夹爪开合度、以及硬件/仿真运行模式。
2. **`observe_scene(query: str | None = None, save_image: bool = True)`**
   - 拍摄当前 RGB-D 帧，保存标注后的图像文件（支持 OpenRUA 的 *Perception as File I/O*），如果提供 `query`（如 `"red cube, blue bowl"`），返回每个目标在**机械臂基坐标系**下的 3D 中心点、包围盒尺寸与置信度。

### 4.2 影子仿真与安全运动类（核心闭环）
3. **`dry_run_trajectory(waypoints: list[Pose3D], speed_scale: float = 0.5)`**
   - **纯仿真预演（不动真机）**：在 Shadow-Sim 中求解 IK 与平滑轨迹并做全路径碰撞检测。返回 `SimCheckResult`（是否通过、最小障碍物间距、若碰撞则精确报告碰撞连杆与时间点）。
4. **`move_to_pose(target: Pose3D, approach_offset_z: float = 0.0, speed_scale: float = 0.5, force_dry_run: bool = False)`**
   - **受保护的末端运动**：内部强制先经过 `ShadowSimulator.verify_trajectory()`；只有校验通过才下发真机，支持 `approach_offset_z` 实现标准“先悬停再下探”防撞策略。
5. **`set_gripper(width_ratio: float, max_effort: float = 0.6)`**
   - 控制夹爪开合（`0.0` 闭合 ~ `1.0` 全开）并返回实际夹持状态（是否夹到物体）。
6. **`emergency_stop(reason: str)`**
   - 最高优先级软急停，立即中断当前轨迹下发并保持安全阻尼状态。

### 4.3 System 1 技能编排与数据飞轮类
7. **`run_learned_skill(skill_name: str, instruction: str, timeout_sec: float = 15.0)`**
   - 调用已训练好的 LeRobot 策略（如 `act_pick_cup`、`smolvla_pour`）接管高频闭环控制；超时或视觉检测失败时自动交还控制权给 RUA 进行恢复。
8. **`recording_control(action: Literal["start", "save_success", "discard"], task_description: str = "")`**
   - 控制 `LeRobotDataset` 录制开关：任务完成后由 RUA（或人工）标记 `save_success`，自动沉淀为下一轮策略蒸馏的高质量训练数据。
