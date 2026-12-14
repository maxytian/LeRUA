# MVP v0.1 实现笔记：官方 B601-RS 资产接入与 Shadow-Sim 安全校验闭环

- **阶段目标**：在 Windows 3080 Ti 无真机、无大模型 API 环境下，基于 Seeed 官方 1:1 reBot Arm B601-RS 模型，跑通 **逆运动学规划（IK）+ 毫秒级影子仿真安全拦截（Shadow-Sim）+ 3D 可视化回放** 的最小可用闭环。
- **验证状态**：`pytest` 3/3 全通过（`0.83s`），3D 演示脚本实测拦截延迟 **`4.49 ms`**。

---

## 1. 完成了哪些核心工作？

### 1.1 官方 1:1 B601-RS 机械臂资产与配置对齐
- **目录与文件**：
  - `assets/robots/b601rs/rs_arm.xml`、`rs_grasp_scene.xml`、`ReBot_Arm_RS.urdf`、`meshes/`（76 个 STL 网格与夹爪凸碰撞分片）
  - `configs/b601rs_sim.yaml`
- **具体工作**：
  - 从上游仓库 `Yang-Ci/ReBot_Arm_DigitalTwin_RS` 提取官方 6+1 DoF RobStride 力控臂资产，替代初期简化几何模型。
  - 在 `b601rs_sim.yaml` 中精确对齐 6 个机械臂关节（`joint1`–`joint6`）与夹爪驱动关节（`joint7`）的真实限位、电机力矩上限（1–3 轴 `±36 N·m`，4–6 轴 `±14 N·m`）、`125 Hz` 控制频率及工作空间安全围栏（桌面高度 `z = 0.10 m`，围栏下界设为 `0.105 m`）。

### 1.2 核心数据契约与抽象协议（`src/lerua/core/`）
- **`types.py`**：基于 Pydantic 定义全链路强类型数据结构，包括 `Pose3D`、`RobotState`、`JointTrajectory`、`CollisionDetail`、`SimCheckResult`、`SceneObservation`、`SkillExecutionResult` 等，确保后续 MCP 工具输出天然可序列化为 JSON Schema。
- **`interfaces.py`**：定义 5 大核心 Protocol（`RobotBackend`、`ShadowSimulator`、`PerceptionPipeline`、`PolicyRunner`、`DatasetRecorder`），将上层 Agent / 调度逻辑与底层仿真/真机完全解耦。
- **`agent/mcp_tools.py`**：提前定义 8 个标准 MCP / RUA Tool 的输入参数模型与语义描述（含 `run_learned_skill` 端侧策略接口与 `recording_control` 数据飞轮接口）。

### 1.3 逆运动学与平滑轨迹生成（`src/lerua/sim/ik_solver.py`）
- **`MuJoCoIKSolver`**：
  - 利用 MuJoCo 原生解析雅可比 `mj_jacSite()` 实现 **阻尼最小二乘逆运动学（Damped Least-Squares, DLS）**。
  - 引入**多初始种子重试**（当前关节角 + 关节中值 + 标准桌面姿态）与单步步长限幅（`0.25 rad`），避免关节奇异点卡死和局部极小，末端定位精度 `< 5 mm`。
  - 提供正运动学 `forward_kinematics()` 与欧拉角/旋转矩阵互转工具。
- **`interpolate_min_jerk()`**：
  - 使用五次多项式（Minimum-Jerk Profile：$s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$）按 `125 Hz` 生成关节轨迹，保证起止点速度与加速度均为 0，防止真机加减速冲击。

### 1.4 Shadow-Sim 影子仿真安全护栏（`src/lerua/sim/mujoco_shadow.py`）
- 实现 `ShadowSimulator` 协议，作为所有运动指令下发前的**权威物理校验门**：
  1. **状态隔离**：内部持有独立 `MjData` 副本，Dry-Run 预演结束后通过 `finally` 恢复现场，绝不污染实时仿真状态。
  2. **机器人子树识别**：从 `base_link` 递归收集机械臂与夹爪的所有 Body ID，用于精准区分“机器人碰撞”与“环境物体静置在桌面上的正常接触”。
  3. **三级串行安全校验流水线**：
     - **第一级（关节限位）**：检查 `joint1`–`joint6` 是否越界。
     - **第二级（MuJoCo 3D 凸包碰撞检测）**：每帧同步 `qpos` 并执行 `mj_forward()`，扫描 `data.contact` 中穿透深度 `> 0.5 mm` 且涉及机械臂的接触对（自动豁免 `base_link` 与地面接触），区分 `self_collision` 与 `env_collision`。
     - **第三级（TCP 虚拟安全围栏）**：检查末端 `tcp` 是否超出配置的 `X / Y / Z` 安全包围盒。
  4. **面向 RUA 自愈的结构化报错**：拦截时输出 `SimCheckResult`，包含碰撞时间 `time_sec`、碰撞几何体 `geom_a / geom_b`、穿透深度与自然语言修复建议 `suggestion`。

### 1.5 自动化测试与 3D 可视化演示
- **`tests/test_shadow_sim_collision.py`**：覆盖 3 个核心场景——安全悬停通过（FK 误差 `< 6 mm`）、故意穿桌指令被拦截、2m 越界指令报 `ik_unreachable`。
- **`scripts/demo_shadow_sim_visual.py`**：演示完整“危险指令拦截 $\rightarrow$ 抬高路径点修复 $\rightarrow$ 校验通过 $\rightarrow$ MuJoCo 3D 窗口循环回放”流程。

---

## 2. 本机实测数据（Windows 3080 Ti + `lerua` Conda）

- **单元测试**：`pytest LeRUA/tests/test_shadow_sim_collision.py -v` $\rightarrow$ **`3 passed in 0.83s`**。
- **危险指令拦截实测**：
  - 下发目标 `(0.34, 0.06, 0.04)`（穿入桌面且经过蓝方块位置）；
  - Shadow-Sim 耗时 **`4.49 ms`** 即在 `t = 1.24 s` 精准截获 `gripper_palm_collision` 与 `blue_block_geom` 的 `0.6 mm` 穿透碰撞，返回 `passed=False, reason=env_collision` 及避障抬高建议。
- **多路径点安全轨迹实测**：
  - 3 段避障路径全量 IK + 125Hz 插值 + 逐帧碰撞/限位/围栏校验总耗时 **`19.79 ms`**，`passed=True` 放行并完成 3D 窗口丝滑回放。

---

## 3. 当前局限与向 MVP v0.2 的演进

MVP v0.1 跑通了“规划 + 安全校验 + 运动学回放”，但尚未具备“完整闭环执行与大模型接入”能力，下一阶段 **MVP v0.2** 将补齐以下 4 块：
1. **`MockSimRobotBackend`**：接管仿真物理步进与夹爪开合执行。
2. **`SimPerceptionPipeline`**：从 MuJoCo `overhead_rgb` / `wrist_rgb` 离线渲染 PNG 图片落盘并输出场景物体 3D 坐标。
3. **`LeRUAOrchestrator`**：串联感知、Shadow-Sim、执行后端与 `PolicyRunner`（预留 ACT / 端侧 VLA 技能接管口子）。
4. **`mcp_server.py`**：暴露标准 MCP Server（同时支持 `stdio` 和 `streamable-http`），直接接入 **Google Antigravity** / Claude Code 等 RUA 大脑。
