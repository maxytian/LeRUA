# MVP v0.2 实现笔记：Control Harness 全链路闭环与 Antigravity MCP 接入

- **阶段目标**：补齐「仿真执行后端 + 仿真视觉感知 + 端侧技能桩 + 中央调度器 + 标准 MCP Server」，让 **Google Antigravity / Claude Code / Codex** 等 RUA 大脑无需修改一行代码，即可直接通过标准 MCP 协议安全操控 1:1 官方 B601-RS 模型。
- **验证状态**：全套 `pytest` 7/7 通过（`4.31s`，含 v0.1 碰撞测试 + v0.2 端到端闭环 + MCP 8 工具注册验证）。

---

## 1. 本次提交新增了哪些代码与能力？

### 1.1 Sim-Only 执行后端（`src/lerua/hardware/mock_backend.py`）
- **`MockSimRobotBackend`**：实现 `RobotBackend` 协议，在无真机硬件的 Windows 3080 Ti 上完整模拟 B601-RS 执行状态。
- **核心能力**：
  - 维护独立实时 `MjData`，执行经 Shadow-Sim 校验通过的 `JointTrajectory` 并更新末端 `Pose3D`；
  - 支持夹爪归一化开合（`set_gripper` 同步驱动 `joint7 / joint_left / joint_right`）；
  - 实现**软急停锁（E-Stop Latch）**：触发 `emergency_stop()` 后立即锁定状态，拒绝后续一切运动与夹爪指令，直到显式 `clear_estop()`。

### 1.2 仿真视觉感知与 3D 定位（`src/lerua/perception/sim_perception.py`）
- **`SimPerceptionPipeline`**：实现 `PerceptionPipeline` 协议，为 RUA 提供 *Perception as File I/O* 与精确基坐标系 3D 目标定位。
- **核心能力**：
  - 自动读取官方 `rs_grasp_scene.xml` 中 `red_cube`、`blue_block`、`yellow_cylinder` 及红/蓝/黄目标放置区的实时 3D 中心点与尺寸；支持 `query` 逗号分隔关键词过滤（如 `query="blue block, blue zone"`）。
  - 使用 `mujoco.Renderer` 离线渲染 `overhead_rgb` 相机画面，内置**零第三方依赖的纯 Python PNG 编码器**（仅用标准库 `zlib + struct`，不依赖 Pillow/OpenCV），确保仅装 `[sim,mcp,dev]` 也能直接落盘标准 PNG 图片供多模态大模型查看。

### 1.3 System-1 端侧技能调度桩（`src/lerua/policy/mock_skill.py`）
- **`MockSkillRunner`**：实现 `PolicyRunner` 协议，预置 `act_grasp_cube`、`smolvla_pick_place` 技能接口，验证 System 2（RUA）$\rightarrow$ System 1（ACT / 端侧 VLA）的技能调用与异常返回契约；后续在 5090 Linux 上直接替换为真实 LeRobot 权重推理器即可。

### 1.4 中央调度与安全内核（`src/lerua/core/orchestrator.py`）
- **`LeRUAOrchestrator`**：继承 `LeRUAToolset`，是整个 Control Harness 的**唯一权威控制入口**。
- **核心设计**：
  - 提供一键工厂 `LeRUAOrchestrator.from_sim_config(config_path)`，自动组装 `MuJoCoShadowSim + MockSimRobotBackend + SimPerceptionPipeline + MockSkillRunner`；
  - **`move_to_pose()` 强制安检门**：支持 `approach_offset_z` 自动插入正上方悬停预抓取点；先强制经 `ShadowSimulator.plan_trajectory()` 预演，**未通过则直接返回 `executed_on_hardware=False` 且真机/仿真后端一步不动**，同时返回结构化 `SimCheckResult` 引导大模型自愈；
  - 串联 `recording_control()` 生命周期状态（`start / save_success / discard`），为 v0.3 的 `LeRobotDataset` 数据飞轮留好挂载点。

### 1.5 标准 MCP Server（`src/lerua/agent/mcp_server.py`）
- 基于最新 **`mcp 2.x` 官方 SDK（`MCPServer`）**实现，完整暴露全部 8 个工具：
  - `get_robot_state`、`observe_scene`、`dry_run_trajectory`、`move_to_pose`、`set_gripper`、`emergency_stop`、`run_learned_skill`、`recording_control`。
- 同时支持两种传输模式：
  - `--transport stdio`：本机直连 **Google Antigravity** / Claude Code；
  - `--transport streamable-http --host 0.0.0.0 --port 8000`：支持异地跨网直连 5090 Linux。

### 1.6 端到端回归测试（`tests/test_orchestrator_e2e.py`）
- 新增 4 项端到端自动化测试，验证：
  1. `observe_scene` 3D 目标定位、关键词过滤与 PNG 图片落盘；
  2. 危险穿桌指令被 Shadow-Sim 拦截且机械臂保持原地不动，修复后带 `approach_offset_z` 的安全指令成功执行且误差 `< 6 mm`；
  3. 夹爪控制、System-1 技能调用、数据录制状态机以及 E-Stop 触发后强制拒止运动；
  4. MCP Server 精确注册全部 8 个工具。

---

## 2. 如何立即接入 Google Antigravity 试用？

在 `C:\Users\yejo\.gemini\config\mcp_config.json` 中加入以下配置：

```json
{
  "mcpServers": {
    "lerua": {
      "command": "C:\\Users\\yejo\\miniconda3\\envs\\lerua\\python.exe",
      "args": [
        "-m",
        "lerua.agent.mcp_server",
        "--config",
        "C:\\Users\\yejo\\ye_career\\LeRUA\\configs\\b601rs_sim.yaml",
        "--viewer"
      ]
    }
  }
}
```
> 加上 `--viewer` 参数后，Antigravity 启动 `lerua` MCP 服务时会自动弹出 MuJoCo 3D 实时窗口，你发指令时可以直接看到 1:1 B601-RS 机械臂丝滑移动和夹爪开合（如果只想后台静默运行，去掉 `--viewer` 即可）。

保存后在 Antigravity 界面 **Additional Options (`...`) $\rightarrow$ MCP Servers** 确认 `lerua` 已连接，即可直接用自然语言让 Antigravity 观察桌面并安全操控 B601-RS！

---

## 3. 下一阶段（v0.3 规划）

1. **实时可视化联调模式**：让 MCP Server 在后台操控 `MockSimRobotBackend` 时可选择同步弹出 MuJoCo 3D 窗口，肉眼实时看 Antigravity 操控机械臂。
2. **UE5 + 3DGS 双引擎视觉渲染桥（`UE5VisualBridge`）**：接通你的 UE5 C++ 照片级渲染与域随机化管线，并落地真正的 `LeRobotDataset` Parquet + Video 录制器。
