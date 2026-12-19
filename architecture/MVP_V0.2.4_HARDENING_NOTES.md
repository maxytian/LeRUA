# MVP v0.2.4 架构硬化与配置对齐改动笔记

- **版本目标**：一次性收尾源码审查遗留的 4 项工程与架构技术债——消除 `lerua.core` 反向依赖、激活 `torque_limits_nm` 逆动力学力矩校核、消除场景物体/区域硬编码、补齐 `mcp 1.x / 2.x` 双版本兼容层。
- **承接版本**：MVP v0.2.3（Shadow-Sim 被抓负载同步预演与场景状态解耦）
- **验证状态**：全量 `pytest` **23/23 通过**（含既有 19 项回归用例 + 新增 4 项架构硬化专项用例）。

---

## 1. 四项技术债逐项改造说明

### 1.1 彻底消除 `lerua.core` 反向依赖（严格单向分层）
- **原问题**：`src/lerua/core/orchestrator.py` 顶层直接导入了 `lerua.agent.mcp_tools`、`lerua.sim.mujoco_shadow`、`lerua.hardware.mock_backend`、`lerua.perception.sim_perception` 和 `lerua.policy.mock_skill`，导致即使在无 MuJoCo / 无 MCP 的轻量环境中导入 `lerua.core` 也会触发重依赖加载。
- **改造方案**：
  1. **新增 [src/lerua/core/tool_schemas.py](../src/lerua/core/tool_schemas.py)**：将 7 个纯 Pydantic 工具输入模型与 `LeRUAToolset` 契约迁入 `lerua.core`（仅依赖 `pydantic` 与 `lerua.core.types`）。
  2. **兼容重导出 [src/lerua/agent/mcp_tools.py](../src/lerua/agent/mcp_tools.py)**：改为全量 `re-export` 自 `lerua.core.tool_schemas`，保持既有导入路径 100% 向后兼容。
  3. **新增装配层 [src/lerua/runtime.py](../src/lerua/runtime.py)**：提供 `build_sim_orchestrator()` 作为具体仿真后端、感知、策略与影子仿真的唯一组装入口。
  4. **净化 [src/lerua/core/orchestrator.py](../src/lerua/core/orchestrator.py)**：顶层仅导入标准库与 `lerua.core.*`；`LeRUAOrchestrator.from_sim_config()` 保留为便捷入口并在方法体内延迟委托 `lerua.runtime.build_sim_orchestrator`；未配置 `policy_runner` 时优雅返回错误结果。
- **验证**：在全新 Python 子进程中导入 `lerua.core`、`lerua.core.orchestrator`、`lerua.core.tool_schemas`，断言 `mujoco`、`mcp` 及所有上层 `lerua.*` 子包均未加载。

---

### 1.2 激活 `torque_limits_nm` 逆动力学力矩上限校核
- **原问题**：`configs/b601rs_sim.yaml` 已配置 B601-RS 电机力矩上限（1–3 轴 `36 N·m`，4–6 轴 `14 N·m`），但 Shadow-Sim 此前仅做纯运动学 `mj_forward` 检查，未校验动态加减速与重负载下的关节力矩。
- **关键工程坑与解法**：
  - 直接调用 `mujoco.mj_inverse()` 时，由于运动学夹持状态下左右指尖与被抓物体存在 `8–13 mm` 几何穿透，MuJoCo 接触求解器会产生巨大的虚假接触弹簧约束力 `qfrc_constraint`，导致正常抓起 `45 g` 方块时误报 `joint2 = 42.7 N·m` 超限；
  - 改用 **MuJoCo 递归牛顿-欧拉算法 `mujoco.mj_rne(model, data, 1, rne)`** 计算纯刚体逆动力学 $M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q)$，叠加粘性关节阻尼 `dof_damping * qvel`，再对被抓负载按精确虚功雅可比 $-\mathbf{J}_p(\mathbf{p}_{\text{com}})^T (m_{\text{payload}}\mathbf{g})$ 叠加重力力矩。既规避虚假接触力峰，又比 `mj_inverse` 快一个数量级。
- **改造文件**：
  - [configs/b601rs_sim.yaml](../configs/b601rs_sim.yaml)：新增 `shadow_sim.check_torque_limits: true`。
  - [src/lerua/core/types.py](../src/lerua/core/types.py)：`SimCheckResult.failure_reason` 新增 `"torque_limit"`，并新增 `peak_torques_nm: dict[str, float]` 输出轨迹各关节峰值力矩。
  - [src/lerua/sim/mujoco_shadow.py](../src/lerua/sim/mujoco_shadow.py)：在 `verify_trajectory()` 中用 `np.gradient` 计算轨迹角速度/角加速度并采样执行 `_compute_inverse_torques()`，超限时拦截并返回过载关节、峰值力矩及降速/减载建议。

---

### 1.3 消除场景物体与放置区硬编码（MJCF 动态自发现）
- **原问题**：`MockSimRobotBackend` 硬编码了 `GRASPABLE_OBJECTS` 和 `TABLE_SURFACE_Z = 0.10`，`SimPerceptionPipeline` 硬编码了 `SCENE_OBJECTS` 与 `SCENE_ZONES`，更换 MuJoCo 场景文件时需手动同步多处代码。
- **改造方案**：
  - **新增 [src/lerua/sim/scene_inspector.py](../src/lerua/sim/scene_inspector.py)**：
    - `discover_freejoint_objects()`：动态遍历 MJCF 中所有 `<freejoint>` Body，自动提取 `body_id`、`qpos_adr`、精确几何半尺寸 `half_extents_m`、`bbox_size_m` 与语义标签（支持可选 YAML `scene.object_labels` / `ignore_bodies` 覆写）。
    - `discover_placement_zones()`：自动聚合 MJCF 中 `*_zone_{n,s,e,w}` 边框或 `*_zone` 几何体，实时计算放置区中心坐标与尺寸（支持可选 YAML `scene.zones` 覆写/扩展）。
    - `extract_table_bounds()`：动态读取 `task_table_geom` 桌面高度与 XY 覆盖范围。
  - 同步改造 [mock_backend.py](../src/lerua/hardware/mock_backend.py)、[sim_perception.py](../src/lerua/perception/sim_perception.py) 与 [mujoco_shadow.py](../src/lerua/sim/mujoco_shadow.py)，三处全部统一复用 `scene_inspector`。

---

### 1.4 MCP SDK `1.x / 2.x` 双版本兼容层与依赖对齐
- **原问题**：`pyproject.toml` 声明 `mcp>=1.2.0`，但 `mcp_server.py` 硬导入了 `mcp 2.x` 专属的 `from mcp.server.mcpserver import MCPServer`，若新环境解析到 `mcp 1.x` 会触发 `ImportError`。
- **改造方案**：
  - [src/lerua/agent/mcp_server.py](../src/lerua/agent/mcp_server.py)：优先导入 `mcp.server.mcpserver.MCPServer`（2.x），在 `ImportError` 时自动回退到 `mcp.server.fastmcp.FastMCP`（1.x）；新增 `_run_mcp_server()` 自动适配 2.x（`run(transport, host, port)`）与 1.x（通过 `mcp.settings.host/port` 传参）的 `streamable-http` 启动签名，并改为从 `lerua.runtime.build_sim_orchestrator` 装配实例。
  - [pyproject.toml](../pyproject.toml)：明确标注 `mcp>=1.2.0` 同时兼容 `mcp 2.x (MCPServer)` 与 `1.x (FastMCP)`。

---

## 2. 新增测试与回归验证（`tests/test_v024_hardening.py`）

新增 4 项专项回归用例：
1. `test_core_has_zero_upward_or_heavy_imports`：子进程隔离验证 `lerua.core` 零反向/重依赖导入。
2. `test_inverse_dynamics_torque_reporting_and_overload_block`：验证常规轨迹上报真实 `peak_torques_nm`，挂载 `6.0 kg` 过载重物后准确触发 `failure_reason == "torque_limit"`。
3. `test_dynamic_mjcf_scene_discovery_and_yaml_overrides`：验证 MJCF 自动发现 `red_cube / blue_block / yellow_cylinder`、三色放置区、桌面高度及 YAML 覆写。
4. `test_mcp_server_dual_version_run_adapter`：验证 `_run_mcp_server()` 同时兼容 `mcp 2.x` 与 `1.x` 的 HTTP 启动调用契约。

---

## 3. 架构全景（v0.2.4 完成后）

```text
lerua.core (纯抽象 + Pydantic 零重依赖)
   ├── types.py / interfaces.py / tool_schemas.py / orchestrator.py
   ▲
   ├── lerua.sim (ik_solver.py, mujoco_shadow.py, scene_inspector.py)
   ├── lerua.hardware (mock_backend.py)
   ├── lerua.perception (sim_perception.py)
   ├── lerua.policy (mock_skill.py)
   └── lerua.agent (mcp_tools.py, mcp_server.py [v1/v2 兼容])
   ▲
lerua.runtime (唯一装配层: build_sim_orchestrator)
```

至此，前期源码审查识别出的全部 **6 项技术细节已 100% 清零闭环**。
