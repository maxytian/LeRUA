# MVP v0.2.1 架构升级笔记：动态 ACM（允许碰撞矩阵）与真实抓放物体同步

- **对应问题单**：[ISSUE_001_GRASP_ACM_COLLISION.md](../notes/ISSUE_001_GRASP_ACM_COLLISION.md)
- **升级目标**：解决“夹爪闭合抓住物体后，抬起阶段被 Shadow-Sim 误判撞击被抓物体”的经典机器人规划问题，并打通**抓取附着 $\rightarrow$ 空中搬运 $\rightarrow$ 松爪落桌 $\rightarrow$ 3D 观察窗实时同步**的完整 Pick-and-Place 仿真闭环。

---

## 1. 代码修改方案逐模块拆解

### 1.1 `src/lerua/sim/mujoco_shadow.py`（引入动态 ACM 与世界状态同步）
1. **识别夹爪连杆集合 `_gripper_body_ids`**：
   - 收集 `gripper_end`、`gripper_left`、`gripper_right` 三个 Body ID，用于精确限定豁免范围（只豁免夹爪与被抓物体的接触，**绝不豁免大臂/小臂撞物体，也不豁免夹爪撞桌面或撞其他未抓取物体**）。
2. **新增动态 ACM 状态与接口**：
   - `set_attached_body(body_name: str | None)`：记录当前被抓取物体的 Body ID（`self._attached_body_id`）；松爪时传 `None` 立刻恢复严格碰撞检测。
   - `sync_world_qpos(full_qpos: np.ndarray)`：将仿真后端中桌面物体的最新 `qpos` 同步到 Shadow-Sim 内部的隔离 `MjData`，确保物体被搬运到新位置后，Shadow-Sim 里的场景与现实保持一致。
3. **升级 `_inspect_robot_collisions()`**：
   - 检查接触对 `(b1, b2)` 时，如果 `self._attached_body_id is not None` 且满足：
     - `(b1 == attached_body_id and b2 in _gripper_body_ids)` 或 `(b2 == attached_body_id and b1 in _gripper_body_ids)`，
     - 则判定为合法的“抓取接触（Allowed Collision）”，予以放行。

### 1.2 `src/lerua/hardware/mock_backend.py`（抓取检测、物体附着跟随与全量 UDP 推流）
1. **维护可抓取物体注册表**：
   - 记录官方场景中 `red_cube`（半高 `0.0225 m`）、`blue_block`（半高 `0.019 m`）、`yellow_cylinder`（半高 `0.026 m`）的 Body ID、Freejoint `qpos` 地址及桌面高度（`0.10 m`）。
2. **`set_gripper(width_ratio)` 增加自动抓/放判定**：
   - **抓取判定（闭合 `width_ratio < 0.65` 且当前空手）**：检测末端 `tcp` 与可抓取物体中心的距离（XY `< 0.045 m` 且 Z `< 0.045 m`），命中则绑定 `self._attached_body_name`，记录局部偏移量 `self._attach_offset = obj_pos - tcp_pos`，并调用 `self._shadow.set_attached_body(body_name)` 开启 ACM 豁免。
   - **释放判定（张开 `width_ratio >= 0.70` 且当前持有物体）**：解除绑定，将物体高度平稳放置到当前 XY 位置的桌面表面（`z = 0.10 + half_height`），并调用 `self._shadow.set_attached_body(None)` 关闭 ACM 豁免。
3. **`_sync_data()` 实现跟随搬运与全量同步**：
   - 更新机械臂关节后先做一次 `mj_forward` 获取最新 `tcp` 位姿；
   - 若持有物体，同步更新该物体的 `freejoint` 位置为 `tcp_pos + attach_offset`（下限钳位不穿桌），再次 `mj_forward`；
   - 调用 `self._shadow.sync_world_qpos(self._data.qpos)` 让 Shadow-Sim 实时感知物体移动；
   - **UDP 推流升级**：在广播的 JSON 包中增加 `"qpos": self._data.qpos.tolist()`（完整世界状态，含机械臂 + 所有桌面物体 6D Pose）。

### 1.3 `scripts/live_viewer.py`（支持完整世界 `qpos` 实时渲染）
- 接收到 UDP 数据包后，优先使用 `msg["qpos"]` 一次性更新 `vis_data.qpos[:]`（同时兼容旧版仅含 `joints` 的格式），从而在 MuJoCo 3D 窗口里实时看到**红方块被抓起、随机械臂跨桌面移动、松爪后稳稳落入红色方框**的全过程。

### 1.4 `tests/test_orchestrator_e2e.py`（新增端到端 Pick-and-Place 回归测试）
- 新增 `test_pick_and_place_red_cube_with_acm()`，全自动验证：
  - 悬停红方块 $\rightarrow$ 下降 $\rightarrow$ 闭合夹爪触发 ACM 附着 $\rightarrow$ 抬起并搬运至红区 `(0.49, -0.16)` $\rightarrow$ 松爪落桌 $\rightarrow$ 调用 `observe_scene` 断言 `red cube` 的实际坐标已成功移动至红区内（误差 `< 2 cm`）。

---

## 2. 指令可视化与全链路可观测性（Observability）

为了直观透明地看到大模型发出的每一条 MCP 指令及其 Shadow-Sim 安检结果，在 v0.2.1 同步补齐了「三联可观测性」：

1. **JSONL 结构化审计留档（`src/lerua/core/orchestrator.py`）**：
   - 每次工具调用（`observe_scene` / `move_to_pose` / `set_gripper` / `dry_run_trajectory` / `emergency_stop` 等）自动记录 `seq`、`timestamp`、`tool`、`args`、`status`、`summary`、`target_pose`、`passed`，追加写入 `outputs/logs/trace_<session>.jsonl`。
2. **UDP 实时事件流广播（`src/lerua/hardware/mock_backend.py`）**：
   - 通过 `emit_event()` 复用本机 UDP `19876` 端口（以 `"type": "event"` 与 `"type": "state"` 区分），将大模型指令与拦截结果零延迟推送给独立观察窗。
3. **3D 目标意图球 + 终端彩色指令流（`scripts/live_viewer.py`）**：
   - 终端实时滚动彩色打印每一条大模型调用入参与安检状态（`[PASS]` 绿色、`[BLOCKED]` / `[ESTOP]` 红色、`[OK]` 青色）；
   - 复用官方 `rs_grasp_scene.xml` 内置的 `ik_target` mocap 小球：每次 `move_to_pose` 时在 3D 场景的目标坐标 `(x, y, z)` 处实时点亮目标球——**绿色半透明球 = Shadow-Sim 放行**，**红色高亮球 = Shadow-Sim 拦截的危险目标点**。

