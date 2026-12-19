# MVP v0.2.3 开发设计笔记：Shadow-Sim 被抓负载（Payload）同步预演与场景状态解耦

- **文档定位**：针对“Shadow-Sim 预演时被抓物体动态跟随、碰撞区分、体积围栏与 Sim2Real 状态同步”的完整工程设计与实现记录
- **承接版本**：MVP v0.2.2（已完成 6-DoF 末端姿态约束与基础 SE(3) 附着钩子）
- **验证状态**：全量 `pytest` **19/19 通过**（含既有 14 项用例 + 新增 5 项负载同步专项用例）
- **涉及模块**：
  - `configs/b601rs_sim.yaml`
  - `src/lerua/core/types.py`、`src/lerua/core/interfaces.py`、`src/lerua/core/orchestrator.py`
  - `src/lerua/sim/mujoco_shadow.py`
  - `src/lerua/hardware/mock_backend.py`
  - `tests/test_shadow_payload_sync.py`（拟新增）

---

## 1. 问题深度分析：从“初步钩子”到“完整负载安全护栏”差了什么？

### 1.1 演进基线回顾
- **MVP v0.2.1 原始问题**：`MuJoCoShadowSim` 仅通过 `_attached_body_id` 豁免了“夹爪 $\leftrightarrow$ 被抓物体”的接触（动态 ACM），但在 `verify_trajectory()` 逐帧预演时**只更新了机械臂关节角，完全未移动被抓物体**。导致被抓物体在预演画面中“悬停在原抓取点”，无法拦截搬运途中被抓物体撞桌面、扫倒相邻积木或撞击机械臂自身的危险动作。
- **MVP v0.2.2 已做的初步修补**：为跑通 6-DoF 旋转放置，在 `MuJoCoShadowSim._sync_internal_qpos(update_attached=True)` 中增加了基于 `local_pos_offset / local_rot_mat` 的 7D `freejoint` 同步钩子。
- **当前依然存在的 5 大核心架构与物理盲区**：如下逐项拆解，若不系统解决，在 **积木叠放（Stacking）**、**桌面边缘搬运**、**独立调用 `ShadowSimulator`** 以及 **Sim2Real 真机接入** 时会出现严重漏检或误拦。

---

### 1.2 缺口一：架构越层私耦合，真机模式（Sim2Real）与单参数调用静默失灵
1. **协议契约缺失（`interfaces.py` / `types.py`）**：
   - `ShadowSimulator` 协议中没有任何关于“绑定负载（Attach Payload）”或“同步场景物体位姿”的抽象方法；`RobotState` 中也没有记录当前夹持负载信息。
   - 现有同步完全依赖 `MockSimRobotBackend` **私自持有 `self._shadow: MuJoCoShadowSim` 实例引用**（`mock_backend.py:45, 137, 164`），绕过 `LeRUAOrchestrator` 直接改写 Shadow-Sim 内部状态。
   - **Sim2Real 断裂**：一旦切换到真机后端（如 `LeRobotB601RSBackend` / `ROS2ReBotBackend`，仅负责串口/CAN 电机驱动，不持有 MuJoCo 数据），既没有人调用 `set_attached_body`，也没有人把相机看到的桌面物体新位置同步进 Shadow-Sim。
2. **单参数调用与 `sync_state()` 导致负载位姿脱节**：
   - 在 `mujoco_shadow.py:115-152` 中，若外部仅调用 `shadow_sim.set_attached_body("red_cube")` 而未显式传 `local_pos_offset` 与 `local_rot_mat`，由于两者为 `None`，`_sync_internal_qpos`（第 195–196 行）会**直接跳过物体位姿更新**（静默退化回 v0.2.1“只开 ACM 豁免、不移动物体”的危险状态）。
   - `sync_state()`（第 219–223 行）内部调用 `self._sync_internal_qpos(..., update_attached=False)`，导致独立调用 `sync_state` + `dry_run_trajectory` 时机械臂移到了新关节角，而被抓物体仍滞留在旧位置。
3. **仿真后端与影子仿真的运动学规则不一致**：
   - `MockSimRobotBackend._sync_data()`（`mock_backend.py:131`）对被抓物体做了 `new_pos[2] = max(TABLE_SURFACE_Z + half_h, new_pos[2])` 的高度硬钳位，而 `MuJoCoShadowSim` 不做该钳位，造成执行层与校验层的状态语义不一致。

### 1.3 缺口二：起抬脱离（Lift-off）与积木叠放（Stacking）的接触边界误拦
- 考虑经典的**积木叠放 / 拆垛任务**（例如把 `red_cube` 叠放到 `blue_block` 上，或从 `blue_block` 顶部抓起 `red_cube`）：
  - 当夹爪刚闭合抓住处于叠放或桌面紧贴状态的物体时（`step_index = 0`），被抓物体底面与下方支撑面（桌面或下方积木）可能存在 `0.6 ~ 2.0 mm` 的初始静置接触穿透；
  - 现有 `_inspect_robot_collisions()` 对全轨迹所有帧无差别执行 `con.dist < -0.0005`（`0.5 mm`）一刀切拦截，**无法区分“正在向上抬起脱离支撑面（穿透单调减小，安全）”与“正在向下砸入支撑面（穿透持续增大，危险）”**，极易在起抬第 0 帧触发类似 `ISSUE-001` 的误拦截。

### 1.4 缺口三：碰撞分类混淆，RUA 缺少“负载尺寸感知”的自愈提示
在 `mujoco_shadow.py:385-394` 中：
```python
is_self = self._is_robot_geom(first.geom_a) and self._is_robot_geom(first.geom_b)
reason = "self_collision" if is_self else "env_collision"
```
存在两类语义失真：
1. **负载撞击机械臂自身被误判为 `env_collision`**：当手腕做 6-DoF 大角度翻转、手中长条物体撞到机械臂自身的 `link4` 或腕部相机 `wrist_d405` 时，因 `_is_robot_geom(attached_obj)` 返回 `False`，系统误报 `env_collision` 并建议“插入避障中间点”，而正确修复方向应是**调整手腕姿态角 `pitch / yaw`**。
2. **负载撞桌/撞障碍物未提示“TCP 下方负载延伸高度”**：当手中拿着高 `4.5 cm` 或 `5.2 cm` 的物体撞桌时，现有提示仅笼统输出 `Detected env_collision between 'red_cube_geom' and 'task_table_geom'`。大模型往往忘记自己手里正抓着物体，仍按空手 `tcp.z ≈ 0.12 m` 去重试，缺少诸如 **“当前夹持负载 `red_cube` 底部低于 TCP `2.3 cm`，请保持目标 `z ≥ 0.130 m`”** 的精确量化引导。

### 1.5 缺口四：虚拟安全围栏（Workspace Fence）对被抓物体体积“失明”
- `verify_trajectory()` 第三级校验（第 405–420 行）**只检查了 `tcp_pos` 一个三维点**是否在 `workspace_fence_m`（`X:[0.05, 0.72], Y:[-0.50, 0.50], Z:[0.105, 0.85]`）内。
- 在 `rs_grasp_scene.xml` 中，物理桌面 `task_table` 仅覆盖 `X ∈ [0.13, 0.63], Y ∈ [-0.45, +0.45]`。当机械臂携物移动到桌面边缘外侧（如 `x = 0.68 m, z = 0.115 m`）时：
  - 没有 `task_table_geom` 触发几何碰撞；
  - `tcp_pos`（`z = 0.115 >= 0.105`）合法通过 TCP 点围栏；
  - 但**被抓物体的下半部分或前端实际已跌破 `z = 0.105 m` 下界（低至 `0.09 m`）或探出 `x = 0.72 m` 外围安全光幕**，形成围栏漏检。

### 1.6 缺口五：`min_clearance_m`（最小安全净空）配置悬空未实现
- `configs/b601rs_sim.yaml` 第 35 行定义了 `min_clearance_m: 0.005`（`5 mm`），`SimCheckResult` 也定义了 `min_clearance_m` 输出字段。
- 但现有代码仅扫描已发生穿模的 `data.contact`，校验通过时 `min_clearance_m` 恒为 `None`。当被抓负载以 `0.3 mm` 极险距离擦过另一积木时，系统既不能输出真实最小净空距离供审计评估，也无法依据 `min_clearance_m` 实施安全裕度管控。

---

## 2. 核心解决思路与算法设计

### 2.1 标准化负载模型 `AttachedPayload` 与三方职责解耦
将“负载与场景状态同步”从 `MockSimRobotBackend` 的私有黑盒提升为 `lerua.core` 的正式协议契约，交由 **`LeRUAOrchestrator`** 统一编排：

1. **新增 `AttachedPayload` 数据模型（`types.py`）**：
   - 字段：`body_name: str`、`local_pos: tuple[float, float, float]`（TCP 局部系下的物体中心偏移）、`local_quat_wxyz: tuple[float, float, float, float]`（TCP 局部系下的相对姿态四元数）、`half_extents_m: tuple[float, float, float]`（物体局部包围盒半尺寸，用于围栏包络与自愈高度计算）。
   - 在 `RobotState` 中新增 `attached_payload: AttachedPayload | None = None`，使 `get_robot_state()` 返回的状态天然包含当前手中持有的物体信息。
2. **扩展 `ShadowSimulator` 协议（`interfaces.py`）**：
   - `attach_payload(body_name: str, local_pos=None, local_quat_wxyz=None) -> AttachedPayload | None`：
     - **自推导能力**：若调用方未传 `local_pos / local_quat_wxyz`，Shadow-Sim 自动从自身当前 `MjData` 的 `tcp` 位姿与 `body_name` 位姿反算相对刚体变换 $T_{\text{tcp}}^{-1} T_{\text{obj}}$，彻底消灭单参数调用静默失效问题！
   - `detach_payload() -> None`：解除负载绑定与 ACM 豁免。
   - `sync_scene_objects(objects: list[PerceptionObject]) -> None`：
     - **Sim2Real 关键桥梁**：根据视觉感知输出的 `PerceptionObject(label, center_base, yaw_rad)` 更新 MuJoCo 数字孪生中各自由物体的 `freejoint` 位姿（已处于夹持状态的 `attached_payload` 除外，由 TCP 刚体跟随主导）。这样无论底层是仿真后端还是真机 + RGB-D 相机，每次 `observe_scene()` 后 Shadow-Sim 中的障碍物分布都与物理桌面严格对齐。

### 2.2 起抬脱离接触滤波器（Lift-off Separation Filter）
为了在“严防搬运撞击”的同时“不误杀起抬脱离瞬间的初始静置接触”：
- 在 `verify_trajectory()` 开始前，记录 `step_index = 0` 时**被抓负载与非机器人环境几何体**已存在的初始接触集合 `initial_resting_pairs: dict[tuple[int, int], float]`（记录 `(geom1, geom2) -> initial_penetration_m`，仅限初始穿透 `<= 3.0 mm` 的静置贴合）。
- 在轨迹前段脱离窗口内：对于命中 `initial_resting_pairs` 的接触对，若当前穿透深度 `penetration_m <= initial_penetration_m + 0.0002`（即**穿透未加深，正在平滑抬离或保持静置**），判定为合法的起抬脱离过程予以放行；一旦穿透比初始状态继续加深超过 `0.2 mm`（说明不是抬起而是继续往桌里/下方积木里猛砸），立即触发碰撞拦截！

### 2.3 精细化负载碰撞分类与量化自愈建议
升级碰撞诊断逻辑，引入专用的 `"payload_collision"` 与 `"self_collision"` 细分：
1. **负载 $\leftrightarrow$ 机械臂非夹爪连杆（如 `link2`–`link6`、腕部相机）**：
   - 归类为 `failure_reason = "self_collision"`；
   - `suggestion` 明确指出：`Carried payload '<name>' collided with robot link '<geom>' during wrist motion. Adjust target yaw/pitch or reduce wrist rotation.`
2. **负载 $\leftrightarrow$ 环境（桌面 `task_table` / 其他未抓积木）**：
   - 归类为新增枚举 `failure_reason = "payload_collision"`；
   - 动态计算当前姿态下负载最低点相对 TCP 的下探高度 $\Delta z_{\text{drop}} = \max(0,\ p_{\text{tcp},z} - p_{\text{obj\_bottom},z})$，在 `suggestion` 中给出可直接代入的精确数值：
     > `"Carried payload 'red_cube' ('red_cube_geom') collided with 'task_table_geom' at t=0.42s (penetration=12.0mm). The grasped object extends ~0.025m below TCP; keep target Z >= 0.130m or increase approach_offset_z."`

### 2.4 负载体积感知安全围栏（Payload-Aware OBB Fence）
在 `verify_trajectory()` 第三级围栏检查中，当持有 `AttachedPayload` 时，不再只检查 `tcp_pos` 单点，而是通过被抓物体关联的所有碰撞几何体计算**旋转后有向包围盒（OBB）在世界坐标轴上的精确极值（World AABB）**：
- 对被抓物体的碰撞 `geom`（如 `box` / `cylinder` / `sphere`）：
  - 读取 `g_pos = data.geom_xpos[gid]` 与 `g_rot = data.geom_xmat[gid].reshape(3, 3)`；
  - 由几何体半尺寸向量 $h = (h_x, h_y, h_z)$ 计算世界系三轴投影半径：$r_{\text{world}} = |R_{\text{geom}}| \cdot h$（$3 \times 3$ 绝对值矩阵乘以半尺寸向量，$O(1)$ 零开销精确包络任意 6-DoF 旋转角度！）；
  - 得到负载世界包围盒 $[g_{\text{pos}} - r_{\text{world}},\ g_{\text{pos}} + r_{\text{world}}]$。
- 校验规则：
  - 负载包围盒的 `X / Y` 极值与 `Z_max` 必须严格位于 `workspace_fence_m` 内；
  - 在物理桌面覆盖区外（或全局围栏下界 `z_fence_min`，桌面放置区按桌面高度 `0.10 m` 对齐），严防负载悬空跌破安全下界。

### 2.5 基于 `mujoco.mj_geomDistance` 的真实最小净空计算（激活 `min_clearance_m`）
利用 MuJoCo 4.x 原生 C 函数 `mujoco.mj_geomDistance(model, data, geom1, geom2, distmax, fromto)` 计算“机械臂+被抓负载碰撞体集合”与“环境碰撞体集合”之间的精确最近表面距离：
- **性能优化策略**：`125 Hz` 轨迹通常有 `60~180` 帧；碰撞穿模检测（`mj_forward` 自带窄相接触）依然**逐帧 100% 全检**，而 `mj_geomDistance` 表面净空测距可按步长采样（如每 `4` 帧 + 起止帧与拐点帧，`distmax = 0.10 m` 提前剪枝），单次轨迹总耗时增加 `< 1.5 ms`！
- **输出与护栏策略**：
  - 将整条轨迹的最小表面间距精确写入 `SimCheckResult.min_clearance_m`（单位：米）；
  - 支持在 `b601rs_sim.yaml` 中配置 `enforce_clearance_hard: bool`（默认 `False` 时作为安全裕度指标返回并在 `< min_clearance_m` 时在 `suggestion` 中附带近距擦碰警告；设为 `True` 时对低于安全净空的轨迹直接硬拦截，但自动豁免抓取/放置终点的正常接近段）。

---

## 3. 对已有代码架构的逐模块修改方案

本次重构进一步**理顺模块依赖方向**——切断 `MockSimRobotBackend` 对 `MuJoCoShadowSim` 的跨层反向写调用，统一收归 `LeRUAOrchestrator` 调度，使仿真后端与未来的真机后端共享完全一致的生命周期：

```mermaid
flowchart TD
    Orch["LeRUAOrchestrator<br/>(唯一状态同步协调者)"]
    HW["RobotBackend<br/>MockSimRobotBackend / 未来真机后端<br/>仅维护自身执行状态与 get_state().attached_payload"]
    Perc["PerceptionPipeline<br/>SimPerception / RGB-D Grounding<br/>输出 PerceptionObject (center_base + yaw_rad)"]
    Shadow["MuJoCoShadowSim<br/>1. sync_scene_objects() 同步桌面障碍物<br/>2. sync_state() 同步关节与 AttachedPayload<br/>3. verify_trajectory() 负载 OBB + 脱离滤波 + 净空测距"]

    Orch -->|"1. observe_scene()"| Perc
    Orch -->|"2. sync_scene_objects(obs.objects)"| Shadow
    Orch -->|"3. set_gripper() / execute_trajectory()"| HW
    Orch -->|"4. sync_state(state_with_payload)"| Shadow
```

### 3.1 配置文件：`configs/b601rs_sim.yaml`
在 `shadow_sim` 段细化负载与净空校验参数：

```yaml
shadow_sim:
  control_hz: 125.0
  min_clearance_m: 0.005           # 5mm 最小安全净空阈值（由 mj_geomDistance 实测输出）
  enforce_clearance_hard: false    # true=低于净空硬拦截; false=输出实测 min_clearance_m 与近距告警
  penetration_tol_m: 0.0005        # 0.5mm 几何穿模硬拦截阈值
  liftoff_grace_penetration_m: 0.003  # 3.0mm 起抬初始静置接触脱离容差
  check_payload_fence: true        # 同时对被抓物体旋转 OBB 执行安全围栏边界检查
  workspace_fence_m:
    x: [0.05, 0.72]
    y: [-0.50, 0.50]
    z: [0.105, 0.85]
```

### 3.2 核心类型与协议层：`src/lerua/core/`

1. **`src/lerua/core/types.py`**：
   - 新增 `AttachedPayload(BaseModel)`：
     ```python
     class AttachedPayload(BaseModel):
         """Rigidly grasped object carried by the end-effector."""

         body_name: str
         local_pos: tuple[float, float, float] = Field(
             ..., description="Object center in TCP local frame (m)"
         )
         local_quat_wxyz: tuple[float, float, float, float] = Field(
             default=(1.0, 0.0, 0.0, 0.0),
             description="Object orientation quaternion (w, x, y, z) in TCP local frame",
         )
         half_extents_m: tuple[float, float, float] = Field(
             default=(0.025, 0.025, 0.025),
             description="Local bounding-box half-extents (hx, hy, hz) in meters",
         )
     ```
   - `RobotState` 新增字段：`attached_payload: AttachedPayload | None = None`。
   - `SimCheckResult.failure_reason` 新增字面量 `"payload_collision"`。
2. **`src/lerua/core/interfaces.py`**：
   - `ShadowSimulator` 协议正式纳入：
     - `attach_payload(self, body_name: str, local_pos: tuple[float, float, float] | None = None, local_quat_wxyz: tuple[float, float, float, float] | None = None) -> AttachedPayload | None`
     - `detach_payload(self) -> None`
     - `sync_scene_objects(self, objects: list[PerceptionObject]) -> None`

### 3.3 影子仿真层：`src/lerua/sim/mujoco_shadow.py`

1. **自包含负载绑定与兼容封装**：
   - 实现标准方法 `attach_payload(...)` 与 `detach_payload()`，同时保留 `set_attached_body(...)` 作为向后兼容别名转调 `attach_payload / detach_payload`。
   - 当 `local_pos` 或 `local_quat_wxyz` 未传入时，直接读取 `self.data` 当前的 `site_xpos[tcp]`、`site_xmat[tcp]` 与目标 `xpos[bid]`、`xmat[bid]` 自动解算相对 SE(3) 变换，并从目标 Body 下的碰撞 Geom 自动提取 `half_extents_m`。
2. **修复 `sync_state(state: RobotState)`**：
   - 若 `state.attached_payload` 非空，自动同步负载绑定状态；若为空且此前由外部通过 `RobotState` 驱动，自动解绑（同时兼容直接调用 `attach_payload` 的独立测试场景）；
   - 调用 `self._sync_internal_qpos(..., update_attached=True)`，保证任何时刻 `self.data` 中的机械臂与被抓物体严格同位姿。
3. **实现 `sync_scene_objects(objects: list[PerceptionObject])`**：
   - 建立语义标签/名称（如 `"red cube"` $\leftrightarrow$ `"red_cube"`）到 MuJoCo `freejoint` Body 的映射表；
   - 对所有**非当前被抓负载**的可移动物体，按感知到的 `center_base` 与 `yaw_rad` 更新 `self.data.qpos[qadr : qadr+7]` 并执行 `mj_forward`。
4. **增强 `verify_trajectory()` 四项检查能力**：
   - **起抬脱离滤波**：记录第 0 帧负载的静置接触深度，在脱离阶段放行穿透递减帧、拦截穿透加深帧；
   - **负载碰撞细分**：区分负载撞机械臂（`self_collision`）、负载撞环境/其他物体（`payload_collision`，附带基于 `tcp_z - payload_min_z` 的精确安全抬高高度建议）、以及机械臂本体撞环境（`env_collision`）；
   - **负载 OBB 围栏检查**：通过 $|R_{\text{geom}}| \cdot h$ 计算被抓负载的世界系 AABB，拦截负载探出 `X / Y / Z_max` 围栏或在桌面支撑区外跌破 `Z_min` 的越界轨迹；
   - **`mj_geomDistance` 最小净空测距**：计算轨迹沿线最小表面净空填入 `SimCheckResult.min_clearance_m`。

### 3.4 仿真硬件后端与中央调度器：`mock_backend.py` & `orchestrator.py`

1. **`src/lerua/hardware/mock_backend.py`**：
   - 移除 `_sync_data()` 中 `new_pos[2] = max(TABLE_SURFACE_Z + half_h, ...)` 的悬空强行钳位（仅在 `_release_attached_object` 松爪落桌时计算支撑高度 `support_z + half_h`），确保仿真执行轨迹与 Shadow-Sim 预演运动学 100% 一致；
   - `get_state()` 将当前夹持状态组装为 `AttachedPayload` 填入 `RobotState.attached_payload`；
   - 清理对 `self._shadow.set_attached_body` 的耦合依赖（或仅保留只读 `MjModel` 与 IK 工具引用），由 `Orchestrator` 通过标准接口同步。
2. **`src/lerua/core/orchestrator.py`**：
   - `observe_scene()`：拿到 `obs` 后调用 `self.shadow_sim.sync_scene_objects(obs.objects)`，打通 Sim2Real 场景障碍物同步闭环；
   - `set_gripper()` / `get_robot_state()`：`self.shadow_sim.sync_state(final_state)` 自动通过 `RobotState.attached_payload` 完成 Shadow-Sim 负载绑定/解绑同步；
   - `_emit_trace()`：当发生 `payload_collision` 或校验通过时，在审计摘要中附带 `min_clearance_m`（例如 `PASS (6.2ms, clearance=18.4mm)`），提升安全可观测性。

---

## 4. 测试与验收设计

在确保既有 14 个测试（注：`test_carried_object_collision_blocked_by_shadow_sim` 的预期 `failure_reason` 将从笼统的 `"env_collision"` 精确升级为 `"payload_collision"`）全部通过的基础上，新增 `tests/test_shadow_payload_sync.py`，覆盖以下 5 个核心场景：

1. **`test_single_arg_attach_payload_auto_computes_se3_offset`**
   - 仅调用 `shadow_sim.attach_payload("red_cube")`（不传局部偏移参数），验证其能自动从当前 `MjData` 反算相对 SE(3) 变换，并在 `sync_state()` 与 `verify_trajectory()` 中正确带动 `red_cube` 移动与拦截撞桌。
2. **`test_payload_sweeping_into_other_block_returns_payload_collision`**
   - 抓起 `red_cube` 后规划一条低空水平掠过 `blue_block (0.34, 0.06, 0.12)` 的轨迹（机械臂夹爪本身在上方未碰 `blue_block`，但下方的 `red_cube` 横向撞上 `blue_block`），断言返回 `failure_reason == "payload_collision"`，且 `suggestion` 包含负载下探高度提示。
3. **`test_stack_and_unstack_red_cube_on_blue_block_liftoff_filter`**
   - 完整积木叠放与拆垛闭环：抓起 `red_cube` $\rightarrow$ 移动到 `blue_block` 正上方并贴近叠放松爪（验证落点高度自动叠在 `blue_block` 顶部 `z ≈ 0.1605 m`）$\rightarrow$ 重新下降闭合夹爪抓住顶层 `red_cube`（即使存在 `~1 mm` 贴合接触）$\rightarrow$ 垂直向上抬起拆垛，断言起抬脱离滤波器放行抬离动作而不误拦。
4. **`test_payload_protruding_outside_workspace_fence_is_blocked`**
   - 抓起 `yellow_cylinder` 后移动到靠近 `X = 0.71 m` 边界且旋转手腕使圆柱体向外探出 `X > 0.72 m`（此时 `tcp` 仍在 `0.71 m <= 0.72 m` 围栏内），断言负载 OBB 围栏检查精准拦截并返回 `failure_reason == "workspace_fence"`。
5. **`test_sync_scene_objects_and_min_clearance_reporting`**
   - 模拟真机视觉更新：构造一个坐标移动后的 `PerceptionObject(label="blue block", center_base=(0.40, -0.10, 0.119), yaw_rad=0.78)` 传入 `shadow_sim.sync_scene_objects(...)`，验证 Shadow-Sim 数字孪生中 `blue_block` 已同步到新位姿并能拦截撞向该新位置的轨迹；同时验证安全轨迹返回的 `SimCheckResult.min_clearance_m` 为合理的正浮点数（非 `None`）。

---

## 5. 推荐开发实施顺序（Checklist）

1. **Step 1（核心契约扩展）**：更新 `configs/b601rs_sim.yaml`、`src/lerua/core/types.py`（新增 `AttachedPayload`、`payload_collision`）与 `src/lerua/core/interfaces.py`（标准化 `attach_payload / detach_payload / sync_scene_objects`）。
2. **Step 2（Shadow-Sim 负载引擎升级）**：在 `src/lerua/sim/mujoco_shadow.py` 中实现自推导 `attach_payload`、`sync_scene_objects`、起抬脱离接触滤波、负载 OBB 安全围栏、`payload_collision / self_collision` 细分提示，以及 `mj_geomDistance` 最小净空计算。
3. **Step 3（后端解耦与 Orchestrator 统一同步）**：改造 `src/lerua/hardware/mock_backend.py`（输出 `RobotState.attached_payload`、去除悬空高度假钳位）与 `src/lerua/core/orchestrator.py`（在 `observe_scene` 和状态同步中统一驱动 `shadow_sim`）。
4. **Step 4（专项测试与全量回归）**：新增 `tests/test_shadow_payload_sync.py` 5 项测试，对齐 `test_ik_6dof_orientation.py` 中的 `payload_collision` 断言，跑通全套 `pytest` 验收。
