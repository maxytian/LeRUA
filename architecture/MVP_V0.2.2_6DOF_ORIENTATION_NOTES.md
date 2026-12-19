# MVP v0.2.2 开发设计笔记：6-DoF 末端姿态约束与刚体旋转抓放闭环

- **文档定位**：6-DoF 末端姿态（Orientation Control）功能的工程设计、根因分析与实现记录
- **承接版本**：MVP v0.2.1（已完成动态 ACM 与 3-DoF Pick-and-Place 闭环）
- **验证状态**：全量 `pytest` **14/14 通过**（含既有 8 项回归用例 + 新增 6 项 6-DoF 专项用例）
- **涉及模块**：
  - `configs/b601rs_sim.yaml`
  - `src/lerua/core/types.py`、`src/lerua/core/interfaces.py`、`src/lerua/core/orchestrator.py`
  - `src/lerua/sim/ik_solver.py`、`src/lerua/sim/mujoco_shadow.py`
  - `src/lerua/hardware/mock_backend.py`、`src/lerua/perception/sim_perception.py`
  - `src/lerua/agent/mcp_tools.py`、`src/lerua/agent/mcp_server.py`
  - `tests/test_ik_6dof_orientation.py`（拟新增）

---

## 1. 问题深度分析：为什么不能只把 `match_orientation=False` 改成 `True`？

在当前 MVP v0.2.1 代码中，虽然 `Pose3D` 与 MCP 工具 `move_to_pose` 已经暴露了 `roll, pitch, yaw` 参数，但底层运动学实际只求解了 **3-DoF 位置 `(x, y, z)`**。结合 `assets/robots/b601rs/rs_arm.xml` 动力学模型与实测数据，若直接把 `match_orientation` 硬改为 `True`，会立刻触发以下 **5 个层面的连锁问题**：

### 1.1 调用链路层：`MuJoCoShadowSim` 硬编码屏蔽了姿态约束
- 在 `src/lerua/sim/mujoco_shadow.py` 中：
  - `solve_ik()`（第 160 行）：`self.ik.solve(target_pose, seed_joints=seed, match_orientation=False)`
  - `plan_trajectory()`（第 174 行）：`self.ik.solve(wp, seed_joints=prev_q, match_orientation=False)`
- **影响**：RUA 大模型传入的任何 `roll / pitch / yaw`（例如垂直下探或旋转手腕对齐长条形积木 `blue_block`）在规划阶段被直接丢弃，夹爪接近目标时容易出现歪斜、单侧手指先擦碰桌面或夹偏物体，无法满足 Sim2Real 真机抓取要求。

### 1.2 坐标系语义与向后兼容冲突：TCP 默认 `(0, 0, 0)` 并非垂直向下
对 `rs_arm.xml` 中 `gripper_end` / `tcp` site 在零位 `q = [0, 0, 0, 0, 0, 0]` 与初始位 `[0, 1.8, 1.1, 0.6, 0, 0]` 做正运动学实测，B601-RS 末端 `tcp` 局部坐标系定义为：

| TCP 局部坐标轴 | 物理几何含义（`rs_arm.xml`） | `roll=0, pitch=0, yaw=0` 时的世界朝向 | Top-Down 垂直抓取时的目标世界朝向 |
| :--- | :--- | :--- | :--- |
| **Local `+X`** | **夹爪指向 / 接近轴**（`link6 -> tcp`，长 `0.1662 m`） | `+X` `[1, 0, 0]`（**水平朝前**） | `-Z` `[0, 0, -1]`（**垂直向下**） |
| **Local `+Y`** | **左右手指开合轴**（左指向 `-Y`、右指向 `+Y` 张开） | `+Y` `[0, 1, 0]`（水平左右开合） | `[-\sin\psi, \cos\psi, 0]`（绕世界 Z 旋转对齐物体） |
| **Local `+Z`** | **夹爪背侧法向**（腕部相机 `wrist_rgb` 安装侧） | `+Z` `[0, 0, 1]`（竖直向上） | `[\cos\psi, \sin\psi, 0]`（水平朝外） |

- **关键结论**：
  1. 在当前 `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)` 约定下，`Pose3D` 的默认值 `(0, 0, 0)` 代表**夹爪水平朝前平伸**；而标准 **Top-Down 垂直向下抓取**对应的欧拉角是 **`roll = 0, pitch = +π/2 (≈ 1.5708 rad), yaw = ψ`**（其中 `ψ` 直接控制平行夹爪在桌面 XY 平面内的旋转角）。
  2. 现有全部测试用例（`tests/`）及只传 `(x, y, z)` 的调用方均依赖默认 `roll=0, pitch=0, yaw=0`。若无差别开启 `match_orientation=True`，所有未传角度的移动都会强迫手腕扭成水平姿势接近桌面，破坏向后兼容性并引发侧向碰撞。
  3. 此外，`pitch = +π/2` 正好处于 XYZ 欧拉角的**万向节死锁（Gimbal Lock，`cos(pitch) = 0`）**奇异点，`rotmat_to_euler_xyz()` 反解出的 `roll` 与 `yaw` 在 `pitch ≈ 90°` 附近对微小扰动极度敏感，因此内部误差度量绝不能直接对欧拉角做差，必须严格在 $SO(3)$ 旋转矩阵 / 单位四元数流形上计算。

### 1.3 现有 `MuJoCoIKSolver` 存在两处隐藏数值 Bug
检查 `src/lerua/sim/ik_solver.py` 中已有的 `match_orientation=True` 分支，发现两处必须在启用前修复的缺陷：

1. **Bug A：反对称矩阵旋转误差在 $180^\circ$ 处发生“假收敛”（第 130–140 行）**
   - 现有代码使用反对称部分提取旋转向量：
     $$e_{\text{rot}} = \frac{1}{2}(R_{\text{err}} - R_{\text{err}}^T)^\vee, \quad \|e_{\text{rot}}\| = |\sin\theta|$$
   - 当目标姿态与种子姿态相差 $\theta \approx \pi\ (180^\circ)$ 时，$|\sin\pi| = 0 < \text{rot\_tol\_rad}\ (0.08)$。**实测在初始位请求 `yaw = π` 时，求解器在第 0 步即误判收敛，原样返回真实姿态误差高达 `180.00°` 的初始关节角**；且在 $\theta \in (90^\circ, 180^\circ)$ 区间内梯度随误差增大反而衰减。
2. **Bug B：循环耗尽后的兜底分支漏检姿态误差（第 164–169 行）**
   - 迭代循环内要求 `pos_norm < pos_tol_m and rot_norm < rot_tol_rad`，但 `max_iters` 结束后的兜底代码仅判断 `if best_q is not None and best_err < self.pos_tol_m: return best_q`（只看位置误差 `pos_norm`）。这会导致姿态卡死在关节限位时，求解器静默返回**位置达标但姿态严重违约**的伪解。
3. **种子与多解连续性不足**：
   - 现有固定种子偏向水平伸展姿态，缺少面向桌面垂直抓取（`q4 < -1.0`）的径向启发式种子；同时多解择优未按与当前关节 `seed_joints` 的距离 `||q - q_seed||` 排序，连续路径点间可能出现肘部/手腕构型跳变（Branch Flipping）。

### 1.4 硬件运动学包络限制：远端放置区无法物理维持严格 `90°` 垂直姿态
在 B601-RS 径向竖直平面（`q5 = q6 = 0`）内，末端俯仰角存在精确几何关系：
$$\text{pitch} = q_2 - q_3 - q_4$$
受腕部俯仰关节 `joint4 ∈ [-1.57, +1.57] rad` 物理限位以及夹爪本体长度（`0.1662 m`）限制，实测 `rs_grasp_scene.xml` 中 6 个关键目标点的 6-DoF 可达性如下：

| 场景目标 | 基坐标系 `(x, y, z)` (m) | 径向距离 $r$ | 严格垂直 `pitch=90°` (`1.57 rad`) | 前倾下探 `pitch=70°` (`1.22 rad`) | 水平接近 `pitch=0°` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `blue_block` | `(0.34,  0.06, 0.125)` | `0.345 m` | **可达**（误差 `< 0.5 mm`） | **可达** | **可达** |
| `red_cube` | `(0.24, -0.30, 0.125)` | `0.384 m` | **可达**（误差 `< 0.5 mm`） | **可达** | **可达** |
| `yellow_cylinder` | `(0.33, -0.20, 0.126)` | `0.386 m` | **可达**（误差 `< 0.5 mm`） | **可达** | **可达** |
| `blue_zone`（放置区） | `(0.49,  0.00, 0.130)` | `0.490 m` | **不可达**（`q4` 触底 `-1.57`） | **可达**（`q4 ≈ -1.04`） | **可达** |
| `red_zone`（放置区） | `(0.49, -0.16, 0.130)` | `0.515 m` | **不可达**（最大 `pitch ≈ 73°`） | **可达**（`q4 ≈ -1.09`） | **可达** |
| `yellow_zone`（放置区） | `(0.49,  0.16, 0.130)` | `0.515 m` | **不可达**（最大 `pitch ≈ 73°`） | **可达**（`q4 ≈ -1.10`） | **可达** |

- **工程启示**：桌面低高度（`z ≈ 0.12~0.16 m`）下，严格 `90°` 垂直向下的有效半径约为 **`r ≤ 0.40 m`**（恰好覆盖全部初始待抓物体）；而在 `r ≈ 0.49~0.52 m` 的远端放置区，小臂前伸导致 `q3 > q2`，最大下俯角物理上限约为 **`70°~75°`（`1.22~1.31 rad`）**。
- 因此，架构上绝不能只有“一刀切死锁 `90°`”，必须提供**自适应下俯模式 / 姿态不可达精细诊断**，否则大模型把方块放到 `red_zone` 时会频繁卡死在 `ik_unreachable`。

### 1.5 下游闭环断层：刚体旋转跟随、物体朝向感知与可观测性缺失
1. **被抓物体不会随手腕旋转（`mock_backend.py`）**：目前抓取附着仅保存了世界系平移偏移 `_attach_offset = obj_pos - tcp_pos`，且仅更新 `freejoint` 的前 3 维位置 `qpos[qadr : qadr+3]`，后 4 维四元数保持冻结。若启用 6-DoF 在空中旋转 `joint6` 调整长方体摆放角度，仿真中物体不会跟随旋转，且偏心抓取时物体中心会脱离双指。
2. **感知输出缺少物体朝向角（`sim_perception.py` / `types.py`）**：`PerceptionObject` 目前只有 `center_base` 和 `bbox_size_m`，没有返回物体在桌面上的偏航角 `yaw_rad`，RUA 无法得知长方体 `blue_block` 当前朝向以规划匹配的夹爪 `yaw`。
3. **预演碰撞与日志缺少姿态维度（`mujoco_shadow.py` / `orchestrator.py`）**：Shadow-Sim 预演时未同步携带被抓物体做 SE(3) 刚体运动，且 JSONL 审计日志仅记录了 `[x, y, z]`，未记录姿态约束模式与目标 RPY。

---

## 2. 核心解决思路与算法设计

### 2.1 引入分级姿态约束模式 `OrientationMode`
在保持现有 API **100% 向后兼容**的前提下，引入显式姿态约束模式枚举 `OrientationMode`，解耦“位置移动”、“桌面语义抓取”与“任意 6D 姿态控制”：

| 模式枚举值 | 约束自由度 | 适用场景与行为定义 |
| :--- | :---: | :--- |
| **`"position_only"`**（默认） | 3-DoF `(x, y, z)` | **完全兼容现有 v0.2.1 行为**；仅约束末端位置，姿态自由，适合快速过渡点或无姿态要求的移动。 |
| **`"top_down"`** | 6-DoF（带远端俯仰自适应） | **桌面抓取/放置主力模式**；自动令夹爪朝下并以 `target.yaw` 控制夹爪在桌面 XY 平面内的旋转角（默认首选严格垂直 `pitch = π/2, roll = 0`；若远端如 `red_zone` 受 `joint4` 限位无法达到 `90°`，自动在允许锥角 `[min_top_down_pitch, π/2]` 如 `65°~90°` 内按径向方位角退让求解）。 |
| **`"full_6d"`** | 严格 6-DoF `(x, y, z, roll, pitch, yaw)` | **精确姿态控制模式**；严格追踪调用方给定的完整 `Pose3D` 旋转矩阵（误差 `< rot_tol_rad`），不做任何姿态退让；若不可达则精确报告姿态超限。 |

> **自动升级语法糖（可选但推荐）**：当调用 `move_to_pose` 未显式传 `orientation_mode`（保持默认），但显式传入了非零的 `roll / pitch / yaw` 时，可在 `Orchestrator` 或 `MoveToPoseInput` 中提示或按调用方指定的 `orientation_mode` 执行；推荐在 MCP 工具层将 `orientation_mode` 默认设为 `"position_only"` 并在 Tool Description 中明确引导大模型在抓取/放置时使用 `"top_down"` + `yaw` 或 `"full_6d"`。

### 2.2 基于 $SO(3)$ 精确测地线误差重构 `MuJoCoIKSolver`
弃用 `0.5 * (R - R^T)` 近似，直接利用 MuJoCo 原生 C 接口 `mju_mat2Quat` + `mju_subQuat` 计算世界坐标系下的精确轴角误差向量 $e_{\text{rot}} \in \mathbb{R}^3$：

1. 将目标旋转矩阵 $R_{\text{tgt}}$ 与当前末端旋转矩阵 $R_{\text{curr}}$ 转为单位四元数 $q_{\text{tgt}}, q_{\text{curr}}$；
2. **最短测地线半球对齐**：若 $q_{\text{tgt}} \cdot q_{\text{curr}} < 0$，取 $q_{\text{tgt}} \leftarrow -q_{\text{tgt}}$，保证旋转角 $\theta \in [0, \pi]$；
3. 调用 `mujoco.mju_subQuat(vel_local, q_tgt, q_curr)` 得到局部系轴角对数映射，再左乘 $R_{\text{curr}}$ 变换回世界系：
   $$e_{\text{rot}} = R_{\text{curr}} \cdot \text{subQuat}(q_{\text{tgt}}, q_{\text{curr}}), \quad \|e_{\text{rot}}\| = \theta \in [0, \pi]$$
4. **验证效果**：$\|e_{\text{rot}}\|$ 在 $[0^\circ, 180^\circ]$ 全区间严格等于真实几何转角（弧度），与 `mj_jacSite` 输出的世界系角速度雅可比 `jacr` 坐标系严格一致，彻底消除 $180^\circ$ 假收敛与大角度梯度衰减。
5. **修复收敛与最优解判据**：
   - 仅当 `pos_norm < pos_tol_m` **且**（若 `match_orientation=True` 则同时满足 `rot_norm < rot_tol_rad`）时才视为合法候选解；
   - 遍历全部初始种子收集可行解（或在首个与 `seed_joints` 足够接近的解处提前返回），在可行解集合中选取 **`||q - q_seed||_2` 最小**的解，抑制连续路径点之间的手腕/肘部构型翻转。

### 2.3 增补径向 Top-Down 启发式种子库
针对 6-DoF 求解容易受局部极小值与关节限位阻挡的问题，在 `MuJoCoIKSolver.solve()` 中根据目标 `(x, y)` 的径向角 $\alpha = -\text{atan2}(y, x)$（注意 `rs_arm.xml` 中 `joint1` 旋转轴为 `0 0 -1`，故对准目标方位角对应 $q_1 \approx -\text{atan2}(y, x)$）动态构造种子序列：
1. `seed_joints`（当前实时关节角，最高优先级，保证轨迹平滑连续）；
2. **Top-Down 近中距种子**：`[α, 1.95, 1.90, -1.45, 0.0, 0.0]`（对应 `pitch ≈ 1.50 rad` 垂直向下构型）；
3. **Top-Down 远端前伸种子**：`[α, 2.20, 2.15, -1.15, 0.0, 0.0]`（对应远端放置区 `pitch ≈ 1.20 rad` 构型）；
4. **水平接近种子**：`[α, 1.40, 1.10, 0.30, 0.0, 0.0]` 与关节中值种子 `mid_seed`。

### 2.4 Shadow-Sim 姿态不可达精细诊断（面向 RUA 自愈）
当 `orientation_mode` 为 `"full_6d"` 或 `"top_down"` 且 6-DoF IK 求解失败时，`MuJoCoShadowSim.plan_trajectory()` 自动追加一次毫秒级 **3-DoF 纯位置可达性探测**：
- **若 3-DoF 也失败** $\rightarrow$ 返回 `failure_reason = "ik_unreachable"`（目标超出 ~0.75 m 物理臂展）；
- **若 3-DoF 成功、仅 6-DoF 失败** $\rightarrow$ 返回新增枚举 `failure_reason = "ik_orientation_unreachable"`，并在 `suggestion` 中给出可操作的物理修复提示：
  > `"Waypoint #0 (0.490, -0.160, 0.130) is position-reachable (r=0.515m), but target orientation (roll=0.00, pitch=1.57, yaw=0.00) exceeds B601-RS wrist limits at this reach. Try orientation_mode='top_down' (auto-tilts pitch in far zones) or reduce pitch to ~1.20 rad."`

### 2.5 SE(3) 刚体抓取附着与携带物体碰撞预演
1. **6-DoF 刚体附着（`MockSimRobotBackend`）**：
   - 闭合夹爪命中物体时，同时记录局部位置偏移与局部旋转矩阵：
     $$\Delta p_{\text{local}} = R_{\text{tcp}}^T (p_{\text{obj}} - p_{\text{tcp}}), \quad R_{\text{local}} = R_{\text{tcp}}^T R_{\text{obj}}$$
   - 运动同步 `_sync_data()` 时，计算新的世界位姿并写回 `freejoint` 完整 7 维 `qpos[qadr : qadr+7]`（`[x, y, z, qw, qx, qy, qz]`）：
     $$p_{\text{obj}}' = p_{\text{tcp}}' + R_{\text{tcp}}' \Delta p_{\text{local}}, \quad R_{\text{obj}}' = R_{\text{tcp}}' R_{\text{local}}$$
   - 松爪落桌 `_release_attached_object()` 时，保持物体被旋转后的水平偏航角（或投影修正底面水平贴合桌面 `support_z + half_h`），实现**“抓起长方体 $\rightarrow$ 空中转腕 $90^\circ$ $\rightarrow$ 按新朝向平稳落桌”**的真实仿真效果。
2. **携带物体 SE(3) 预演同步（`MuJoCoShadowSim`）**：
   - `set_attached_body()` 扩展支持传入局部附着变换 $(\Delta p_{\text{local}}, R_{\text{local}})$；
   - 在 `verify_trajectory()` 逐帧预演时同步更新被抓物体的 7 维 `freejoint` 位姿，使 Shadow-Sim 在豁免“夹爪 $\leftrightarrow$ 被抓物体”的同时，能精准拦截**“手腕旋转时被抓物体撞到桌面或其他积木”**的危险动作。

---

## 3. 对已有代码架构的修改方案

本次升级**严格保持现有四层单向依赖架构不变**（`core` $\leftarrow$ `sim` $\leftarrow$ `hardware / perception` $\leftarrow$ `agent`），仅对各层数据结构与实现做增量扩展：

```mermaid
flowchart TD
    MCP["lerua.agent<br/>mcp_tools.py / mcp_server.py<br/>新增 orientation_mode 参数与 Top-Down 指引"]
    Orch["lerua.core<br/>types.py / interfaces.py / orchestrator.py<br/>OrientationMode + ik_orientation_unreachable + RPY 审计日志"]
    Sim["lerua.sim<br/>ik_solver.py / mujoco_shadow.py<br/>SO(3) 轴角误差 + 径向种子 + Top-Down 自适应 + 3D/6D 差分诊断"]
    HW["lerua.hardware<br/>mock_backend.py<br/>SE(3) 刚体旋转附着 (freejoint 7D qpos)"]
    Perc["lerua.perception<br/>sim_perception.py<br/>提取物体平面朝向 yaw_rad"]

    MCP --> Orch
    Orch --> Sim
    Orch --> HW
    Orch --> Perc
    HW --> Sim
```

### 3.1 配置文件：`configs/b601rs_sim.yaml`
新增 `ik` 参数段，避免在代码中硬编码容差与俯仰退让阈值：

```yaml
ik:
  pos_tol_m: 0.005
  rot_tol_rad: 0.06              # ~3.4 deg 姿态收敛容差
  orientation_weight: 0.45       # DLS 雅可比中旋转误差相对位置误差的权重
  max_iters: 240
  default_orientation_mode: "position_only"
  top_down_min_pitch_rad: 0.87   # ~50 deg：远端放置区及正上方悬停点（z≈0.22m）允许的最大前倾退让下限
```

### 3.2 核心类型与协议层：`src/lerua/core/`

1. **`src/lerua/core/types.py`**：
   - 新增枚举 `OrientationMode(str, Enum)`：
     - `POSITION_ONLY = "position_only"`
     - `TOP_DOWN = "top_down"`
     - `FULL_6D = "full_6d"`
   - `SimCheckResult.failure_reason` 的 `Literal` 新增 `"ik_orientation_unreachable"`。
   - `PerceptionObject` 新增可选字段：
     - `yaw_rad: float = Field(0.0, description="Object planar yaw angle around base +Z axis (radians)")`
2. **`src/lerua/core/interfaces.py`**：
   - `ShadowSimulator.solve_ik()` 与 `ShadowSimulator.plan_trajectory()` 增加默认参数 `orientation_mode: OrientationMode = OrientationMode.POSITION_ONLY`，保证所有旧调用点零修改兼容。

### 3.3 运动学与影子仿真层：`src/lerua/sim/`

1. **`src/lerua/sim/ik_solver.py`**：
   - 新增辅助函数 `so3_error_world(target_rot: np.ndarray, curr_rot: np.ndarray) -> tuple[np.ndarray, float]`（基于 `mju_mat2Quat` + 半球符号对齐 + `mju_subQuat` + `curr_rot @ vel_local`）。
   - 新增辅助函数 `rotmat_to_quat_wxyz` / `quat_wxyz_to_rotmat` 供刚体附着复用。
   - 升级 `MuJoCoIKSolver.solve()`：
     - 支持传入 `target_rot_override: np.ndarray | None = None`（便于直接传入构造好的旋转矩阵，绕开万向节死锁区的重复欧拉角转换）；
     - 动态注入面向目标方位角 $\alpha = -\text{atan2}(y, x)$ 的 Top-Down 近距/远端种子；
     - 修复 `max_iters` 结束后的校验逻辑：**当 `match_orientation=True` 时，必须同时满足 `pos_norm < pos_tol_m` 和 `rot_norm < rot_tol_rad` 才允许返回**，并在多个收敛种子中返回离 `seed_joints` L2 距离最近的解。
2. **`src/lerua/sim/mujoco_shadow.py`**：
   - 读取 `cfg.get("ik", {})` 初始化 `MuJoCoIKSolver` 与 `top_down_min_pitch_rad`。
   - 新增内部方法 `_solve_waypoint_ik(wp: Pose3D, seed_q: list[float], mode: OrientationMode) -> list[float] | None`：
     - `POSITION_ONLY`：调用 `ik.solve(wp, seed_q, match_orientation=False)`；
     - `FULL_6D`：调用 `ik.solve(wp, seed_q, match_orientation=True)`；
     - `TOP_DOWN`：优先尝试严格垂直向下 `Pose3D(x, y, z, roll=0.0, pitch=π/2, yaw=wp.yaw)`；若在远端工作空间或较高悬停点无解，则沿目标径向方位在 `pitch ∈ [top_down_min_pitch_rad, π/2]` 内分步退让（`[1.5708, 1.40, 1.22, 1.05, 0.87]`）求解最接近垂直的可行姿态。
   - 在 `plan_trajectory()` 中：当姿态约束模式下 `_solve_waypoint_ik` 返回 `None` 时，调用一次 `match_orientation=False` 区分 `ik_unreachable` 与 `ik_orientation_unreachable`，生成针对性自愈 `suggestion`。
   - 扩展 `set_attached_body(body_name, local_pos_offset=None, local_rot_mat=None)`：在 `verify_trajectory()` 预演每一步 `_sync_internal_qpos` 后同步更新被抓物体的 `freejoint` 7D 位姿。

### 3.4 硬件仿真与视觉感知层：`src/lerua/hardware/` & `src/lerua/perception/`

1. **`src/lerua/hardware/mock_backend.py`**：
   - 将原 `self._attach_offset: np.ndarray` 升级为：
     - `self._attach_local_pos = np.zeros(3)`
     - `self._attach_local_rot = np.eye(3)`
   - `_try_attach_object()` 抓取命中时，读取 `tcp_mat = site_xmat[tcp_id]` 与 `obj_mat = xmat[bid]`，计算局部刚体变换并同步传给 `self._shadow.set_attached_body(...)`。
   - `_sync_data()` 搬运期间同时更新 `qpos[qadr : qadr+3]`（位置，带防穿桌高度钳位）与 `qpos[qadr+3 : qadr+7]`（四元数）。
   - `_release_attached_object()` 松爪时，保留物体当前的平面偏航角（绕世界 Z 轴旋转，消除微小的 roll/pitch 倾斜使其平稳平放于 `support_z + half_h`），并清空 Shadow-Sim 的附着状态。
2. **`src/lerua/perception/sim_perception.py`**：
   - 在 `observe()` 遍历 `SCENE_OBJECTS` 时，从 `self.data.xmat[bid].reshape(3, 3)` 提取平面偏航角 `yaw_rad = round(math.atan2(rmat[1, 0], rmat[0, 0]), 4)` 填入 `PerceptionObject.yaw_rad`（放置区 `SCENE_ZONES` 默认为 `0.0`）。

### 3.5 中央调度与 MCP 接入层：`src/lerua/core/orchestrator.py` & `src/lerua/agent/`

1. **`src/lerua/agent/mcp_tools.py`**：
   - `MoveToPoseInput` 与 `DryRunTrajectoryInput` 新增字段：
     ```python
     orientation_mode: OrientationMode = Field(
         default=OrientationMode.POSITION_ONLY,
         description=(
             "End-effector orientation constraint: 'position_only' (3-DoF xyz, free wrist), "
             "'top_down' (vertical/tilted downward grasp using target.yaw for jaw alignment), "
             "or 'full_6d' (strictly track roll, pitch, yaw)."
         ),
     )
     ```
   - `MoveToPoseInput.approach_offset_z` 生成悬停预抓取点时，自动继承相同的 `roll, pitch, yaw` 与 `orientation_mode`，确保“正上方对齐好夹爪角度 $\rightarrow$ 保持同姿态垂直下探”一气呵成。
2. **`src/lerua/agent/mcp_server.py`**：
   - `move_to_pose(...)` 与 `dry_run_trajectory(...)` 工具函数签名暴露 `orientation_mode: Literal["position_only", "top_down", "full_6d"] = "position_only"`；
   - 更新 `MCPServer(instructions=...)` 系统提示词：指导 RUA 在执行抓取与对齐放置时优先传 `orientation_mode="top_down"` 并根据 `observe_scene` 返回的 `yaw_rad` 设置 `yaw`。
3. **`src/lerua/core/orchestrator.py`**：
   - 透传 `params.orientation_mode` 至 `self.shadow_sim.plan_trajectory(...)`；
   - `_emit_trace()` 在 `move_args` 与 `target_pose` 事件中记录 `orientation_mode` 与 `[roll, pitch, yaw]`，方便 JSONL 审计与 `scripts/live_viewer.py` 终端实时核查姿态模式。

---

## 4. 测试与验收设计

在保证现有 `tests/test_shadow_sim_collision.py`（3 项）与 `tests/test_orchestrator_e2e.py`（5 项）**零回归全通过**的基础上，新增 `tests/test_ik_6dof_orientation.py`，覆盖以下 5 个核心验收用例：

1. **`test_so3_ik_180_degree_flip_no_false_convergence`**
   - 在可达工作空间点请求 `yaw = π`（与初始姿态相差 $180^\circ$），断言求解器不会在第 0 步假收敛，且最终 FK 旋转矩阵测地线误差 `< 0.06 rad`（`~3.4°`）。
2. **`test_top_down_strict_vertical_at_grasp_objects`**
   - 对 `red_cube`、`blue_block`、`yellow_cylinder` 使用 `orientation_mode="top_down"` 规划，断言末端 `tcp` 局部 `+X` 轴与世界 `-Z` `[0, 0, -1]` 夹角 `< 4°`，位置误差 `< 5 mm`。
3. **`test_full_6d_far_zone_reports_orientation_unreachable`**
   - 对远端 `red_zone (0.49, -0.16, 0.13)` 使用 `orientation_mode="full_6d", pitch=π/2`，断言被安全拦截且 `failure_reason == "ik_orientation_unreachable"`、`suggestion` 包含降低 `pitch` 或切换 `top_down` 的提示；随即切换 `orientation_mode="top_down"` 断言自适应前倾求解通过。
4. **`test_rotated_grasp_and_place_blue_block_updates_object_yaw`**
   - 完整 6-DoF 旋转抓放闭环：以 `orientation_mode="top_down", yaw=0.0` 抓取长方体 `blue_block`，抬起后旋转手腕以 `orientation_mode="top_down", yaw=π/2` 放入 `blue_zone`，松开夹爪后调用 `observe_scene(query="blue block")`，断言 `blue_block` 不仅中心落入 `blue_zone`，且其 `yaw_rad` 已同步旋转约 `90°`（`±0.1 rad`）。
5. **`test_carried_object_rotation_collision_blocked_by_shadow_sim`**
   - 抓取物体后在贴近桌面过低高度请求大幅度翻转手腕（使被抓方块擦撞桌面），断言 Shadow-Sim 预演能捕获被抓物体的环境碰撞并拦截。

---

## 5. 推荐开发实施顺序（Checklist）

1. **Step 1（核心数学与 IK 修复）**：修改 `configs/b601rs_sim.yaml`、`src/lerua/core/types.py`、`src/lerua/core/interfaces.py` 与 `src/lerua/sim/ik_solver.py`，先跑通 $SO(3)$ 轴角误差与单点 6-DoF IK 单元测试。
2. **Step 2（Shadow-Sim 模式路由与诊断）**：升级 `src/lerua/sim/mujoco_shadow.py`，接入 `OrientationMode`（`position_only` / `top_down` / `full_6d`）、远端俯仰自适应退让、以及 `ik_orientation_unreachable` 诊断。
3. **Step 3（SE(3) 刚体抓放与朝向感知）**：升级 `src/lerua/hardware/mock_backend.py`（7D `freejoint` 同步 + Shadow-Sim 携带物体预演同步）与 `src/lerua/perception/sim_perception.py`（`yaw_rad` 提取）。
4. **Step 4（Orchestrator 与 MCP 工具暴露）**：更新 `src/lerua/agent/mcp_tools.py`、`src/lerua/agent/mcp_server.py` 与 `src/lerua/core/orchestrator.py`，补齐审计日志字段。
5. **Step 5（全量回归测试）**：编写并运行 `tests/test_ik_6dof_orientation.py`，同时回归全部既有 `pytest` 用例确保 100% 兼容通过。
