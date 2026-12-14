# ISSUE-001：夹爪闭合夹住目标物体后，抬起阶段被 Shadow-Sim 误拦为环境碰撞

- **发现时间**：2026-12-13（MVP v0.2 首次完整 Pick-and-Place 联调测试）
- **涉及模块**：`src/lerua/sim/mujoco_shadow.py`、`src/lerua/hardware/mock_backend.py`、`scripts/live_viewer.py`
- **触发指令**：
  > “把机械臂安全移动到红色方块上方 8cm 处，然后张开夹爪，然后下降到红色方块处，闭合夹爪，抓住红色方块，将红色方块移动到红色方框中去，再松开夹爪，上升到红色方块上方 8cm 处，然后回到原位”

---

## 1. 现象（Symptoms）

1. **前 3 步全部正常执行**：
   - 机械臂安全悬停至红方块上方 8 cm `(0.238, -0.298, 0.225)`（Shadow-Sim `9.55 ms` 通过）；
   - 夹爪全开（`1.0`）垂直下探至红方块位置 `(0.240, -0.300, 0.124)`（Shadow-Sim `2.43 ms` 通过，双指跨在方块两侧零碰撞）；
   - 夹爪平滑闭合至 `width_ratio = 0.35`，左右指尖对称夹住红方块两侧。
2. **第 4 步尝试向上抬起时失败**：
   - 调用 `move_to_pose(x=0.24, y=-0.30, z=0.24)` 被 **Shadow-Sim 在 `t = 0.00s`（第 0 步）立刻硬拦截**，机械臂无法抬起；
   - 此外，即使绕过拦截，当前 `MockSimRobotBackend` 未对被抓物体做附着/物理同步，且 UDP 推流仅发送机械臂关节角，未同步桌面物体 6-DoF 位姿，`live_viewer.py` 中红方块不会随夹爪移动。

---

## 2. 原始报错 Log

```json
{
  "success": false,
  "sim_check": {
    "passed": false,
    "failure_reason": "env_collision",
    "min_clearance_m": 0.0,
    "collisions": [
      {
        "step_index": 0,
        "time_sec": 0.0,
        "geom_a": "red_cube_geom",
        "geom_b": "gripper_left_front_collision",
        "penetration_m": 0.00803,
        "contact_point": [0.2215, -0.3097, 0.1262]
      },
      {
        "step_index": 0,
        "time_sec": 0.0,
        "geom_a": "red_cube_geom",
        "geom_b": "gripper_left_front_collision",
        "penetration_m": 0.00791,
        "contact_point": [0.2215, -0.3093, 0.1276]
      },
      {
        "step_index": 0,
        "time_sec": 0.0,
        "geom_a": "red_cube_geom",
        "geom_b": "gripper_right_front_collision",
        "penetration_m": 0.01336,
        "contact_point": [0.2547, -0.2842, 0.1227]
      }
    ],
    "violated_joints": [],
    "suggestion": "Detected env_collision at t=0.00s between 'red_cube_geom' and 'gripper_left_front_collision' (penetration=8.0mm). Insert an intermediate clearance waypoint to avoid obstacle.",
    "sim_duration_ms": 0.75
  },
  "executed_on_hardware": false,
  "message": "Blocked by Shadow-Sim (env_collision): Detected env_collision at t=0.00s between 'red_cube_geom' and 'gripper_left_front_collision' (penetration=8.0mm). Insert an intermediate clearance waypoint to avoid obstacle."
}
```

---

## 3. 根因分析（Root Cause）

这是机器人运动规划（如 MoveIt 2 / OMPL / Isaac）中极其经典的 **动态接触状态管理问题**，具体由两个原因叠加导致：

1. **Shadow-Sim 缺少动态 ACM（Allowed Collision Matrix，允许碰撞矩阵）**：
   - 从 Log 中的接触点可以看到，夹爪左指 `(0.2215, -0.3097)` 与右指 `(0.2547, -0.2842)` 非常对称地夹在了红方块中心 `(0.24, -0.30)` 两侧，说明抓取姿态本身是正确的。
   - 但 `MuJoCoShadowSim._inspect_robot_collisions()` 将场景中除地面基座外的**所有非机器人几何体都无条件视为禁止碰撞障碍物**。一旦夹爪闭合夹住目标物体，轨迹起点 `step_index=0` 就已存在“指尖 $\leftrightarrow$ 被抓物体”的接触穿透（8–13 mm），因此任何后续移动都会在 `t = 0.00s` 被误判为 `env_collision` 拦截。
2. **仿真后端与 3D 观察窗缺少被抓物体的跟随与全状态同步**：
   - `MockSimRobotBackend` 采用运动学步进（`mj_forward`），夹爪闭合时没有把被夹物体附着（Attach）到末端 `tcp`，也没有把物体的新坐标同步回 `Shadow-Sim` 和 `live_viewer.py` 的 UDP 数据包中。

---

## 4. 解决方向（对应 MVP v0.2.1）

详见 [MVP_V0.2.1_NOTES.md](../architecture/MVP_V0.2.1_NOTES.md)：
1. 在 `MuJoCoShadowSim` 中引入动态 ACM（`set_attached_body`）与世界状态同步（`sync_world_qpos`），豁免“夹爪连杆 $\leftrightarrow$ 当前被抓物体”的接触，同时继续严格拦截撞桌面/撞其他障碍物。
2. 在 `MockSimRobotBackend` 中实现抓取检测、末端附着跟随与松爪落桌逻辑，并将完整 `qpos`（含机械臂 + 桌面物体 6D 位姿）通过 UDP 推流至 `live_viewer.py`。
