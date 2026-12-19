"""Dynamic MuJoCo MJCF scene inspection helpers (eliminates hardcoded scene object/zone lists)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np


@dataclass(frozen=True)
class SceneObjectSpec:
    """Dynamically discovered movable freejoint body in a MuJoCo scene."""

    body_id: int
    body_name: str
    label: str
    qpos_adr: int
    half_extents_m: tuple[float, float, float]
    bbox_size_m: tuple[float, float, float]
    half_height_m: float


@dataclass(frozen=True)
class SceneZoneSpec:
    """Dynamically discovered visual placement zone in a MuJoCo scene."""

    label: str
    center_base: tuple[float, float, float]
    bbox_size_m: tuple[float, float, float]


def geom_local_half_extents(model: mujoco.MjModel, gid: int) -> np.ndarray:
    """Return conservative local axis-aligned half-extents (hx, hy, hz) for a MuJoCo geom."""
    gtype = int(model.geom_type[gid])
    size = model.geom_size[gid]
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        return np.array([float(size[0]), float(size[1]), float(size[2])], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        r, hh = float(size[0]), float(size[1])
        return np.array([r, r, hh], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(size[0])
        return np.array([r, r, r], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        r, hh = float(size[0]), float(size[1])
        return np.array([r, r, hh + r], dtype=np.float64)
    rb = float(model.geom_rbound[gid])
    return np.array([rb, rb, rb], dtype=np.float64)


def body_collision_geoms(model: mujoco.MjModel, body_id: int) -> list[int]:
    """Return all active collision geom IDs attached to `body_id`."""
    geoms: list[int] = []
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != body_id:
            continue
        if model.geom_contype[gid] == 0 and model.geom_conaffinity[gid] == 0:
            continue
        geoms.append(gid)
    return geoms


def extract_body_half_extents(model: mujoco.MjModel, body_id: int) -> tuple[float, float, float]:
    """Compute local bounding half-extents (hx, hy, hz) from a body's collision geoms."""
    gids = body_collision_geoms(model, body_id)
    if not gids:
        return (0.025, 0.025, 0.025)
    max_h = np.max([geom_local_half_extents(model, g) for g in gids], axis=0)
    return (round(float(max_h[0]), 5), round(float(max_h[1]), 5), round(float(max_h[2]), 5))


def extract_table_bounds(
    model: mujoco.MjModel,
    table_geom_name: str = "task_table_geom",
    default_top_z: float = 0.10,
) -> tuple[float, tuple[float, float, float, float] | None]:
    """Extract tabletop surface height and XY footprint from MJCF table geom if present."""
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, table_geom_name)
    if gid < 0:
        return default_top_z, None
    bid = int(model.geom_bodyid[gid])
    pos = model.body_pos[bid] + model.geom_pos[gid]
    size = model.geom_size[gid]
    top_z = float(pos[2] + size[2])
    xy_bounds = (
        float(pos[0] - size[0]),
        float(pos[0] + size[0]),
        float(pos[1] - size[1]),
        float(pos[1] + size[1]),
    )
    return top_z, xy_bounds


def discover_freejoint_objects(
    model: mujoco.MjModel,
    scene_cfg: dict[str, Any] | None = None,
) -> list[SceneObjectSpec]:
    """Dynamically discover all movable `<freejoint>` bodies in a MuJoCo scene."""
    cfg = scene_cfg or {}
    label_overrides: dict[str, str] = cfg.get("object_labels", {})
    ignored: set[str] = set(cfg.get("ignore_bodies", []))

    objects: list[SceneObjectSpec] = []
    for bid in range(1, model.nbody):
        if model.body_jntnum[bid] <= 0:
            continue
        jid = int(model.body_jntadr[bid])
        if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if not body_name or body_name in ignored:
            continue
        qadr = int(model.jnt_qposadr[jid])
        half_ext = extract_body_half_extents(model, bid)
        bbox = (
            round(half_ext[0] * 2.0, 5),
            round(half_ext[1] * 2.0, 5),
            round(half_ext[2] * 2.0, 5),
        )
        label = label_overrides.get(body_name, body_name.replace("_", " "))
        objects.append(
            SceneObjectSpec(
                body_id=bid,
                body_name=body_name,
                label=label,
                qpos_adr=qadr,
                half_extents_m=half_ext,
                bbox_size_m=bbox,
                half_height_m=half_ext[2],
            )
        )
    return objects


def discover_placement_zones(
    model: mujoco.MjModel,
    data: mujoco.MjData | None = None,
    scene_cfg: dict[str, Any] | None = None,
) -> list[SceneZoneSpec]:
    """Dynamically discover placement zones from MJCF `*_zone_{n,s,e,w}` / `*_zone` geoms."""
    work_data = data if data is not None else mujoco.MjData(model)
    mujoco.mj_kinematics(model, work_data)

    grouped_borders: dict[str, list[int]] = {}
    single_zones: list[tuple[str, int]] = []
    suffixes = ("_zone_n", "_zone_s", "_zone_e", "_zone_w")

    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        matched_border = False
        for suffix in suffixes:
            if name.endswith(suffix):
                prefix = name[: -len(suffix)]
                grouped_borders.setdefault(prefix, []).append(gid)
                matched_border = True
                break
        if not matched_border and name.endswith("_zone"):
            prefix = name[: -len("_zone")]
            single_zones.append((prefix, gid))

    zones: list[SceneZoneSpec] = []
    seen_labels: set[str] = set()

    for prefix, gids in grouped_borders.items():
        pts = np.array([work_data.geom_xpos[g] for g in gids], dtype=np.float64)
        center = pts.mean(axis=0)
        span = pts.max(axis=0) - pts.min(axis=0)
        z_thick = max(0.002, max(float(model.geom_size[g][2]) * 2.0 for g in gids))
        label = f"{prefix.replace('_', ' ')} zone"
        seen_labels.add(label)
        zones.append(
            SceneZoneSpec(
                label=label,
                center_base=(
                    round(float(center[0]), 4),
                    round(float(center[1]), 4),
                    round(float(center[2]), 4),
                ),
                bbox_size_m=(
                    round(float(span[0]), 4),
                    round(float(span[1]), 4),
                    round(z_thick, 4),
                ),
            )
        )

    for prefix, gid in single_zones:
        label = f"{prefix.replace('_', ' ')} zone"
        if label in seen_labels:
            continue
        seen_labels.add(label)
        pos = work_data.geom_xpos[gid]
        half = geom_local_half_extents(model, gid)
        zones.append(
            SceneZoneSpec(
                label=label,
                center_base=(
                    round(float(pos[0]), 4),
                    round(float(pos[1]), 4),
                    round(float(pos[2]), 4),
                ),
                bbox_size_m=(
                    round(float(half[0] * 2.0), 4),
                    round(float(half[1] * 2.0), 4),
                    round(max(0.002, float(half[2] * 2.0)), 4),
                ),
            )
        )

    # Merge optional explicit YAML zone overrides/additions
    cfg = scene_cfg or {}
    for entry in cfg.get("zones", []):
        label = str(entry["label"])
        center = tuple(float(v) for v in entry["center_base"])
        bbox = tuple(float(v) for v in entry.get("bbox_size_m", (0.08, 0.08, 0.002)))
        zones = [z for z in zones if z.label != label]
        zones.append(
            SceneZoneSpec(
                label=label,
                center_base=(center[0], center[1], center[2]),
                bbox_size_m=(bbox[0], bbox[1], bbox[2]),
            )
        )

    return zones
