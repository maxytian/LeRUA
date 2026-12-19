"""Runtime composition root assembling concrete backends, simulators, and pipelines.

Keeping concrete assembly here prevents `lerua.core` from importing heavy simulation,
hardware, perception, or agent packages at module import time.
"""

from __future__ import annotations

from pathlib import Path

from lerua.core.orchestrator import LeRUAOrchestrator
from lerua.hardware.mock_backend import MockSimRobotBackend
from lerua.perception.sim_perception import SimPerceptionPipeline
from lerua.policy.mock_skill import MockSkillRunner
from lerua.sim.mujoco_shadow import MuJoCoShadowSim


def build_sim_orchestrator(
    config_path: str | Path,
    artifact_dir: str | Path | None = None,
    enable_viewer: bool = False,
    log_dir: str | Path | None = None,
) -> LeRUAOrchestrator:
    """Assemble a full-stack Sim-Only LeRUAOrchestrator from a YAML config."""
    cfg_path = Path(config_path).resolve()
    repo_root = cfg_path.parent.parent
    out_dir = Path(artifact_dir) if artifact_dir else (repo_root / "outputs" / "observations")
    trace_dir = Path(log_dir) if log_dir else (repo_root / "outputs" / "logs")

    shadow = MuJoCoShadowSim(cfg_path)
    scene_cfg = shadow.cfg.get("scene", {})
    backend = MockSimRobotBackend(shadow, enable_viewer=enable_viewer, scene_cfg=scene_cfg)
    cam_name = shadow.cfg.get("cameras", {}).get("overhead", "overhead_rgb")
    perception = SimPerceptionPipeline(
        model=shadow.model,
        data=backend.mj_data,
        camera_name=cam_name,
        artifact_dir=out_dir,
        scene_cfg=scene_cfg,
    )
    return LeRUAOrchestrator(
        shadow_sim=shadow,
        backend=backend,
        perception=perception,
        policy_runner=MockSkillRunner(),
        log_dir=trace_dir,
    )
