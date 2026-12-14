"""MuJoCo simulation perception pipeline (RGB rendering + 3D object grounding)."""

from __future__ import annotations

import struct
import time
import zlib
from pathlib import Path

import mujoco
import numpy as np

from lerua.core.types import PerceptionObject, RobotState, SceneObservation


def _save_rgb_png(rgb: np.ndarray, out_path: Path) -> None:
    """Zero-dependency PNG encoder so image saving works without Pillow/OpenCV."""
    height, width, channels = rgb.shape
    if channels != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb.shape}")

    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack("!I", len(payload)) + tag + payload + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png_bytes)


class SimPerceptionPipeline:
    """PerceptionPipeline backed by live MuJoCo scene state and offscreen camera rendering."""

    # Default manipulable bodies & target zones in official rs_grasp_scene.xml
    SCENE_OBJECTS: list[tuple[str, str, tuple[float, float, float]]] = [
        ("red_cube", "red cube", (0.045, 0.045, 0.045)),
        ("blue_block", "blue block", (0.052, 0.032, 0.038)),
        ("yellow_cylinder", "yellow cylinder", (0.040, 0.040, 0.052)),
    ]
    SCENE_ZONES: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
        ("red zone", (0.49, -0.16, 0.102), (0.08, 0.08, 0.002)),
        ("blue zone", (0.49, 0.00, 0.102), (0.08, 0.08, 0.002)),
        ("yellow zone", (0.49, 0.16, 0.102), (0.08, 0.08, 0.002)),
    ]

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_name: str = "overhead_rgb",
        artifact_dir: str | Path = "outputs/observations",
        image_size: tuple[int, int] = (480, 640),
    ) -> None:
        self.model = model
        self.data = data
        self.camera_name = camera_name
        self.artifact_dir = Path(artifact_dir)
        self.height, self.width = image_size
        self._renderer: mujoco.Renderer | None = None

    def _try_render_rgb(self) -> str | None:
        """Render camera image to PNG; returns None gracefully if headless GL is unavailable."""
        try:
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            self._renderer.update_scene(self.data, camera=self.camera_name)
            rgb = self._renderer.render()
            out_path = self.artifact_dir / f"obs_{int(time.time() * 1000)}.png"
            _save_rgb_png(rgb, out_path)
            return str(out_path.resolve())
        except Exception:
            return None

    def observe(
        self,
        robot_state: RobotState,
        query: str | None = None,
        save_artifacts: bool = True,
    ) -> SceneObservation:
        mujoco.mj_forward(self.model, self.data)
        tokens = [t.strip().lower() for t in query.split(",") if t.strip()] if query else []

        def _matches(label: str) -> bool:
            if not tokens:
                return True
            low = label.lower()
            return any(tok in low or low in tok for tok in tokens)

        objects: list[PerceptionObject] = []
        for body_name, label, size_m in self.SCENE_OBJECTS:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid >= 0 and _matches(label):
                pos = self.data.xpos[bid]
                objects.append(
                    PerceptionObject(
                        label=label,
                        confidence=1.0,
                        center_base=(
                            round(float(pos[0]), 4),
                            round(float(pos[1]), 4),
                            round(float(pos[2]), 4),
                        ),
                        bbox_size_m=size_m,
                    )
                )

        for label, center, size_m in self.SCENE_ZONES:
            if _matches(label):
                objects.append(
                    PerceptionObject(
                        label=label,
                        confidence=1.0,
                        center_base=center,
                        bbox_size_m=size_m,
                    )
                )

        rgb_path = self._try_render_rgb() if save_artifacts else None
        return SceneObservation(
            timestamp=time.time(),
            rgb_image_path=rgb_path,
            annotated_image_path=rgb_path,
            objects=objects,
            robot_state=robot_state,
        )
