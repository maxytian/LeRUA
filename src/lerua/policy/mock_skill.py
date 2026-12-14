"""Placeholder System-1 PolicyRunner stub for testing System-2 -> System-1 skill handoff.

On the 5090 Linux rig, replace this with a real LeRobot PolicyRunner wrapping
ACT / Diffusion Policy / SmolVLA checkpoints.
"""

from __future__ import annotations

from lerua.core.types import SkillExecutionResult


class MockSkillRunner:
    """Simulated PolicyRunner implementing the `PolicyRunner` protocol."""

    def __init__(self, skills: list[str] | None = None) -> None:
        self._skills = skills or ["act_grasp_cube", "smolvla_pick_place"]

    def list_skills(self) -> list[str]:
        return list(self._skills)

    def run_skill(
        self,
        skill_name: str,
        instruction: str,
        timeout_sec: float = 15.0,
    ) -> SkillExecutionResult:
        _ = timeout_sec
        if skill_name not in self._skills:
            return SkillExecutionResult(
                skill_name=skill_name,
                success=False,
                steps_executed=0,
                duration_sec=0.0,
                termination_reason="error",
                message=f"Unknown skill '{skill_name}'. Available skills: {self._skills}",
            )
        return SkillExecutionResult(
            skill_name=skill_name,
            success=True,
            steps_executed=30,
            duration_sec=0.6,
            termination_reason="completed",
            message=(
                f"[MockSkillRunner] Simulated 30-step execution of '{skill_name}' "
                f"with instruction='{instruction}'."
            ),
        )
