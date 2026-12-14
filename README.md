# LeRUA — LeRobot-Use Agent with Shadow-Sim Safety & Data Flywheel

**LeRUA** bridges **Robot-Use Agents (RUA)** (coding/reasoning agents via MCP & CLI) with **Hugging Face LeRobot** low-cost hardware (e.g., B601RS / SO-101 leader-follower arms + RGB-D cameras).

## Core Highlights

1. **Shadow-Sim Safety Guardrail (Digital Twin Dry-Run)**
   - Every agent-generated trajectory or motion script is first dry-run in a synchronized **MuJoCo / Isaac Lab** digital twin before touching physical servos.
   - Detects self-collision, table/obstacle collision, joint limits, and workspace boundary violations.
   - Returns structured physical error diagnostics so the RUA can automatically self-correct its code/waypoints.
2. **System 2 (RUA) $\leftrightarrow$ System 1 (LeRobot Policy) Orchestration**
   - RUA handles long-horizon task planning, 3D visual grounding, and failure recovery.
   - Trained LeRobot policies (ACT / Diffusion Policy / SmolVLA) are exposed as fast (30–50 Hz) callable tools.
3. **Auto Data Flywheel (`LeRobotDataset` Recording)**
   - Verified RUA rollouts and teleop corrections are automatically recorded into standard `LeRobotDataset` episodes for distilling fast local policies on a single GPU.
4. **Dual-Machine Friendly**
   - **Windows / Dev Rig (Sim-Only Mode)**: Develop & regression-test Shadow-Sim, IK, and RUA tool logic in MuJoCo without physical hardware.
   - **Linux / Hardware Rig (Full Stack)**: Plug in B601RS + RGB-D camera + RTX 5090 for real-world closed-loop control and policy distillation.

## Architecture & Interface Spec

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete repository layout, Shadow-Sim verification closed-loop sequence diagram, Python core interfaces, and MCP/RUA Tool definitions.

## Quickstart (Planned)

```bash
# Install with simulation + MCP extras (works on Windows & Linux)
uv sync --extra sim --extra mcp

# Run Shadow-Sim + MCP server in sim-only mode
uv run lerua-mcp --config configs/b601rs_sim.yaml
```
