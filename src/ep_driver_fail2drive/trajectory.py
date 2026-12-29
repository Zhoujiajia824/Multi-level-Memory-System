"""Source-bound trajectory packet, separate from control and driving policy.

The packet carries a planner iterate or an explicit calibration signal.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import math
from .contracts import ContractError, FrameStamp, TimeGrid, finite

STATE_TOLERANCE = 1e-8


def _rows(rows, width, name):
    try:
        result = tuple(tuple(finite(x, name) for x in row) for row in rows)
    except TypeError as exc:
        raise ContractError(f"{name} must be a rectangular numeric array") from exc
    if not result or any(len(row) != width for row in result):
        raise ContractError(f"{name} must contain nonempty rows of width {width}")
    return result


PLANNED_MODES = ("mpc_iterate", "selected_trajectory", "minimum_risk_zero_score")


@dataclass(frozen=True)
class TrajectoryPacket:
    source: FrameStamp
    grid: TimeGrid
    states: tuple
    controls: tuple
    execution_mode: str = "mpc_iterate"

    def __post_init__(self):
        if not isinstance(self.source, FrameStamp) or not isinstance(self.grid, TimeGrid):
            raise ContractError("trajectory needs a validated source stamp and time grid")
        object.__setattr__(self, "states", _rows(self.states, 4, "states"))
        object.__setattr__(self, "controls", _rows(self.controls, 2, "controls"))
        if len(self.controls) != self.grid.horizon_steps or len(self.states) != len(self.controls) + 1:
            raise ContractError("N controls require N+1 states on the explicit time grid")
        # Match the core's nonnegative-speed numerical tolerance. Retain raw
        # values for audit; this boundary does not silently clamp the result.
        if any(row[3] < -STATE_TOLERANCE for row in self.states):
            raise ContractError("this forward-only core contract does not accept negative speed")
        if self.execution_mode not in (*PLANNED_MODES, "calibration_signal"):
            raise ContractError("unknown trajectory source")

    @classmethod
    def from_core_plan(cls, plan, source, grid, *, source_state, core_step_s,
                       core_physics_substeps, acceleration_bounds_mps2, steering_abs_max_rad):
        """Bind solver configuration and frozen geometric-center state.

        Callers supply the actual solver step/substeps and physical control
        limits, not reconstructed values inferred from the output shape.
        """
        if not isinstance(source, FrameStamp) or not isinstance(grid, TimeGrid):
            raise ContractError("planning source or time grid is invalid")
        required = ("frame_id", "time", "coordinates", "valid", "states", "controls", "diagnostics", "version")
        if any(not hasattr(plan, name) for name in required):
            raise ContractError("core plan is missing required contract fields")
        if plan.version != "nine-grid-v1.0":
            raise ContractError("unexpected core data contract version")
        if not math.isclose(finite(core_step_s, "core_step_s"), grid.step_s, rel_tol=0, abs_tol=1e-12):
            raise ContractError("core sampling interval differs from the execution grid")
        # Integration resolution is independent of the observed simulator frame rate.
        if type(core_physics_substeps) is not int or core_physics_substeps < 1:
            raise ContractError("core numerical integration substeps must be a positive integer")
        if plan.frame_id != source.frame_id or not math.isclose(
                finite(plan.time, "plan.time"), source.episode_time_s, rel_tol=0, abs_tol=1e-8):
            raise ContractError("plan source differs from the frozen observation")
        if plan.coordinates != "states:world_xy_m;controls:acceleration_mps2_steering_rad":
            raise ContractError("unexpected core trajectory coordinates")
        if plan.valid is not True:
            raise ContractError("core did not produce an executable trajectory")
        if not isinstance(plan.diagnostics, Mapping):
            raise ContractError("core trajectory diagnostics must be a mapping")
        mode = plan.diagnostics.get("execution_mode", "mpc_iterate")
        if mode not in PLANNED_MODES:
            raise ContractError("unsupported trajectory source")
        if mode != "mpc_iterate":
            score = finite(plan.diagnostics.get("final_score"), "final_score")
            if (plan.diagnostics.get("planner_backend") not in ("pdm", "pdm_mpc")
                    or plan.diagnostics.get("final_source") not in (
                        "base_pdm", "semantic_pdm", "regular_mpc", "reflection_pdm", "reflection_mpc")
                    or not 0 <= score <= 1 or (score == 0) != (mode == "minimum_risk_zero_score")):
                raise ContractError("inconsistent PDM selection metadata")
        packet = cls(source, grid, plan.states, plan.controls, mode)
        observed = _rows([source_state], 4, "source_state")[0]
        initial = packet.states[0]
        difference = [initial[i] - observed[i] for i in range(4)]
        difference[2] = (difference[2] + math.pi) % (2 * math.pi) - math.pi
        if any(abs(x) > STATE_TOLERANCE for x in difference):
            raise ContractError("first planned state differs from the frozen geometric-center observation")
        lower, upper = _rows([acceleration_bounds_mps2], 2, "acceleration_bounds_mps2")[0]
        steering = finite(steering_abs_max_rad, "steering_abs_max_rad")
        if lower >= upper or not 0 < steering < math.pi / 2:
            raise ContractError("invalid physical acceleration or steering limits")
        if any(a < lower - STATE_TOLERANCE or a > upper + STATE_TOLERANCE
               or abs(delta) > steering + STATE_TOLERANCE for a, delta in packet.controls):
            raise ContractError("core control exceeds the frozen physical limits")
        return packet

    def control_at(self, current):
        if (not isinstance(current, FrameStamp) or current.episode_id != self.source.episode_id
                or current.episode_start_elapsed_s != self.source.episode_start_elapsed_s):
            raise ContractError("execution belongs to another episode or world origin")
        return self.controls[self.grid.control_index(self.source, current.world_frame, current.world_elapsed_s)]

    @property
    def state_times_s(self):
        return tuple(self.source.episode_time_s + k * self.grid.step_s for k in range(len(self.states)))
