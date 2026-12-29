"""Measured route projection with explicit residual and continuity validity.

The official route is immutable.  This module neither declares official task
completion nor chooses an alternative driving path.  Invalid observations do
not advance the last accepted station, including collinear endpoint overruns.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np

from .contracts import ContractError, FrameStamp, finite, positive


def route_points(value):
    try:
        points = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ContractError("route must contain finite XY points") from exc
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ContractError("route must contain at least two finite XY points")
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-7]
    points = points[keep].copy()
    if len(points) < 2:
        raise ContractError("route has zero length")
    points.setflags(write=False)
    return points, keep


def _point(value):
    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ContractError("projection point must be finite XY") from exc
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ContractError("projection point must be finite XY")
    return point


def _angle(value):
    return (value + np.pi) % (2*np.pi) - np.pi


@dataclass(frozen=True)
class RouteProjection:
    valid: bool
    reason: str
    s_m: float
    lateral_m: float
    heading_rad: float
    residual_m: float
    segment_index: int
    segment_fraction: float
    projected_xy_m: tuple
    before_start_m: float
    past_end_m: float
    lane_compatible: bool | None

    def diagnostic(self):
        return asdict(self)


class RouteTracker:
    """Track a fixed public route using actual displacement, never old s alone.

    Tolerances are adapter input checks, not arrival tolerances or MPC safety
    relaxations.  The residual is the full Euclidean norm, not signed lateral d.
    """

    def __init__(self, points, lane_ids=None, *, max_residual_m=8.,
                 max_heading_error_rad=1.2, endpoint_overrun_m=2.,
                 continuity_slack_m=4., displacement_factor=2.5):
        self.points, keep = route_points(points)
        self.segments = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(self.segments, axis=1)
        self.arc = np.r_[0., np.cumsum(self.lengths)]
        self.headings = np.arctan2(self.segments[:, 1], self.segments[:, 0])
        self.max_residual_m = positive(max_residual_m, "route maximum residual")
        self.max_heading_error_rad = positive(max_heading_error_rad, "route heading tolerance")
        self.endpoint_overrun_m = positive(endpoint_overrun_m, "route endpoint overrun tolerance")
        self.continuity_slack_m = positive(continuity_slack_m, "route continuity slack")
        self.displacement_factor = positive(displacement_factor, "route displacement factor")
        if lane_ids is None:
            self.lane_ids = None
        else:
            if len(lane_ids) != len(keep) or any(not isinstance(x, str) or not x for x in lane_ids):
                raise ContractError("route lane_ids must identify every original point")
            self.lane_ids = tuple(x for x, retained in zip(lane_ids, keep) if retained)
        self.last_projection = None
        self.last_stamp = None
        self.last_position = None

    @property
    def length_m(self):
        return float(self.arc[-1])

    def project(self, position, heading=None, *, source=None, compatible_lane_ids=None,
                update=True, near_s=None, window_m=None):
        point = _point(position)
        if heading is not None:
            heading = finite(heading, "projection heading")
        if source is not None and not isinstance(source, FrameStamp):
            raise ContractError("route projection source must be a FrameStamp")
        if source is not None and self.last_stamp is not None:
            previous = self.last_stamp
            if (source.episode_id != previous.episode_id or
                    source.episode_start_elapsed_s != previous.episode_start_elapsed_s):
                raise ContractError("route history cannot mix episodes; create a new tracker")
            if source.world_frame < previous.world_frame or source.world_elapsed_s < previous.world_elapsed_s:
                raise ContractError("route observations cannot move backward in source time")
            if source.world_frame == previous.world_frame and (
                    source != previous or np.linalg.norm(point-self.last_position) > 1e-8):
                raise ContractError("one frozen route source cannot contain different observations")
        raw_t = np.einsum("ij,ij->i", point-self.points[:-1], self.segments) / self.lengths**2
        fractions = np.clip(raw_t, 0., 1.)
        closest = self.points[:-1] + fractions[:, None]*self.segments
        residuals = point-closest
        distances = np.linalg.norm(residuals, axis=1)
        stations = self.arc[:-1]+fractions*self.lengths
        heading_errors = np.zeros(len(self.lengths)) if heading is None else np.abs(_angle(self.headings-heading))
        allowed = np.ones(len(self.lengths), dtype=bool)
        continuity_limit = None
        if self.last_projection is not None:
            displacement = float(np.linalg.norm(point-self.last_position))
            continuity_limit = self.continuity_slack_m + self.displacement_factor*displacement
            allowed &= np.abs(stations-self.last_projection.s_m) <= continuity_limit
        if near_s is not None:
            anchor = finite(near_s, "projection anchor")
            window = positive(window_m, "projection window")
            allowed &= np.abs(stations-anchor) <= window
        # Heading and lane identity break nearby geometric ties; neither can
        # turn a large physical residual into a valid projection.
        compatible = None
        penalty = np.zeros(len(self.lengths))
        if compatible_lane_ids is not None and self.lane_ids is not None:
            keys = set(compatible_lane_ids)
            compatible = np.array([self.lane_ids[i] in keys or self.lane_ids[i+1] in keys
                                   for i in range(len(self.lengths))])
            penalty = np.where(compatible, 0., .5)
        cost = distances**2 + .25*heading_errors**2 + penalty
        if self.last_projection is not None:
            cost += 1e-5*np.abs(stations-self.last_projection.s_m)
        candidates = np.flatnonzero(allowed)
        no_continuous_candidate = not len(candidates)
        if no_continuous_candidate:
            candidates = np.arange(len(self.lengths))
        index = int(candidates[np.argmin(cost[candidates])])
        before = max(0., -float(raw_t[0])*self.lengths[0]) if index == 0 else 0.
        past = max(0., float(raw_t[-1]-1)*self.lengths[-1]) if index == len(self.lengths)-1 else 0.
        reason = "valid"
        if no_continuous_candidate:
            reason = "no_continuous_route_segment"
        elif distances[index] > self.max_residual_m:
            reason = "euclidean_projection_residual_exceeded"
        elif heading is not None and heading_errors[index] > self.max_heading_error_rad:
            reason = "route_direction_mismatch"
        elif (compatible is not None and not compatible[index]
              and distances[index] > .75):
            # A close geometric road/section boundary can precede its lane-ID
            # transition.  A physically distinct parallel road cannot claim
            # route progress merely because it falls inside a broad window.
            reason = "route_lane_association_mismatch"
        elif before > self.endpoint_overrun_m:
            reason = "before_route_start"
        elif past > self.endpoint_overrun_m:
            reason = "past_route_endpoint"
        unit = self.segments[index]/self.lengths[index]
        lateral = unit[0]*residuals[index, 1]-unit[1]*residuals[index, 0]
        result = RouteProjection(reason == "valid", reason, float(stations[index]), float(lateral),
                                 float(self.headings[index]), float(distances[index]), index,
                                 float(fractions[index]), tuple(float(x) for x in closest[index]),
                                 float(before), float(past),
                                 None if compatible is None else bool(compatible[index]))
        if update and result.valid:
            self.accept(result, point, source)
        return result

    def accept(self, projection, position, source=None):
        """Commit only after the caller validates the whole frozen scene."""
        if not isinstance(projection, RouteProjection) or not projection.valid:
            raise ContractError("invalid route projection cannot update navigation history")
        if source is not None and not isinstance(source, FrameStamp):
            raise ContractError("route source must be a FrameStamp")
        self.last_projection = projection
        self.last_position = _point(position).copy()
        self.last_stamp = source
