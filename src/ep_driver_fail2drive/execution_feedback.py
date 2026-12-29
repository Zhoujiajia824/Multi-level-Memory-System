"""Causal geometric-center feedback from measured frozen poses only.

SDK velocity/acceleration are deliberately not used: their measurement point
has not been established. Three-point backward velocity estimates the current
sample; its second-difference acceleration refers to the previous sample. The
derivatives are measurements with numerical error, not a physical calibration.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

from .contracts import ContractError, FrameStamp, finite, positive
from .observation import OBSERVATION_VERSION
from .spatial import rigid_matrix, transform_point, vector3

METHOD = "three_point_backward_center_pose"
PROJECTED_METHOD = "forward_halfspace_projected_three_point_center_pose"
FORWARD_METHOD = PROJECTED_METHOD
INTERVAL_METHOD = "signed_center_pose_interval"
PLANAR_STOP_METHOD = "three_point_actor_translation_current_bbox_xy_offset_yaw_for_mechanical_stop"


def _xy(value, name):
    try:
        result = tuple(finite(x, name) for x in value)
    except TypeError as exc:
        raise ContractError(f"{name} must contain two components") from exc
    if len(result) != 2:
        raise ContractError(f"{name} must contain two components")
    return result


@dataclass(frozen=True)
class CenterMotionInterval:
    """Observed mean center motion, separate from an endpoint derivative.

    The midpoint of the shortest heading rotation defines the signed forward
    direction. This detects observed net backward motion over one interval;
    it does not assert the unknown instantaneous velocity at either endpoint.
    """
    start: FrameStamp
    end: FrameStamp
    displacement_xy_m: tuple
    heading_rad: float
    method: str = INTERVAL_METHOD

    def __post_init__(self):
        if (not isinstance(self.start, FrameStamp) or not isinstance(self.end, FrameStamp)
                or self.start.episode_id != self.end.episode_id
                or self.start.episode_start_elapsed_s != self.end.episode_start_elapsed_s
                or self.end.world_frame != self.start.world_frame+1):
            raise ContractError("center motion interval needs consecutive stamps in one episode")
        positive(self.end.world_elapsed_s-self.start.world_elapsed_s, "motion interval duration")
        object.__setattr__(self, "displacement_xy_m", _xy(self.displacement_xy_m, "interval displacement"))
        object.__setattr__(self, "heading_rad", finite(self.heading_rad, "interval heading"))
        if self.method != INTERVAL_METHOD:
            raise ContractError("unexpected observed motion interval method")
        self.velocity_xy_mps  # Reject overflow before this evidence can be used.

    @property
    def duration_s(self):
        return self.end.world_elapsed_s-self.start.world_elapsed_s

    @property
    def velocity_xy_mps(self):
        return _xy(tuple(value/self.duration_s for value in self.displacement_xy_m), "interval velocity")

    @property
    def forward_speed_mps(self):
        return finite(sum(v*d for v, d in zip(self.velocity_xy_mps,
                      (math.cos(self.heading_rad), math.sin(self.heading_rad)))), "observed interval forward speed")


@dataclass(frozen=True)
class ExecutionFeedback:
    stamp: FrameStamp
    world_id: int
    actor_id: int
    vehicle_type_id: str
    position_xy_m: tuple
    heading_rad: float
    speed_mps: float
    velocity_xy_mps: tuple
    acceleration_xy_mps2: tuple
    acceleration_time_s: float
    method: str = METHOD
    motion_interval: CenterMotionInterval | None = None

    def _expected_method(self):
        return METHOD

    def __post_init__(self):
        if not isinstance(self.stamp, FrameStamp):
            raise ContractError("execution feedback requires a validated source stamp")
        if type(self.world_id) is not int or self.world_id < 0:
            raise ContractError("world_id must be a nonnegative integer")
        if type(self.actor_id) is not int or self.actor_id <= 0:
            raise ContractError("actor_id must be a positive integer")
        if not isinstance(self.vehicle_type_id, str) or not self.vehicle_type_id.startswith("vehicle."):
            raise ContractError("execution feedback requires a vehicle type identity")
        for name in ("position_xy_m", "velocity_xy_mps", "acceleration_xy_mps2"):
            object.__setattr__(self, name, _xy(getattr(self, name), name))
        for name in ("heading_rad", "speed_mps", "acceleration_time_s"):
            object.__setattr__(self, name, finite(getattr(self, name), name))
        if self.speed_mps < 0 or not math.isclose(
                self.speed_mps, math.hypot(*self.velocity_xy_mps), rel_tol=0, abs_tol=1e-8):
            raise ContractError("speed must equal the geometric-center velocity norm")
        if not 0 <= self.acceleration_time_s <= self.stamp.episode_time_s:
            raise ContractError("acceleration measurement time must lie within the current episode history")
        if self.method != self._expected_method():
            raise ContractError("unexpected execution feedback method")
        if self.motion_interval is not None and (
                not isinstance(self.motion_interval, CenterMotionInterval) or self.motion_interval.end != self.stamp
                or not math.isclose(self.motion_interval.start.episode_time_s, self.acceleration_time_s,
                                    rel_tol=0, abs_tol=1e-6)):
            raise ContractError("observed motion interval is not bound to this feedback history")

    @property
    def velocity_time_s(self):
        return self.stamp.episode_time_s

    @property
    def acceleration_latency_s(self):
        return self.stamp.episode_time_s - self.acceleration_time_s

    @property
    def observed_interval_forward_speed_mps(self):
        if self.motion_interval is None:
            raise ContractError("observed motion interval is required; endpoint derivative is not reverse evidence")
        return self.motion_interval.forward_speed_mps


@dataclass(frozen=True)
class ProjectedExecutionFeedback(ExecutionFeedback):
    """A forward-domain observation estimate, not a different measured pose.

    The unconstrained current-time backward derivative remains explicit. Its
    minimum-change projection removes only a negative body-forward component;
    observed interval displacement is unchanged and remains reverse evidence.
    """
    method: str = PROJECTED_METHOD
    raw_velocity_xy_mps: tuple | None = None
    raw_speed_mps: float | None = None
    raw_forward_speed_mps: float | None = None
    velocity_projection_xy_mps: tuple | None = None
    velocity_projection_applied: bool | None = None
    raw_velocity_source: FrameStamp | None = None
    raw_velocity_time_s: float | None = None

    def _expected_method(self):
        return PROJECTED_METHOD

    def __post_init__(self):
        super().__post_init__()
        raw=_xy(self.raw_velocity_xy_mps,"raw center velocity")
        correction=_xy(self.velocity_projection_xy_mps,"center velocity projection")
        raw_speed=finite(self.raw_speed_mps,"raw center speed")
        raw_forward=finite(self.raw_forward_speed_mps,"raw center forward speed")
        measured_time=finite(self.raw_velocity_time_s,"raw center velocity time")
        if (not isinstance(self.raw_velocity_source,FrameStamp) or self.raw_velocity_source!=self.stamp
                or not math.isclose(measured_time,self.stamp.episode_time_s,rel_tol=0,abs_tol=1e-8)):
            raise ContractError("raw center velocity is not bound to the current feedback source/time")
        if type(self.velocity_projection_applied) is not bool:
            raise ContractError("center velocity projection application must be explicit boolean")
        heading=(math.cos(self.heading_rad),math.sin(self.heading_rad))
        forward=finite(sum(v*h for v,h in zip(raw,heading)),"raw center forward projection")
        if (raw_speed<0 or not math.isclose(raw_speed,math.hypot(*raw),rel_tol=0,abs_tol=1e-8)
                or not math.isclose(raw_forward,forward,rel_tol=0,abs_tol=1e-10)):
            raise ContractError("raw center velocity norm or forward component differs from its evidence")
        applied=forward<0
        if self.velocity_projection_applied is not applied:
            raise ContractError("center velocity projection flag differs from the raw forward component")
        expected_correction=tuple(-forward*h for h in heading) if applied else (0.,0.)
        expected_velocity=tuple(v+d for v,d in zip(raw,expected_correction)) if applied else raw
        if (any(not math.isclose(v,d,rel_tol=0,abs_tol=1e-10) for v,d in zip(correction,expected_correction))
                or any(not math.isclose(v,d,rel_tol=0,abs_tol=1e-10) for v,d in zip(self.velocity_xy_mps,expected_velocity))):
            raise ContractError("center velocity does not equal the declared minimum-change forward projection")
        if not applied and (self.velocity_xy_mps!=raw or correction!=(0.,0.)):
            raise ContractError("nonnegative-forward center velocity must remain exactly unchanged")
        if self.motion_interval is None:
            raise ContractError("projected endpoint velocity requires independent observed interval evidence")
        object.__setattr__(self,"raw_velocity_xy_mps",raw)
        object.__setattr__(self,"raw_speed_mps",raw_speed)
        object.__setattr__(self,"raw_forward_speed_mps",raw_forward)
        object.__setattr__(self,"velocity_projection_xy_mps",correction)
        object.__setattr__(self,"raw_velocity_time_s",measured_time)


@dataclass(frozen=True)
class PlanarStopPose:
    """One original rigid pose for a distinct planar mechanical anchor."""
    source: FrameStamp
    world_id: int
    actor_id: int
    vehicle_type_id: str
    map_name: str
    actor_pose_matrix: tuple
    bbox_center_actor_m: tuple
    bbox_extent_m: tuple
    bbox_rotation_deg: tuple

    def __post_init__(self):
        if (not isinstance(self.source,FrameStamp) or type(self.world_id) is not int or self.world_id<0
                or type(self.actor_id) is not int or self.actor_id<=0
                or not isinstance(self.vehicle_type_id,str) or not self.vehicle_type_id.startswith('vehicle.')
                or not isinstance(self.map_name,str) or not self.map_name.strip()):
            raise ContractError('planar stop pose requires exact source/world/vehicle/map identity')
        object.__setattr__(self,'actor_pose_matrix',rigid_matrix(self.actor_pose_matrix))
        for name in ('bbox_center_actor_m','bbox_extent_m','bbox_rotation_deg'):
            object.__setattr__(self,name,vector3(getattr(self,name),name))
        if any(v<=0 for v in self.bbox_extent_m):
            raise ContractError('planar stop pose needs positive original box extents')

    @property
    def origin_xy_m(self):
        return (self.actor_pose_matrix[0][3],-self.actor_pose_matrix[1][3])

    @property
    def center_xy_m(self):
        center=transform_point(self.actor_pose_matrix,self.bbox_center_actor_m)
        return (center[0],-center[1])

    @property
    def heading_rad(self):
        matrix=self.actor_pose_matrix
        if math.hypot(matrix[0][0],matrix[1][0])<1e-6:
            raise ContractError('planar stop pose forward axis has no planar projection')
        return -math.atan2(matrix[1][0],matrix[0][0])

    @classmethod
    def from_observation(cls,observation):
        current=_sample(observation,.05)
        return cls(current.stamp,current.identity[2],current.identity[4],current.identity[5],
            current.identity[3],observation['vehicle']['pose']['matrix'],
            current.geometry[:3],current.geometry[3:6],current.geometry[6:9])

    @classmethod
    def from_dict(cls,value):
        if not isinstance(value,Mapping) or set(value)!=set(cls.__dataclass_fields__):
            raise ContractError('planar stop pose proof fields differ from the strict schema')
        data=dict(value)
        try:
            if not isinstance(data['source'],Mapping):raise ContractError('planar stop pose source is missing')
            data['source']=FrameStamp(**data['source'])
            return cls(**data)
        except (TypeError,KeyError) as exc:
            raise ContractError('planar stop pose proof is malformed') from exc


@dataclass(frozen=True)
class PlanarStopMotion:
    """Three-pose mechanical acquisition evidence; never a replacement speed.

    Freeze the current observed bbox XY offset, rotate it through past yaw,
    and retain planar actor translation. Historical pitch/roll offset motion
    stays in center feedback but is excluded from this mechanical anchor.
    All speeds are derived properties, not accepted serialized claims.
    """
    poses: tuple
    world_hz: int = 20
    method: str = PLANAR_STOP_METHOD

    def __post_init__(self):
        if type(self.world_hz) is not int or self.world_hz!=20 or self.method!=PLANAR_STOP_METHOD:
            raise ContractError('unexpected planar stop motion method or clock')
        try:poses=tuple(self.poses)
        except TypeError as exc:raise ContractError('planar stop motion requires three validated raw poses') from exc
        if len(poses)!=3 or any(not isinstance(p,PlanarStopPose) for p in poses):
            raise ContractError('planar stop motion requires three validated raw poses')
        first=poses[0]
        identity=lambda p:(p.source.episode_id,p.source.episode_start_elapsed_s,p.world_id,
                           p.actor_id,p.vehicle_type_id,p.map_name)
        geometry=lambda p:p.bbox_center_actor_m+p.bbox_extent_m+p.bbox_rotation_deg
        for previous,current in zip(poses[:-1],poses[1:]):
            if (identity(current)!=identity(first) or current.source.world_frame!=previous.source.world_frame+1
                    or not math.isclose(current.source.world_elapsed_s-previous.source.world_elapsed_s,.05,
                                        rel_tol=0,abs_tol=1e-6)
                    or any(abs(a-b)>1e-8 for a,b in zip(geometry(current),geometry(first)))):
                raise ContractError('planar stop motion mixes source identity, cadence or geometry')
        object.__setattr__(self,'poses',poses)
        origin=poses[-1].origin_xy_m;center=poses[-1].center_xy_m
        offset=tuple(c-o for c,o in zip(center,origin))
        points=[]
        for i,p in enumerate(poses):
            angle=p.heading_rad-poses[-1].heading_rad
            rotated=(math.cos(angle)*offset[0]-math.sin(angle)*offset[1],
                     math.sin(angle)*offset[0]+math.cos(angle)*offset[1])
            points.append(center if i==2 else tuple(a+b for a,b in zip(p.origin_xy_m,rotated)))
        derivative=lambda q:_xy(tuple((3*(q[2][i]-q[1][i])-(q[1][i]-q[0][i]))/.1
                                      for i in range(2)),'planar stop velocity')
        object.__setattr__(self,'_anchor_positions',tuple(points))
        object.__setattr__(self,'_velocity',derivative(points))
        object.__setattr__(self,'_origin_velocity',derivative([p.origin_xy_m for p in poses]))
        finite(math.hypot(*self._velocity),'planar stop speed')

    @property
    def source(self):return self.poses[-1].source
    @property
    def world_id(self):return self.poses[-1].world_id
    @property
    def actor_id(self):return self.poses[-1].actor_id
    @property
    def vehicle_type_id(self):return self.poses[-1].vehicle_type_id
    @property
    def velocity_xy_mps(self):return self._velocity
    @property
    def speed_mps(self):return math.hypot(*self._velocity)
    @property
    def actor_origin_speed_mps(self):return math.hypot(*self._origin_velocity)
    @property
    def anchor_positions_xy_m(self):return self._anchor_positions

    @classmethod
    def from_dict(cls,value):
        if not isinstance(value,Mapping) or set(value)!=set(cls.__dataclass_fields__):
            raise ContractError('planar stop proof cannot contain self-reported speed or unknown fields')
        try:
            return cls(tuple(PlanarStopPose.from_dict(p) for p in value['poses']),
                       world_hz=value['world_hz'],method=value['method'])
        except (TypeError,KeyError) as exc:
            raise ContractError('planar stop motion proof is malformed') from exc


@dataclass(frozen=True)
class PlanarStopExecutionFeedback(ProjectedExecutionFeedback):
    mechanical_stop_motion: PlanarStopMotion | None = None

    def __post_init__(self):
        super().__post_init__()
        proof=self.mechanical_stop_motion
        if (not isinstance(proof,PlanarStopMotion) or proof.source!=self.stamp
                or proof.world_id!=self.world_id or proof.actor_id!=self.actor_id
                or proof.vehicle_type_id!=self.vehicle_type_id
                or proof.poses[-1].center_xy_m!=self.position_xy_m
                or proof.poses[-1].heading_rad!=self.heading_rad):
            raise ContractError('planar stop evidence differs from the original center feedback source')
        old,previous,current=[p.center_xy_m for p in proof.poses]
        recent=tuple(a-b for a,b in zip(current,previous))
        older=tuple(a-b for a,b in zip(previous,old))
        velocity=tuple((3*a-b)/.1 for a,b in zip(recent,older))
        acceleration=tuple((a-b)/.05**2 for a,b in zip(recent,older))
        if (any(abs(a-b)>1e-10 for a,b in zip(velocity,self.raw_velocity_xy_mps))
                or any(abs(a-b)>1e-10 for a,b in zip(acceleration,self.acceleration_xy_mps2))
                or self.motion_interval.start!=proof.poses[-2].source
                or recent!=self.motion_interval.displacement_xy_m):
            raise ContractError('planar stop three-pose proof differs from original center motion history')


@dataclass(frozen=True)
class _PoseSample:
    stamp: FrameStamp
    identity: tuple
    geometry: tuple
    position: tuple
    heading: float


def _sample(observation, step_s):
    if not isinstance(observation, Mapping) or observation.get("schema_version") != OBSERVATION_VERSION:
        raise ContractError("execution feedback requires the current vehicle observation schema")
    try:
        stamp = FrameStamp(**observation["source"])
        world, vehicle = observation["world"], observation["vehicle"]
        world_id, actor_id, vehicle_type = world["id"], vehicle["id"], vehicle["type_id"]
        if type(world_id) is not int or world_id < 0 or type(actor_id) is not int or actor_id <= 0:
            raise ContractError("world/vehicle identity is invalid")
        if not isinstance(vehicle_type, str) or not vehicle_type.startswith("vehicle."):
            raise ContractError("feedback observations must identify a vehicle")
        map_name = world["map"]
        if not isinstance(map_name, str) or not map_name.strip():
            raise ContractError("map identity is required")
        delta = positive(world["settings"]["fixed_delta_seconds"], "fixed_delta_seconds")
        if not math.isclose(delta, step_s, rel_tol=0, abs_tol=1e-12):
            raise ContractError("feedback world step differs from the configured control step")
        if "snapshot_delta_seconds" in world and not math.isclose(
                finite(world["snapshot_delta_seconds"], "snapshot_delta_seconds"), step_s,
                rel_tol=0, abs_tol=1e-6):
            raise ContractError("snapshot step differs from the configured control step")
        matrix = rigid_matrix(vehicle["pose"]["matrix"])
        if math.hypot(matrix[0][0], matrix[1][0]) < 1e-6:
            raise ContractError("vehicle forward direction has no valid planar projection")
        box = vehicle["bounding_box"]
        center = vector3(box["center_actor_m"], "box.center_actor_m")
        extent = vector3(box["extent_m"], "box.extent_m")
        if any(x <= 0 for x in extent):
            raise ContractError("box extents must be positive")
        rotation = tuple(finite(box["rotation_deg"][key], "box.rotation")
                         for key in ("pitch", "yaw", "roll"))
        center_world = transform_point(matrix, center)
        identity = (stamp.episode_id, stamp.episode_start_elapsed_s,
                    world_id, map_name, actor_id, vehicle_type)
        return _PoseSample(stamp, identity, center + extent + rotation,
                           (center_world[0], -center_world[1]),
                           finite(-math.atan2(matrix[1][0], matrix[0][0]), "center.heading"))
    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ContractError("feedback observation has missing or malformed fields") from exc


class CausalFeedback:
    """Retain at most three consecutive value snapshots; invalid updates are atomic."""

    def __init__(self, world_hz=20, forward_only=False, planar_stop_acquisition=False):
        if type(world_hz) is not int or world_hz <= 0:
            raise ContractError("world_hz must be a positive integer")
        if type(forward_only) is not bool:
            raise ContractError("forward-only velocity estimation must be an explicit boolean")
        if type(planar_stop_acquisition) is not bool or (planar_stop_acquisition and not forward_only):
            raise ContractError('planar stop acquisition requires explicit forward-only feedback')
        if planar_stop_acquisition and world_hz!=20:
            raise ContractError('planar stop acquisition requires the existing20Hz source clock')
        self.world_hz = world_hz
        self.forward_only = forward_only
        self.planar_stop_acquisition = planar_stop_acquisition
        self.step_s = positive(1 / positive(world_hz, "world_hz"), "control_step_s")
        positive(self.step_s**2, "squared_control_step_s")
        self._history = ()
        if planar_stop_acquisition:self._stop_history=()

    @property
    def history_size(self):
        return len(self._history)

    @property
    def last_stamp(self):
        return self._history[-1].stamp if self._history else None

    def reset(self):
        """Explicit session reset; changing identities never resets implicitly."""
        self._history = ()
        if self.planar_stop_acquisition:self._stop_history=()

    def update(self, observation):
        current = _sample(observation, self.step_s)
        if self._history:
            previous = self._history[-1]
            if current.identity != previous.identity:
                raise ContractError("feedback cannot mix episodes, world epochs, maps or vehicles")
            if any(abs(a - b) > 1e-8 for a, b in zip(current.geometry, previous.geometry)):
                raise ContractError("vehicle geometry changed within the feedback session")
            if current.stamp.world_frame != previous.stamp.world_frame + 1 or not math.isclose(
                    current.stamp.world_elapsed_s - previous.stamp.world_elapsed_s,
                    self.step_s, rel_tol=0, abs_tol=min(1e-6, self.step_s*1e-4)):
                raise ContractError("feedback requires consecutive frames at the configured cadence")
        history = (*self._history[-2:], current)
        stop_history=None
        if self.planar_stop_acquisition:
            stop_pose=PlanarStopPose(current.stamp,current.identity[2],current.identity[4],current.identity[5],
                current.identity[3],observation['vehicle']['pose']['matrix'],
                current.geometry[:3],current.geometry[3:6],current.geometry[6:9])
            stop_history=(*self._stop_history[-2:],stop_pose)
        feedback = None
        if len(history) == 3:
            oldest, previous, current = history
            # Subtract nearby positions before differencing: avoid large-map
            # cancellation from forming 3*p_current - 4*p_previous + p_oldest.
            recent = _xy(tuple(current.position[i] - previous.position[i] for i in range(2)), "recent_displacement")
            older = _xy(tuple(previous.position[i] - oldest.position[i] for i in range(2)), "older_displacement")
            velocity = _xy(tuple((3*recent[i] - older[i]) / (2*self.step_s) for i in range(2)),
                           "estimated_center_velocity")
            acceleration = _xy(tuple((recent[i] - older[i]) / self.step_s**2 for i in range(2)),
                               "estimated_center_acceleration")
            heading_change = (current.heading-previous.heading+math.pi) % (2*math.pi)-math.pi
            interval = CenterMotionInterval(previous.stamp, current.stamp, recent,
                                            previous.heading+.5*heading_change)
            if not self.forward_only:
                feedback = ExecutionFeedback(
                    current.stamp, current.identity[2], current.identity[4], current.identity[5],
                    current.position, current.heading, finite(math.hypot(*velocity), "center_speed"),
                    velocity, acceleration, current.stamp.episode_time_s-self.step_s,
                    motion_interval=interval)
            else:
                heading=(math.cos(current.heading),math.sin(current.heading))
                forward=finite(sum(v*h for v,h in zip(velocity,heading)),"raw center forward velocity")
                applied=forward<0
                correction=tuple(-forward*h for h in heading) if applied else (0.,0.)
                projected=tuple(v+d for v,d in zip(velocity,correction)) if applied else velocity
                feedback = ProjectedExecutionFeedback(
                    current.stamp,current.identity[2],current.identity[4],current.identity[5],
                    current.position,current.heading,finite(math.hypot(*projected),"projected center speed"),
                    projected,acceleration,current.stamp.episode_time_s-self.step_s,motion_interval=interval,
                    raw_velocity_xy_mps=velocity,raw_speed_mps=finite(math.hypot(*velocity),"raw center speed"),
                    raw_forward_speed_mps=forward,velocity_projection_xy_mps=correction,
                    velocity_projection_applied=applied,raw_velocity_source=current.stamp,
                    raw_velocity_time_s=current.stamp.episode_time_s)
                if self.planar_stop_acquisition:
                    feedback=PlanarStopExecutionFeedback(
                        **{name:getattr(feedback,name) for name in ProjectedExecutionFeedback.__dataclass_fields__},
                        mechanical_stop_motion=PlanarStopMotion(stop_history))
        # Nothing above modifies history. Malformed input or derivative overflow
        # therefore cannot consume a frame or corrupt a later valid update.
        self._history = history
        if self.planar_stop_acquisition:self._stop_history=stop_history
        return feedback
