"""Measured nonlinear wheel-angle candidates, separate from legacy gain fits.

Physical wheel angle is the actuator output. Center yaw and geometric-center
beta are independent consistency checks, not alternative wheel measurements.
An unobserved speed is rejected unless a calibration owner explicitly asks to
test that extrapolation; the returned evidence never certifies it at runtime.
"""
from __future__ import annotations
from dataclasses import asdict
import copy
import math
import numpy as np
from .contracts import ContractError, finite
from .vehicle_response_fit import (_records, _geometry, MULTI_POLICY_VERSION,
    MAX_STEERING_COMPARISON_RMSE_RAD, MAX_STEERING_RMSE_RAD)

VERSION="fail2drive-nonlinear-steering-lookup-1.0"
POLICY="physical-wheel-lookup-center-consistency-settle10-1.0"
SETTLE_TICKS=10
MIN_SAMPLES=10


def _wheel(vehicle):
    angles=vehicle.get("physical_wheel_steer_angle_deg")
    if not isinstance(angles,dict) or set(angles)!={"front_left","front_right","rear_left","rear_right"}:
        raise ContractError("four actual physical wheel angles are required")
    fl,fr,rl,rr=[-math.radians(finite(angles[k],"physical wheel angle"))
                 for k in ("front_left","front_right","rear_left","rear_right")]
    if max(abs(rl),abs(rr))>math.radians(.1):raise ContractError("rear steering is unsupported")
    if max(abs(fl),abs(fr))<1e-10:return 0.
    if fl*fr<=0 or max(abs(fl),abs(fr))>=math.pi/2:
        raise ContractError("front wheel angles have inconsistent directions or invalid axes")
    return math.atan(2/(1/math.tan(fl)+1/math.tan(fr)))


class SteeringLookup:
    def __init__(self,value):
        if not isinstance(value,dict) or value.get("schema_version")!=VERSION:
            raise ContractError("nonlinear steering lookup schema is required")
        self.value=copy.deepcopy(value)
        for direction in ("left","right"):
            levels=self.value["directions"][direction]
            if len(levels)<3 or levels[0]["normalized_command"]!=0 or levels[0]["wheel_delta_abs_rad"]!=0:
                raise ContractError("steering lookup requires an explicit zero and at least two measured amplitudes")
            previous_u,previous_delta=-1.,-1.
            for level in levels:
                u=finite(level["normalized_command"],"lookup command")
                delta=finite(level["wheel_delta_abs_rad"],"lookup wheel angle")
                if not previous_u<u<=1 or not previous_delta<delta<math.pi/2:
                    raise ContractError("steering lookup must be strictly monotone in command and physical angle")
                if u:
                    bounds=level["speed_range_mps"]
                    if len(bounds)!=2 or not 0<bounds[0]<=bounds[1]:raise ContractError("invalid measured steering speed range")
                    finite(level["speed_reference_mps"],"reference speed")
                    finite(level["speed_slope_rad_per_mps"],"measured speed slope")
                previous_u,previous_delta=u,delta

    @classmethod
    def from_dict(cls,value):return cls(value)

    def to_dict(self):return copy.deepcopy(self.value)

    def steering_command(self,speed,delta_core_left_rad,*,allow_unverified_speed=False):
        speed=finite(speed,"steering speed");target=finite(delta_core_left_rad,"physical steering target")
        if speed<0:raise ContractError("steering lookup only supports forward speed")
        if type(allow_unverified_speed) is not bool:raise ContractError("unverified speed testing must be explicit boolean")
        if target==0:return {"steer":0.,"achievable_steering_rad":0.,"saturated":False,"unverified_speed_extrapolation":False}
        direction="left" if target>0 else "right";levels=self.value["directions"][direction]
        values=[0.]+[level["wheel_delta_abs_rad"]+level["speed_slope_rad_per_mps"]*(speed-level["speed_reference_mps"])
                      for level in levels[1:]]
        if any(not math.isfinite(v) for v in values) or any(b<=a for a,b in zip(values,values[1:])):
            raise ContractError("speed-dependent candidate loses monotonicity outside its measured support")
        magnitude=abs(target);upper=int(np.searchsorted(values,magnitude,side="left"))
        saturated=upper>=len(values)
        if saturated:indices=[len(values)-1];u=levels[-1]["normalized_command"];achieved=values[-1]
        elif abs(values[upper]-magnitude)<=1e-10:
            indices=[upper];u=levels[upper]["normalized_command"];achieved=magnitude
        else:
            indices=[upper-1,upper];fraction=(magnitude-values[upper-1])/(values[upper]-values[upper-1])
            u=(1-fraction)*levels[upper-1]["normalized_command"]+fraction*levels[upper]["normalized_command"]
            achieved=magnitude
        unsupported=[]
        for index in indices:
            if not index:continue
            bounds=levels[index]["speed_range_mps"]
            if not bounds[0]<=speed<=bounds[1]:unsupported.append({"normalized_command":levels[index]["normalized_command"],"measured_speed_range_mps":bounds})
        if unsupported and not allow_unverified_speed:
            raise ContractError("steering interpolation lacks jointly measured speed support: "+str(unsupported))
        sign=1. if target>0 else -1.
        return {"steer":-sign*u,"achievable_steering_rad":sign*achieved,"saturated":saturated,
                "unverified_speed_extrapolation":bool(unsupported),"unsupported_speed_levels":unsupported,
                "mapping_version":VERSION,"mapping_output_semantics":"predicted_physical_wheel_equivalent_not_measured_response"}


def fit_steering_lookup(records,*,calibration_id=None):
    """New fixed policy; never changes/relabels a legacy rejected report.

    Inputs are one complete versioned multi-amplitude source journal. Source
    file sealing belongs to the caller; canonical parsed-record hash, static
    fingerprint, all frame/ACK/monitoring checks are recomputed here.
    """
    diagnostic={"fit_policy_version":POLICY,"reasons":[],"monitoring_coverage":False,
        "lookup_policy_version":POLICY,"settle_ticks":SETTLE_TICKS,
        "quality_limits":{"samples_per_direction_per_amplitude":MIN_SAMPLES,
            "physical_wheel_fit_rmse_rad":MAX_STEERING_RMSE_RAD,
            "yaw_delta_vs_physical_wheel_rmse_rad":MAX_STEERING_COMPARISON_RMSE_RAD,
            "geometric_center_beta_residual_rmse_rad":MAX_STEERING_COMPARISON_RMSE_RAD},
        "candidate_checks_passed":False}
    report={"schema_version":"fail2drive-steering-lookup-fit-1.0","status":"rejected","steering_lookup":None,
        "vehicle_geometry":None,"source_fingerprint":None,"diagnostics":diagnostic,
        "actuation_calibrated":False,"formal_evaluation_ready":False}
    try:
        samples=_records(records,diagnostic)
        if diagnostic["fit_policy_version"]!=MULTI_POLICY_VERSION:
            raise ContractError("nonlinear training requires the complete frozen multi-amplitude protocol")
        diagnostic["fit_policy_version"]=POLICY
        if calibration_id is not None and (not isinstance(calibration_id,str) or not calibration_id.strip()):
            raise ContractError("lookup calibration_id must be nonempty when provided")
        identity=calibration_id or "lookup_"+diagnostic["journal_sha256"][:16]
        geometry=_geometry(samples,diagnostic,identity)
        groups={direction:{str(amplitude):[] for amplitude in diagnostic["declared_steering_amplitudes"]}
                for direction in ("left","right")}
        for previous,current in zip(samples,samples[1:]):
            row=current["row"]
            if row.get("fit_role")!="steering_response" or row.get("segment_tick",-1)<SETTLE_TICKS:continue
            displacement=current["center"]-previous["center"];dt=current["time"]-previous["time"]
            speed=float(np.linalg.norm(displacement)/dt)
            if speed<.5:continue
            turn=(current["heading"]-previous["heading"]+math.pi)%(2*math.pi)-math.pi
            heading=previous["heading"]+.5*turn
            beta=(math.atan2(displacement[1],displacement[0])-heading+math.pi)%(2*math.pi)-math.pi
            if abs(beta)>=math.pi/2-1e-6:raise ContractError("singular forward geometric center velocity direction")
            yaw_delta=math.atan(geometry.wheelbase_m*(turn/dt)/(speed*math.cos(beta)))
            wheel=_wheel(current["observation"]["vehicle"])
            expected_beta=math.atan(geometry.rear_axle_to_center_m/geometry.wheelbase_m*math.tan(wheel))
            beta_delta=math.atan(geometry.wheelbase_m/geometry.rear_axle_to_center_m*math.tan(beta))
            command=finite(row["requested"]["steer"],"executed normalized steer")
            if yaw_delta*(-command)<=0 or wheel*(-command)<=0:raise ContractError("steering sign differs from measured wheel/center yaw")
            groups["left" if command<0 else "right"][str(abs(command))].append({"speed_mps":speed,
                "physical_wheel_delta_abs_rad":abs(wheel),"yaw_delta_rad":yaw_delta,"physical_wheel_delta_rad":wheel,
                "center_beta_rad":beta,"expected_center_beta_rad":expected_beta,"beta_inferred_delta_rad":beta_delta,
                "world_frame":current["observation"]["source"]["world_frame"],"segment":row["segment"],"segment_tick":row["segment_tick"]})
        metrics={};directions={};failures=[]
        diagnostic["groups"]=metrics
        for direction,amplitudes in groups.items():
            metrics[direction]={};directions[direction]=[{"normalized_command":0.,"wheel_delta_abs_rad":0.}]
            for amplitude,rows in amplitudes.items():
                result={"sample_count":len(rows),"sample_evidence":rows};metrics[direction][amplitude]=result
                if len(rows)<MIN_SAMPLES:failures.append(direction+" "+amplitude+": insufficient fixed-time moving samples");continue
                speed=np.asarray([row["speed_mps"] for row in rows]);wheel=np.asarray([row["physical_wheel_delta_abs_rad"] for row in rows])
                reference=float(np.mean(speed));design=np.column_stack((np.ones(len(rows)),speed-reference))
                coefficients=np.linalg.lstsq(design,wheel,rcond=None)[0]
                fit_rmse=float(np.sqrt(np.mean((design@coefficients-wheel)**2)))
                yaw_rmse=float(np.sqrt(np.mean([(row["yaw_delta_rad"]-row["physical_wheel_delta_rad"])**2 for row in rows])))
                beta_rmse=float(np.sqrt(np.mean([(row["center_beta_rad"]-row["expected_center_beta_rad"])**2 for row in rows])))
                legacy_rmse=float(np.sqrt(np.mean([(row["yaw_delta_rad"]-row["beta_inferred_delta_rad"])**2 for row in rows])))
                checks={"physical_wheel_fit":fit_rmse<=MAX_STEERING_RMSE_RAD,"yaw_wheel_consistency":yaw_rmse<=MAX_STEERING_COMPARISON_RMSE_RAD,
                        "geometric_center_beta_consistency":beta_rmse<=MAX_STEERING_COMPARISON_RMSE_RAD}
                result.update(physical_wheel_fit_rmse_rad=fit_rmse,yaw_vs_wheel_rmse_rad=yaw_rmse,
                    center_beta_residual_rmse_rad=beta_rmse,legacy_yaw_vs_beta_inferred_delta_rmse_rad=legacy_rmse,
                    qualification_checks=checks,qualified=all(checks.values()))
                if not all(checks.values()):failures.append(direction+" "+amplitude+": physical wheel/center consistency failed")
                directions[direction].append({"normalized_command":float(amplitude),"wheel_delta_abs_rad":float(coefficients[0]),
                    "speed_reference_mps":reference,"speed_slope_rad_per_mps":float(coefficients[1]),
                    "speed_range_mps":[float(np.min(speed)),float(np.max(speed))],"sample_count":len(rows)})
        diagnostic["qualification_failures"]=failures
        if failures:raise ContractError("; ".join(failures))
        all_levels=[level for levels in directions.values() for level in levels[1:]]
        lower=max(level["speed_range_mps"][0] for level in all_levels);upper=min(level["speed_range_mps"][1] for level in all_levels)
        candidate={"schema_version":VERSION,"calibration_id":identity,"directions":directions,
            "speed_model":"per_amplitude_local_linear_physical_wheel_speed_response; command_axis_monotone_piecewise_linear",
            "jointly_measured_full_amplitude_speed_range_mps":[lower,upper] if lower<=upper else None,
            "sdk_steering_curve_raw":copy.deepcopy(samples[0]["observation"]["vehicle"]["physics"]["steering_curve"]),
            "sdk_curve_policy":"preserved_raw; not substituted_for_actual_motion_or_automatically_rescaled_with_unverified_units",
            "source_journal_sha256":diagnostic["journal_sha256"],"source_fingerprint":diagnostic["source_fingerprint"],
            "provenance":"candidate_from_measurements","runtime_verified":False}
        SteeringLookup(candidate)
        report.update(status="candidate_available",steering_lookup=candidate,vehicle_geometry=asdict(geometry),
                      source_fingerprint=diagnostic["source_fingerprint"])
        diagnostic["candidate_checks_passed"]=True
        diagnostic["legacy_inverted_beta_delta_residual_not_hidden"]=True
    except (ContractError,KeyError,TypeError,ValueError,OverflowError,np.linalg.LinAlgError) as exc:
        diagnostic["reasons"].append(str(exc))
    return report
