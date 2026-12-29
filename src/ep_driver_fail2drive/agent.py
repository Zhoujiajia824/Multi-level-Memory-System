"""Official evaluator boundary. The evaluator alone ticks and applies control.

After the two explicitly archived observation initialization frames, each
control tracks a source-bound MPC trajectory.
"""
from __future__ import annotations

from dataclasses import asdict
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

import carla
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from ep_driver_fail2drive.actuation_fit import actuation_source_fingerprint
from ep_driver_fail2drive.contracts import ContractError, FrameStamp, TimeGrid, VehicleGeometry, WORKER_VERSION, finite
from ep_driver_fail2drive.execution import FollowerConfig, TrajectoryFollower, VehicleCommand
from ep_driver_fail2drive.observation import read_vehicle_observation
from ep_driver_fail2drive.sdk_collector import SdkSceneCollector
from ep_driver_fail2drive.trajectory import PLANNED_MODES, TrajectoryPacket

CONTROLLER_RELEASE_VERSION="fail2drive-runtime-controller-4.0"
CONTROLLER_RELEASE_VERSIONS=(CONTROLLER_RELEASE_VERSION,"fail2drive-runtime-controller-4.1",
    "fail2drive-runtime-controller-4.2")
ENVELOPE_BINDING_VERSION="fail2drive-authenticated-control-envelope-binding-1.0"


def bind_verified_control_envelope(config, release, input_domain):
    """Bind only the descriptor returned by the sealed runtime loader.

    This helper does not authenticate a caller's JSON. Agent.setup calls it
    immediately after the full source-verifying loader; numeric workers only
    check the integrity of the resulting transport binding.
    """
    parameters=config["parameters"]
    if release.get("schema_version") not in CONTROLLER_RELEASE_VERSIONS:
        if parameters.get("execution",{}).get("control_envelope_binding") is not None:
            raise ContractError("legacy calibration cannot inherit a controller4.0 authority binding")
        return None
    if release.get("runtime_verified") is not True:
        raise ContractError("controller4.0 control envelope requires a source-verified runtime release")
    from nine_grid.control_envelope import ControlEnvelope
    from ep_driver_fail2drive.controller_domain import validate_domain,numeric_control_envelope
    try:
        bound=ControlEnvelope(release.get("control_envelope"))
        domain=validate_domain(release.get("controller_response_domain"))
        projected=ControlEnvelope(numeric_control_envelope(domain))
        if bound.descriptor_sha256!=projected.descriptor_sha256:
            raise ContractError("authenticated control envelope differs from its verified response union")
        digest=input_domain.get("release_file_sha256")
        if not isinstance(digest,str) or len(digest)!=64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ContractError("authenticated control envelope lacks its verified release file hash")
        mpc=parameters["mpc"]
        supplied=mpc.get("control_envelope")
        if supplied is not None and ControlEnvelope(supplied).descriptor_sha256!=bound.descriptor_sha256:
            raise ContractError("configured control envelope differs from the authenticated descriptor")
        maximum=finite(mpc.get("maximum_speed_mps"),"configured maximum speed")
        steering=finite(mpc.get("steering_abs_max_rad"),"configured steering limit")
        desired=finite(config.get("desired_speed_mps"),"configured desired speed")
        minimum_a=finite(mpc.get("acceleration_min_mps2"),"configured acceleration minimum")
        maximum_a=finite(mpc.get("acceleration_max_mps2"),"configured acceleration maximum")
        braking=finite(mpc.get("terminal_braking_mps2"),"configured terminal braking")
        if (not 0<desired<=bound.speed_max_mps or not 0<maximum<=bound.speed_max_mps
                or not 0<steering<=bound.steering_abs_max_rad
                or not bound.acceleration_min_mps2<=minimum_a<0<maximum_a<=bound.acceleration_max_mps2
                or not 0<braking<=-bound.acceleration_min_mps2):
            raise ContractError("configured MPC scalar bounds exceed the authenticated control input domain")
    except (KeyError,TypeError,ValueError) as exc:
        if isinstance(exc,ContractError):raise
        raise ContractError("malformed authenticated control-envelope binding: "+str(exc)) from exc
    binding={"schema_version":ENVELOPE_BINDING_VERSION,"release_schema_version":release["schema_version"],
        "verified_by":"sealed_runtime_calibration_loader","release_file_sha256":digest,
        "descriptor_sha256":bound.descriptor_sha256,
        "response_evidence_sha256":domain["response_evidence_sha256"],
        "configuration_action":"injected_authenticated_descriptor" if supplied is None else "matched_authenticated_descriptor",
        "scalar_limits_are_outer_bounds_only":True,
        "actual_execution_guard":"same_declared_response_union;not_the_smaller_planned_envelope"}
    # Commit only after all source-domain and supplied-descriptor checks pass.
    mpc["control_envelope"]=deepcopy(release["control_envelope"])
    parameters.setdefault("execution",{})["control_envelope_binding"]=deepcopy(binding)
    return binding


def get_entry_point():
    return "EPDriverAgent"


def packet_from_wire(value):
    if not isinstance(value, dict) or value.get("execution_mode") not in PLANNED_MODES:
        raise ContractError("worker must return a planner trajectory")
    return TrajectoryPacket(FrameStamp(**value["source"]), TimeGrid(**value["grid"]),
                            value["states"], value["controls"], value["execution_mode"])


def initialization_receipt(before, expected, observation):
    """The startup command has the same next-frame physical ACK requirement."""
    now = FrameStamp(**observation["source"])
    if (now.episode_id != before.episode_id or now.episode_start_elapsed_s != before.episode_start_elapsed_s
            or now.world_frame != before.world_frame+1
            or not math.isclose(now.world_elapsed_s-before.world_elapsed_s, .05, rel_tol=0, abs_tol=1e-6)):
        raise ContractError("initialization command receipt is not the next official frame")
    actual = observation["vehicle"]["reported_control"]
    for key in ("throttle", "brake", "steer"):
        if not math.isclose(actual[key], expected[key], rel_tol=0, abs_tol=1e-6):
            raise ContractError("initialization applied control differs from the returned command")
    for key in ("hand_brake", "reverse", "manual_gear_shift"):
        if actual[key] is not expected[key]:
            raise ContractError("initialization transmission mode differs from the command")
    return {"applied_control_match": True, "receipt_source": asdict(now), "source_before": asdict(before),
            "reported_control": actual, "provenance": "initialization_not_planning",
            "initialization_zero_command_history": True}


def validate_planned_input_domain(config,evidence):
    """Check nominal MPC inputs against independently observed planned inputs.

    Feedback-corrected requested acceleration is a different controller value.
    This check never clips that value or changes the replayed follower policy.
    """
    lower=finite(evidence["planned_acceleration_min_mps2"],"verified planned acceleration minimum")
    upper=finite(evidence["planned_acceleration_max_mps2"],"verified planned acceleration maximum")
    mpc=config["parameters"]["mpc"]
    required=("acceleration_min_mps2","acceleration_max_mps2","terminal_braking_mps2")
    if any(key not in mpc for key in required):
        raise ContractError("explicit MPC nominal acceleration bounds and terminal braking are required")
    minimum=finite(mpc[required[0]],required[0]);maximum=finite(mpc[required[1]],required[1])
    braking=finite(mpc[required[2]],required[2])
    if not lower<=minimum<=maximum<=upper:
        raise ContractError("MPC nominal acceleration range "+str([minimum,maximum])+
                            " exceeds sealed independent planned-input support "+str([lower,upper]))
    if not 0<braking<=-lower:
        raise ContractError("MPC terminal braking "+str(braking)+
                            " exceeds sealed planned braking support "+str(-lower))
    return {**evidence,"runtime_configured_domain":{
        "acceleration_min_mps2":minimum,"acceleration_max_mps2":maximum,
        "terminal_braking_mps2":braking},"runtime_planned_input_domain_verified":True,
        "feedback_requested_acceleration_policy":"unchanged independently replayed follower; not nominal planned-input coverage",
        "runtime_feedback_clipping_modified":False}


class NumericWorker:
    """A route-owned, bounded JSONL child; no simulator APIs in this process."""
    def __init__(self, python, config_path, output_dir, timeout_s=240.):
        self.timeout = float(timeout_s)
        if not 0 < self.timeout < 300:
            raise ContractError("worker timeout must be positive and below official evaluator timeout")
        self.request_id = 0
        self.replies = queue.Queue()
        self.log = (Path(output_dir)/"worker.log").open("x", encoding="utf-8")
        env = dict(os.environ)
        source_root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = source_root+os.pathsep+env.get("PYTHONPATH", "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.process = subprocess.Popen([str(python), "-m", "ep_driver_fail2drive.numeric_worker", "--config", str(config_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", bufsize=1, env=env,
            cwd=str(Path(__file__).resolve().parents[2]))
        def read():
            try:
                for line in self.process.stdout:
                    self.replies.put(line)
            finally:
                self.replies.put(None)
        self.reader = threading.Thread(target=read, name="route-owned-numeric-jsonl", daemon=True)
        self.reader.start()

    def call(self, method, **payload):
        self.request_id += 1
        request = {"method": method, "request_id": self.request_id, **payload}
        started=time.perf_counter()
        timing={"request_id":self.request_id,"method":method,"status":"in_progress",
                "source":payload.get("observation",{}).get("source"),
                "scope":"parent JSONL transport; response_wait includes worker computation and scheduling",
                "timeout_scope":"existing response queue wait only; policy unchanged"}
        try:
            checkpoint=time.perf_counter()
            encoded=json.dumps(request,ensure_ascii=False,allow_nan=False)+"\n"
            timing["request_utf8_bytes"]=len(encoded.encode("utf-8"))
            timing["json_encode_s"]=time.perf_counter()-checkpoint
            checkpoint=time.perf_counter()
            self.process.stdin.write(encoded);self.process.stdin.flush()
            timing["pipe_write_flush_s"]=time.perf_counter()-checkpoint
            checkpoint=time.perf_counter()
            try:
                line=self.replies.get(timeout=self.timeout)
            except queue.Empty as exc:
                raise ContractError("numeric worker timed out; no replacement trajectory was issued") from exc
            finally:
                timing["response_wait_s"]=time.perf_counter()-checkpoint
            if line is None:
                raise ContractError("numeric worker exited; inspect route-owned worker.log")
            checkpoint=time.perf_counter()
            try:reply=json.loads(line)
            except ValueError as exc:
                raise ContractError("numeric worker emitted an invalid protocol line") from exc
            finally:timing["json_decode_s"]=time.perf_counter()-checkpoint
            checkpoint=time.perf_counter()
            if not isinstance(reply, dict) or reply.get("schema_version") != WORKER_VERSION:
                raise ContractError("numeric worker reply does not match the agent protocol")
            if reply.get("request_id") != self.request_id:
                raise ContractError("numeric worker reply belongs to a different request")
            if reply.get("ok") is not True:
                raise ContractError("numeric pipeline: "+str(reply.get("error_type"))+": "+str(reply.get("error")))
            timing.update(reply_validation_s=time.perf_counter()-checkpoint,status="ok")
            return reply
        except BaseException as exc:
            timing.update(status="error",error_type=type(exc).__name__)
            raise
        finally:
            timing["total_s"]=time.perf_counter()-started
            self.last_call_timing=timing

    def close(self):
        if self.process.poll() is None:
            try:
                # Do not wait a full model timeout during official teardown.
                previous, self.timeout = self.timeout, 5.
                self.call("close")
                self.timeout = previous
                self.process.wait(timeout=5)
            except (OSError, ValueError, ContractError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
        self.log.close()


class EPDriverAgent(AutonomousAgent):
    def __init__(self, carla_host, carla_port, debug=False):
        super().__init__(carla_host, carla_port, debug)
        self.host, self.port = carla_host, carla_port
        self._dense_route = None
        self.collector = self.worker = self.audit_file = None
        self.previous_proposal = self.previous_initialization = None
        self.callback_count = 0
        self.fingerprint_checked = False

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        # The official base downsamples at 200m. Retain the original dense
        # transforms before that call, including the unchanged official goal.
        self._dense_route = list(global_plan_world_coord)
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def setup(self, path_to_conf_file):
        self.config = json.loads(Path(path_to_conf_file).read_text(encoding="utf-8"))
        output = Path(self.config["output_dir"]).resolve()
        output.mkdir(parents=True, exist_ok=False)
        self.output = output
        (self.output/"logs").mkdir()
        self.audit_file = (self.output/"execution_audit.jsonl").open("x",encoding="utf-8",buffering=1)
        # The official evaluator has already loaded this route's world and
        # hero. Preserve its observed epoch before calibration recomputation
        # can fail; this observation grants no controller/runtime authority.
        world = CarlaDataProvider.get_world()
        hero = CarlaDataProvider.get_hero_actor()
        if hero is None or hero.attributes.get("role_name") != "hero":
            raise ContractError("official hero identity is unavailable")
        client = CarlaDataProvider.get_client()
        setup_observation = read_vehicle_observation(world,hero.id,episode_id="official_setup_"+uuid.uuid4().hex,
            episode_start_elapsed_s=world.get_snapshot().timestamp.elapsed_seconds,
            client_version=client.get_client_version(),server_version=client.get_server_version())
        setup_path = self.output/"setup_observation.json"
        setup_path.write_text(json.dumps(setup_observation,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        self._log({"kind":"route_owned_setup_epoch_observation","source":setup_observation["source"],
            "world":setup_observation["world"],"raw_observation":str(setup_path),
            "runtime_calibration_verified":False,"counted_as_planning":False})
        if not self._dense_route:
            raise ContractError("official dense global plan must precede setup")
        from ep_driver_fail2drive.runtime_profile import (normal_runtime_settings,load_normal_runtime_reference,
            NativePhysicsActuationModel,register_normal_geometry,bind_normal_planning_parameters)
        self.normal_runtime_profile=normal_runtime_settings(self.config)
        if self.normal_runtime_profile is not None:
            self.release,geometry,source_proof=load_normal_runtime_reference(self.config)
            registration=register_normal_geometry(self.release,setup_observation)
            geometry=VehicleGeometry(**registration['vehicle_geometry'])
            model=NativePhysicsActuationModel(setup_observation,geometry)
            self.control_envelope_binding=None
            self.input_domain_evidence=bind_normal_planning_parameters(self.config,model,source_proof)
            from ep_driver_fail2drive.controller_binding import bind_normal_execution_controller
            velocity_pi,execution_controller_binding=bind_normal_execution_controller(self.config)
            self.current_controller_response_verified=False
            development_controller=False
            follower_config=FollowerConfig(**self.config.get('follower',{}))
            mpc=self.config['parameters']['mpc']
            if (follower_config.acceleration_min_mps2>mpc['acceleration_min_mps2']
                    or follower_config.acceleration_max_mps2<mpc['acceleration_max_mps2']
                    or follower_config.steering_abs_max_rad<mpc['steering_abs_max_rad']):
                raise ContractError('normal follower bounds must contain the configured MPC inputs')
        else:
            from ep_driver_fail2drive.calibration_release import load_runtime_calibration_with_input_domain
            model, geometry, self.release, domain = load_runtime_calibration_with_input_domain(self.config["calibration_release"])
            if self.release.get("runtime_verified") is not True:
                raise ContractError("independent calibration evidence has not authorized runtime tracking")
            self.control_envelope_binding=bind_verified_control_envelope(self.config,self.release,domain)
            self.input_domain_evidence=validate_planned_input_domain(self.config,domain)
            follower_config = FollowerConfig(**self.config.get("follower", {}))
            if asdict(follower_config) != self.release["current_controller_replay"]["follower_config"]:
                raise ContractError("runtime follower gains differ from the independently replayed controller")
            from ep_driver_fail2drive.controller_binding import (
                bind_verified_execution_controller, bind_development_execution_controller)
            development_controller = self.config.get("development_controller_test") is not None
            if development_controller:
                velocity_pi, execution_controller_binding = bind_development_execution_controller(self.config, self.release)
            else:
                velocity_pi, execution_controller_binding = bind_verified_execution_controller(self.config, self.release)
            self.current_controller_response_verified = not development_controller
            bound = self.release["operating_speed_max_mps"]
            desired = self.config.get("desired_speed_mps")
            maximum = self.config["parameters"]["mpc"].get("maximum_speed_mps")
            if (desired is None or maximum is None or not 0 < desired <= bound or not 0 < maximum <= bound):
                raise ContractError("explicit desired and MPC maximum speeds must lie in the physically verified operating range")
            steering = self.config["parameters"]["mpc"].get("steering_abs_max_rad")
            if steering is None or not 0 < steering <= self.release["operating_steering_abs_max_rad"]:
                raise ContractError("explicit MPC steering limit exceeds the physically measured steering support")
        self.track = Track.MAP
        (self.output/"input_domain_evidence.json").write_text(
            json.dumps(self.input_domain_evidence,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
        self._log({"kind":"runtime_planned_input_domain_binding","input_domain_evidence":self.input_domain_evidence,
                   "counted_as_planning":False})
        if execution_controller_binding is not None:
            self._log({"kind":("development_unverified_execution_controller_binding" if development_controller
                                else "normal_configured_execution_controller_binding" if self.normal_runtime_profile is not None
                                else "runtime_authenticated_execution_controller_binding"),
                "execution_controller_binding":execution_controller_binding,
                "counted_as_planning":False})
            if development_controller:
                (self.output/"development_controller_test.json").write_text(
                    json.dumps(execution_controller_binding, ensure_ascii=False, allow_nan=False, indent=2),encoding="utf-8")
        if self.control_envelope_binding is not None:
            (self.output/"control_envelope_binding.json").write_text(
                json.dumps(self.control_envelope_binding,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
            self._log({"kind":"runtime_authenticated_control_envelope_binding",
                "control_envelope_binding":self.control_envelope_binding,"counted_as_planning":False})
        check = self._verify_vehicle(setup_observation,"setup_vehicle_metadata_before_map_collection",setup_path)
        if self.control_envelope_binding is not None or self.normal_runtime_profile is not None:
            from ep_driver_fail2drive.physics_diagnostic import capture_vehicle_physics_diagnostic
            from ep_driver_fail2drive.calibration_release import verify_runtime_full_physics
            diagnostic=capture_vehicle_physics_diagnostic(hero)
            diagnostic["capture_stage"]="official_agent_setup_before_runtime_callbacks"
            diagnostic["observation_source"]=deepcopy(setup_observation["source"])
            physics_path=self.output/"setup_full_physics_diagnostic.json"
            physics_path.write_text(json.dumps(diagnostic,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
            try:
                if self.normal_runtime_profile is not None:
                    from ep_driver_fail2drive.physics_diagnostic import canonical_physics_configuration
                    actual_physics=canonical_physics_configuration(diagnostic)
                    reference_physics=self.release['full_physics_configuration']
                    full_physics={'verified':False,'scope':'source_configuration_diagnostic_not_response_authority',
                        'actual':actual_physics,'reference':reference_physics,
                        'configuration_differences':{key:{'actual':actual_physics['known_values'].get(key),'reference':value}
                            for key,value in reference_physics['known_values'].items()
                            if actual_physics['known_values'].get(key)!=value},
                        'configuration_mismatch_is_runtime_veto':False}
                else:
                    full_physics=verify_runtime_full_physics(self.release,diagnostic)
                if self.normal_runtime_profile is None and full_physics.get("verified") is not True:
                    raise ContractError("official vehicle full physics configuration is not verified")
            except (ContractError,KeyError,TypeError,ValueError) as exc:
                self._log({"kind":"runtime_full_physics_binding","verification_status":"rejected",
                    "source":setup_observation["source"],"raw_diagnostic":str(physics_path),
                    "error_type":type(exc).__name__,"error":str(exc),"counted_as_planning":False})
                raise
            self._log({"kind":"runtime_full_physics_binding",
                "verification_status":"diagnostic_only" if self.normal_runtime_profile is not None else "verified",
                "source":setup_observation["source"],"raw_diagnostic":str(physics_path),
                "verification_evidence":full_physics,"counted_as_planning":False})
        geometry = VehicleGeometry(**check["vehicle_geometry"])
        collector_arguments = ({"forward_velocity_projection": True}
            if velocity_pi is not None and velocity_pi.forward_velocity_projection else {})
        if velocity_pi is not None and getattr(velocity_pi,'planar_stop_acquisition',False):
            collector_arguments['planar_stop_acquisition']=True
        self.collector = SdkSceneCollector(world, carla, hero.id, route=self._dense_route, geometry=geometry,
            episode_id="official_"+uuid.uuid4().hex, client_version=client.get_client_version(),
            server_version=client.get_server_version(), output_dir=self.output, video=self.config.get("video", True),
            desired_speed_mps=self.config.get("desired_speed_mps"), **collector_arguments)
        follower_arguments = dict(world_id=world.id, actor_id=hero.id, world_hz=20, config=follower_config)
        if velocity_pi is not None:
            follower_arguments["velocity_pi"] = velocity_pi
        self.follower = TrajectoryFollower(model, **follower_arguments)
        worker_config = dict(self.config)
        worker_config["output_dir"] = str(self.output/"pipeline")
        worker_path = self.output/"worker_config.json"
        worker_path.write_text(json.dumps(worker_config, ensure_ascii=False, allow_nan=False,indent=2),encoding="utf-8")
        if os.name != "nt":
            worker_path.chmod(0o600)
        self.worker = NumericWorker(self.config["worker_python"], worker_path, self.output/"logs",
                                    self.config.get("worker_timeout_s",240.))

    def sensors(self):
        width, height = self.config.get("camera_width",640), self.config.get("camera_height",360)
        if type(width) is not int or type(height) is not int or width < 320 or height < 180:
            raise ContractError("invalid observation camera resolution")
        values = []
        for name,x,y,yaw in (("front_rgb",1.3,0.,0.),("front_left_rgb",1.0,-.6,-60.),
                            ("front_right_rgb",1.0,.6,60.),("back_rgb",-1.3,0.,180.),
                            ("back_left_rgb",-1.,-.6,-120.),("back_right_rgb",-1.,.6,120.)):
            values.append(dict(type="sensor.camera.rgb",id=name,x=x,y=y,z=1.8,roll=0.,pitch=0.,yaw=yaw,
                               width=width,height=height,fov=100.))
        if self.config.get("viewer_camera", True):
            values.append(dict(type="sensor.camera.rgb",id="viewer_rgb",x=-6.,y=0.,z=3.3,roll=0.,pitch=-12.,yaw=0.,
                               width=1280,height=720,fov=100.))
        return values

    def _log(self, row):
        self.audit_file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")

    def _verify_vehicle(self, observation, kind, raw_path):
        from ep_driver_fail2drive.calibration_release import verify_runtime_vehicle
        actual = actuation_source_fingerprint(observation)
        recorded = self.release["source_fingerprint"]
        keys = ("type_id","client_version","server_version","physics_signature_sha256","bounding_box_signature_sha256")
        row = {"kind":kind,"source":observation["source"],"actual_fingerprint":actual,
            "recorded_fingerprint":recorded,
            "differences":{key:{"actual":actual.get(key),"recorded":recorded.get(key)}
                           for key in keys if actual.get(key)!=recorded.get(key)},
            "actual_vehicle_physics":observation["vehicle"]["physics"],
            "actual_vehicle_bounding_box":observation["vehicle"]["bounding_box"],
            "raw_observation":str(raw_path),"counted_as_planning":False}
        try:
            if getattr(self,'normal_runtime_profile',None) is not None:
                from ep_driver_fail2drive.runtime_profile import register_normal_geometry
                check=register_normal_geometry(self.release,observation)
            else:
                check = verify_runtime_vehicle(self.release,observation)
            if check.get("verified") is not True:
                raise ContractError("runtime vehicle registration was not verified")
        except (ContractError,KeyError,TypeError) as exc:
            self._log({**row,"verification_status":"rejected","error_type":type(exc).__name__,"error":str(exc)})
            raise
        self._log({**row,"verification_status":"verified","runtime_vehicle_check":check})
        return check

    def run_step(self, input_data, timestamp):
        started=time.perf_counter()
        timing={"kind":"agent_run_step_timing","source":None,"status":"in_progress",
                "callback_index":self.callback_count,"counted_as_planning":False,
                "timing_scope":"run_step only; excludes official sensor acquisition and world tick",
                "nested_note":"collector internal timing and worker transport are nested; do not add them to parent totals"}
        try:
            result=self._timed_run_step(input_data,timestamp,timing)
            timing["status"]="ok"
            return result
        except BaseException as exc:
            timing.update(status="error",error_type=type(exc).__name__)
            raise
        finally:
            transport=getattr(self.worker,"last_call_timing",None)
            if isinstance(transport,dict) and transport.get("method")=="observe" and transport.get("source")==timing["source"]:
                timing["worker_transport"]=dict(transport)
            timing["run_step_total_before_timing_audit_s"]=time.perf_counter()-started
            self._log(timing)

    def _timed_run_step(self, input_data, timestamp, timing):
        checkpoint=time.perf_counter()
        payload = self.collector.collect(input_data, timestamp)
        timing["collector_s"]=time.perf_counter()-checkpoint
        observation = self.collector.last_observation
        source = FrameStamp(**payload["source"])
        timing["source"]=asdict(source)
        checkpoint=time.perf_counter()
        # Preserve the frozen observation even when a boundary check fails.
        # The later current_observed_state additionally binds the previous
        # actual command receipt; this raw file never claims that ACK yet.
        raw_path = self.output/"camera_frames"/str(source.world_frame)/"raw_scene_observation.json"
        raw_path.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        timing["raw_archive_encode_write_s"]=time.perf_counter()-checkpoint
        checkpoint=time.perf_counter()
        if not self.fingerprint_checked:
            check = self._verify_vehicle(observation,"runtime_calibration_binding",raw_path)
            self.fingerprint_checked = True
        timing["vehicle_binding_s"]=time.perf_counter()-checkpoint
        checkpoint=time.perf_counter()
        receipt = None
        if self.previous_proposal is not None:
            previous = self.previous_proposal
            receipt = self.follower.acknowledge(previous,observation)
            receipt.update(source_before=asdict(previous.source),planner_source=previous.audit["plan_source"],
                           planner_control=[previous.audit["planned_acceleration_mps2"],
                                            previous.audit["steering_mapping"]["achievable_steering_rad"]],
                           provenance="planner_target_with_next_frame_pedal_ack",
                           acceleration_semantics="acknowledged_trajectory_target_not_measured_acceleration")
            self.previous_proposal = None
        elif self.previous_initialization is not None:
            receipt = initialization_receipt(*self.previous_initialization,observation)
            self.previous_initialization = None
        payload["previous_control_ack"] = receipt
        timing["actual_ack_s"]=time.perf_counter()-checkpoint
        checkpoint=time.perf_counter()
        state_path = self.output/"camera_frames"/str(source.world_frame)/"current_observed_state.json"
        state_path.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        timing["current_archive_encode_write_s"]=time.perf_counter()-checkpoint
        if receipt:
            self._log({"kind":"actual_next_frame_receipt",**receipt})
        if self.callback_count < 2:
            if self.collector.last_feedback is not None:
                raise ContractError("unexpected causal feedback during one-time initialization")
            command = VehicleCommand(0.,.5,0.)
            self.previous_initialization = (source,command.to_dict())
            self._log({"kind":"initialization_not_planning","source":asdict(source),"command":command.to_dict(),
                       "counted_as_planning":False})
        else:
            if self.collector.last_feedback is None:
                raise ContractError("causal feedback was lost after route initialization")
            checkpoint=time.perf_counter()
            try:reply = self.worker.call("observe",observation=payload)
            finally:timing["worker_call_s"]=time.perf_counter()-checkpoint
            checkpoint=time.perf_counter()
            if reply.get("source") != payload["source"]:
                raise ContractError("worker result is not bound to this frozen observation")
            packet = packet_from_wire(reply["packet"])
            backend = self.config["parameters"].get("planner", {}).get("backend", "mpc")
            if backend in ("pdm", "pdm_mpc"):
                selection = reply.get("selection") or {}
                if selection.get("planner_backend") != backend or packet.execution_mode == "mpc_iterate":
                    raise ContractError("numeric worker did not return the configured PDM selection")
                group = self.config["parameters"]["planner"].get("experiment_group")
                if group is not None and (selection.get("experiment_group") != group
                        or selection.get("apf_enabled") is not self.config["parameters"]["pdm"]["refinement"]["apf_enabled"]):
                    raise ContractError("numeric worker selection differs from the requested experiment group")
            elif packet.execution_mode != "mpc_iterate":
                raise ContractError("unexpected planner selection for legacy MPC")
            proposal = self.follower.propose(packet,self.collector.last_feedback)
            timing["packet_validation_and_follower_s"]=time.perf_counter()-checkpoint
            self.previous_proposal = proposal
            command = proposal.command
            self._log({"kind":"planner_control_returned_to_official_manager","source":asdict(source),
                       "new_plan":reply["new_plan"],"pipeline_status":reply["pipeline_status"],"selection":reply.get("selection"),
                       "runtime_calibration_verified":getattr(self,"current_controller_response_verified",True),
                       **proposal.audit})
        self.callback_count += 1
        return carla.VehicleControl(**command.to_dict())

    def destroy(self):
        # Official cleanup may already have removed the hero and sensors.
        # This method never mutates a CARLA actor or the world.
        errors = []
        for owned in (self.worker,self.collector,self.audit_file):
            if owned is not None:
                try:
                    owned.close()
                except Exception as exc:
                    errors.append({"resource":type(owned).__name__,"error":type(exc).__name__+": "+str(exc)})
        if hasattr(self,"output"):
            (self.output/"agent_cleanup.json").write_text(json.dumps({"owned_resource_errors":errors,
                "last_returned_command_receipt_pending":self.previous_proposal is not None or self.previous_initialization is not None,
                "note":"final returned control may have no next callback after official route termination"}),encoding="utf-8")
