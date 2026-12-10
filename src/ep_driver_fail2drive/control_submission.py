"""Wait for control handler completion without requesting a physics tick.

A successful batch response is a submission receipt, never proof of actual
physical application. The caller must still own one tick and verify its frozen
next-frame control. All owned-session controls use this path to avoid mixing
batch submission with Vehicle.apply_control's separate sticky cache.
"""
from __future__ import annotations

from copy import deepcopy
from .contracts import ContractError, finite

METHOD = "synchronous_batch_no_tick"


def _control_fields(command):
    try:
        values = {k: finite(getattr(command, k), "control."+k) for k in ("throttle", "brake", "steer")}
        if not 0 <= values["throttle"] <= 1 or not 0 <= values["brake"] <= 1 or abs(values["steer"]) > 1:
            raise ContractError("submitted control exceeds normalized actuator limits")
        for key in ("hand_brake", "reverse", "manual_gear_shift"):
            value = getattr(command, key)
            if type(value) is not bool:
                raise ContractError("submitted control modes must be boolean")
            values[key] = value
        if type(command.gear) is not int:
            raise ContractError("submitted control gear must be an integer")
        values["gear"] = command.gear
        return values
    except AttributeError as exc:
        raise ContractError("submitted control is missing SDK fields") from exc


class SynchronousControlSubmitter:
    def __init__(self, client, world, actor_id, command_factory):
        world_id = getattr(world, "id", None)
        if (not callable(getattr(client, "apply_batch_sync", None)) or not callable(command_factory)
                or type(actor_id) is not int or actor_id <= 0
                or type(world_id) is not int or world_id < 0):
            raise ContractError("synchronous submission needs client, world, actor ID and SDK command builder")
        self.client, self.world = client, world
        self.actor_id, self.world_id, self.command_factory = actor_id, world_id, command_factory
        self._last_submission = None

    @property
    def last_submission(self):
        return deepcopy(self._last_submission)

    def _world_state(self):
        if self.client.get_world().id != self.world_id or self.world.id != self.world_id:
            raise ContractError("control submission world epoch changed")
        snapshot = self.world.get_snapshot()
        if snapshot.id != self.world_id or type(snapshot.frame) is not int or snapshot.frame < 0:
            raise ContractError("control submission snapshot belongs to another world or invalid frame")
        elapsed = finite(snapshot.timestamp.elapsed_seconds, "submission world time")
        if elapsed < 0:
            raise ContractError("control submission world time cannot be negative")
        return {"world_id": self.world_id, "world_frame": snapshot.frame, "world_elapsed_s": elapsed}

    def __call__(self, command):
        receipt = {"method": METHOD, "command_index": 0, "target_actor_id": self.actor_id,
                   "world_id": self.world_id, "do_tick": False, "batch_call_started": False,
                   "server_handler_completed": None, "accepted": None,
                   "physical_application_verified": False, "physics_acknowledged": False}
        self._last_submission = receipt
        try:
            receipt["requested_control"] = _control_fields(command)
            receipt["world_before"] = self._world_state()
            batch_command = self.command_factory(self.actor_id, command)
            receipt["batch_call_started"] = True
            responses = self.client.apply_batch_sync([batch_command], False)
            receipt["batch_response_received"] = True
            if not isinstance(responses, (list, tuple)) or len(responses) != 1:
                raise ContractError("one control submission requires exactly one batch response")
            response = responses[0]
            error, query = response.error, response.has_error
            if not isinstance(error, str) or not callable(query):
                raise ContractError("control batch response has malformed error fields")
            has_error = query()
            if type(has_error) is not bool or has_error != bool(error):
                raise ContractError("control batch response error status is inconsistent")
            reported_actor = response.actor_id
            if type(reported_actor) is not int or reported_actor < 0:
                raise ContractError("control batch response actor ID must be an integer")
            receipt.update(response_actor_id=reported_actor, response_error=error, server_handler_completed=True)
            if has_error:
                receipt["accepted"] = False
                raise ContractError("control submission rejected for actor " + str(self.actor_id) + ": " + error)
            if reported_actor != self.actor_id:
                raise ContractError("control submission response belongs to a different actor")
            receipt["accepted"] = True
            receipt["world_after"] = self._world_state()
            receipt["world_unchanged"] = receipt["world_before"] == receipt["world_after"]
            if not receipt["world_unchanged"]:
                raise ContractError("world advanced during a control submission with do_tick=False")
            receipt["synchronous_submission"] = True
            return deepcopy(receipt)
        except Exception as exc:
            receipt.update(error_type=type(exc).__name__, error=str(exc))
            if isinstance(exc, (AttributeError, TypeError, KeyError)):
                raise ContractError("malformed synchronous control submission: " + str(exc)) from exc
            raise
