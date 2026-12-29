"""Bounded, audited server requests using current simulated BEV only."""
import asyncio
import base64
import copy
from pathlib import Path
import time

from ep_driver_navsim.model import structured_response_format
from ep_driver_navsim.model_transport import BoundedStructuredVisionClient


class InterplanVisionClient(BoundedStructuredVisionClient):
    def call_for_scene(self, prompt, image_paths, scene, config):
        self.last_transport_attempts = []
        paths = [Path(path) for path in image_paths]
        if len(paths) != 1:
            raise ValueError("interPlan expects exactly the current simulated BEV; logged RGB is forbidden")
        if config.get('planner', {}).get('backend') == 'pdm_mpc':
            from .hybrid.schema import decision_format
            response = decision_format(scene, config, self.role)
        else:
            response = structured_response_format(scene, config)
        response = copy.deepcopy(response)
        response["json_schema"]["name"] = "interplan_driving_decision"
        content = [dict(type="text", text=prompt)]
        encoded = base64.b64encode(paths[0].read_bytes()).decode("ascii")
        content.append(dict(type="image_url", image_url=dict(url="data:image/png;base64," + encoded)))
        deadline = time.monotonic() + self.policy["total_deadline_s"]
        return asyncio.run(self._call_async(content, 1, response, deadline, None, None))
