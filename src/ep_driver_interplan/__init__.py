"""EP-Plan adapter for the unchanged official interPlan simulator.

The simulator consumes current map/object observations, not re-rendered RGB.
Numerical planning runs in a separate Python environment through ``rpc``.
"""

INPUT_CONDITION = "interplan_current_simulated_tracks_public_map_and_mission_goal"
