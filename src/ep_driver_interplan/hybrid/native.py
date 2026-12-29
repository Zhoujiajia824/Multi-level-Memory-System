"""Bind PDM and APF-MPC to the same SDK navigation and temporary lane permission."""
from copy import deepcopy
from dataclasses import replace

import numpy as np

from nine_grid.borrowing_contract import borrowing_geometry
from nine_grid.geometry import actor_shape, project_polyline
from nine_grid.interplan_contract_status import registered_contract_status
from nine_grid.potential_domain import build_lane_execution_domain
from nine_grid.local_reference import LocalReferenceManager as NativeNavigation
from nine_grid.borrowing_timing import (
    bounded_return_geometry, sample_bounded_return_timing, sample_timing_clock,
    timing_clock_geometry, timing_return_geometry, timing_source_status,
    validate_timing_clock, TimingCoverageError)


def _timing(scene, config, selection):
    contract = selection.diagnostics
    reg, clock = contract['registration'], contract['timing_clock']
    validate_timing_clock(clock, reg, config)
    if selection.timing is not None and selection.timing_points is not None:
        return selection
    grid = np.arange(config['mpc']['horizon_steps'] + 1)*config['mpc']['step_s']
    if (contract.get('normal_through_allowed') is False and any(contract.get(k) for k in
            ('early_return', 'recovery_only', 'aborted_before_obstacle'))):
        wrapper = contract['bounded_return_timing']
        timing = sample_bounded_return_timing(wrapper, clock, scene, config, grid)
        end = timing['station_anchor_s'] + max(timing['upper_s'])
        chart = bounded_return_geometry(wrapper, clock, reg, scene, config, end)
    else:
        status = timing_source_status(clock, scene, config, reg)
        if not status['valid']:
            contract['timing_diagnostic'] = status
            return selection
        timing = sample_timing_clock(clock, scene.time, grid, registration=reg, config=config)
        end = clock['station_anchor_s'] + max(timing['upper_s'])
        chart = timing_clock_geometry(clock, reg, scene, config, end)
    return replace(selection, timing=timing, timing_points=chart['points'])


def timing_deviation(scene, config, states):
    """Compare simulated motion with the gap clock, releasing minima once back on route."""
    timing = scene.diagnostics.get('borrow_timing')
    if timing is None:
        return np.zeros(len(states))
    route = scene.diagnostics['borrow_timing_path']
    anchor = float(timing['station_anchor_s'])
    offsets = np.arange(1, states.shape[1])*config['mpc']['step_s']
    deviation = []
    for trajectory in states[:, 1:]:
        measured = timing_return_geometry(scene, trajectory, offsets,
                                          scene.diagnostics['interplan_borrowing'], config)
        lo_v = np.asarray(timing['lower_v'][1:], float).copy()
        lo_s = np.asarray(timing['lower_s'][1:], float).copy()
        done = measured['released']
        lo_v[done] = 0.
        lo_s[done] = np.minimum(lo_s[done], measured['completion_station_s']-anchor)
        s = anchor
        progress = []
        for row in trajectory:
            s = project_polyline(row[:2], route, s, row[2])[0]
            progress.append(s - anchor)
        velocity = trajectory[:, 3]
        deviation.append(float(max(0., max(lo_v-velocity), max(velocity-timing['upper_v'][1:]),
                                   max(lo_s-progress), max(np.asarray(progress)-timing['upper_s'][1:]))))
    return np.array(deviation)


def observation_coverage(original, view):
    """Give OCC and grid retrieval the actual simulated track support.

    The SDK exposes a range limit rather than a camera visibility polygon.
    Unknown cells, including omitted actor footprints, must remain unknown.
    """
    from shapely.geometry import Point
    from nine_grid.perception_scope import bev_viewport_polygon

    facts = original.diagnostics
    if (facts.get("visibility_source") != "range_filtered_current_simulated_truth_no_occlusion"
            or facts.get("has_occlusion") is not False
            or "visibility_wkt" in facts or "visibility_polygon" in facts):
        return view
    radius = facts.get("observed_actor_radius_m")
    scope = facts.get("observation_scope", {})
    if (type(radius) not in (int, float) or not np.isfinite(radius) or radius <= 0
            or scope.get("radius_m") != radius or scope.get("adapter_actor_filter") != "none"):
        return view
    visible = bev_viewport_polygon(view.ego).intersection(Point(view.ego.position).buffer(radius))
    kept = {actor.id for actor in view.actors if actor.visible}
    for actor in original.actors:
        if actor.id not in kept:
            visible = visible.difference(actor_shape(actor))
    return replace(view, diagnostics=dict(view.diagnostics, visibility_wkt=visible.wkt))


def bind_road(scene, planner):
    diagnostic = dict(scene.diagnostics)
    rules = dict(scene.rules)
    selection = planner.borrow_selection
    contract = diagnostic.get('interplan_borrowing') or {}
    status = registered_contract_status(scene, contract=contract or None, require_source_bound=bool(
        planner.config['interplan'].get('require_execution_model') or
        'interplan_borrowing_observed_state' in diagnostic))
    diagnostic['registered_source_contract'] = status
    geometry = borrowing_geometry(scene)
    if geometry is not None and not status['normal_execution_forbidden']:
        road = geometry['corridor']
        evidence = dict(policy='registered_native_corridor', temporary_borrowing_permission=True,
                        maneuver_id=contract['maneuver_id'])
    else:
        road, evidence = build_lane_execution_domain(scene, front_m=max(
            120., float(np.linalg.norm(scene.ego.velocity))*3. + 20.), rear_m=20.)
    diagnostic['execution_road_domain'] = evidence
    if (selection is not None and geometry is not None and not status['normal_execution_forbidden']
            and contract.get('gap_accepted') and not contract.get('completed')):
        try:
            selection = _timing(scene, planner.config, selection)
            planner.borrow_selection = selection
        except TimingCoverageError as error:
            selection.diagnostics['timing_diagnostic'] = dict(valid=False, reason=str(error))
    if (selection is not None and geometry is not None and selection.timing is not None
            and not status['normal_execution_forbidden'] and contract.get('gap_accepted')):
        diagnostic['borrow_timing'] = deepcopy(selection.timing)
        diagnostic['borrow_timing_path'] = np.asarray(selection.timing_points, float)
        cap = contract.get('speed_cap_mps')
        if cap is not None:
            rules['desired_speed'] = min(float(cap), rules['desired_speed'])
    else:
        approach = diagnostic.get('interplan_borrowing_approach') or {}
        hold = approach.get('departure_hold') or {}
        point = contract.get('stop_world')
        if (hold.get('frame_id') == scene.frame_id and hold.get('time') == scene.time
                and not hold.get('past_holding_gate') and not contract.get('active')):
            point = hold.get('holding_front_world', point)
        if (not status['normal_execution_forbidden'] and contract.get('already_committed')
                and not contract.get('completed') and not contract.get('cancelled')):
            diagnostic['borrow_recovery'] = True
        if point is not None:
            stop = project_polyline(np.asarray(point, float), scene.route,
                                    diagnostic.get('route_s'), scene.ego.heading)[0]
            # This position already includes the native holding clearance.
            diagnostic['native_hold_front_s'] = float(stop)
    intent = diagnostic.get('interplan_navigation', {})
    if intent.get('next_lane_id'):
        diagnostic['required_lane_id'] = intent['next_lane_id']
        lanes = {lane.id: lane for lane in scene.lanes}
        source = lanes.get(intent.get('source_lane_id'))
        target = lanes.get(intent['next_lane_id'])
        if source is not None and target is not None and geometry is None:
            # Reuse the native directed pre-junction window and braking budget.
            # This is a map fact shared by both stages, independent of VLM output.
            budget = planner.navigation._navigation_change_budget(scene, source, target, lanes)
            if budget is not None:
                diagnostic['navigation_budget'] = deepcopy(budget)
                if budget['reachable'] and budget['speed_cap_mps'] > 0:
                    rules['desired_speed'] = min(rules['desired_speed'], budget['speed_cap_mps'])
    if diagnostic.get('route_association', {}).get('goal_exit_pending_official_check'):
        diagnostic['native_hold_front_s'] = diagnostic['route_s'] + scene.ego.length/2
    return replace(scene, drivable=road, rules=rules, diagnostics=diagnostic)


def commit(planner, scene, plan):
    # The adapter registers only the actual winning trajectory after reflection.
    selected = planner.borrow_selection
    if selected is not None:
        contract = deepcopy(selected.diagnostics)
        contract['execution_admitted'] = bool(plan.valid and contract.get('active')
            and contract.get('gap_accepted') and selected.timing is not None
            and not plan.diagnostics.get('registered_source_contract', {}).get('normal_execution_forbidden'))
        plan.diagnostics['interplan_borrowing'] = contract
        plan.diagnostics['borrowing_timing'] = deepcopy(selected.timing)
    registration = planner.borrowing.commit(scene, plan)
    if registration is not None:
        plan.diagnostics['interplan_borrowing']['registration'] = registration
    contract = plan.diagnostics.get('interplan_borrowing')
    if isinstance(contract, dict):
        witness = (planner.borrowing.state or {}).get('motion_witness')
        if (witness and witness.get('source_frame_id') == scene.frame_id
                and abs(witness['source_time'] - scene.time) < 1.e-8):
            contract['motion_witness'] = deepcopy(witness)
        else:
            contract.pop('motion_witness', None)
