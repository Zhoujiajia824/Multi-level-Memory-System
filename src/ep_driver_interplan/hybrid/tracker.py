"""Chain the two-stage tracker's response through the nominal bicycle sensitivities."""
import numpy as np

from nine_grid.interplan_execution import forecast_from_reference, forecast_references


def response(scene, config, world, dt):
    center, _, direction, *_ = forecast_references(scene, world[None], config, dt)
    return center[0], direction[0]


def sensitivities(scene, config, world, dt, angle, nominal_jac):
    """The controller consumes rear poses. Its fit ignores reference speed fields."""
    forecast = forecast_from_reference(scene, world, config, step_s=dt, with_jacobian=True)
    if not forecast['jacobian_branch_stable']:
        raise ValueError('Tracker stopping or steering saturation branch changed under differentiation')
    c, s = np.cos(angle), np.sin(angle)
    poses = nominal_jac[:, :3].copy()
    poses[:, :2] = np.array([[c, -s], [s, c]]) @ poses[:, :2]
    controls = poses.reshape(-1, poses.shape[-1])
    def chain(jac):
        return (jac.reshape(*jac.shape[:2], -1) @ controls)
    center = chain(forecast['states_jacobian'])
    rear = chain(forecast['rear_jacobian'])
    vehicle = scene.diagnostics['interplan_execution_model']['current_state']['vehicle']
    ratio = vehicle['rear_axle_to_center_m']/vehicle['wheelbase_m']
    tangent = np.tan(forecast['rear_states'][:, 5])
    d_beta = ratio*(1 + tangent**2)/(1 + (ratio*tangent)**2)
    chi = rear[:, 2] + d_beta[:, None]*rear[:, 5]
    return center, chi
