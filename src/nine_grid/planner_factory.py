"""主规划、无语义参照和原帧反思使用同一后端契约。"""
def create_planner(config):
    backend = config.get('planner', {}).get('backend', 'mpc')
    if backend == 'mpc':
        from .planner import Planner
        return Planner(config)
    if backend in ('pdm', 'pdm_mpc'):
        from .pdm_config import configure_pdm
        from .pdm_mpc_planner import PDMPlanner
        return PDMPlanner(configure_pdm(config))
    raise ValueError('未知规划后端：' + str(backend))
