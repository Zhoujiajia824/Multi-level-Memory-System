"""NAVSIM观测历史初始化、原生车道因果分支与相同有向通道的IDM交互。"""
from __future__ import annotations
import math
import numpy as np
from ..prediction import (Predictor as NativePredictor, _projections, _at, motion_measurement, singer_matrices)
from ..contracts import SceneSnapshot, PredictionBundle
from .vehicle_motion import Occupancy, free_motion, interact, motion_parameters, queue_releases


class Predictor(NativePredictor):
    def __init__(self, config):
        super().__init__(config)
        self.motion=motion_parameters(self.cfg)
        self.return_corridor=True

    def _corridors(self, scene, participants, paths, projections, diagnostics):
        """投影到跟驰车的同一有向车道链；车道编号不能代替实际车体重叠。"""
        lanes={lane.id:lane for lane in scene.lanes}
        corridors={}
        for key,(reference,s,d,tangent,chain) in projections.items():
            follower=participants[key]
            own=Occupancy.projected(follower,paths[key],s,d,tangent)
            adjacent={k for lane_id in chain for k in (lanes[lane_id].left,lanes[lane_id].right) if k}
            candidates=[]
            for other,actor in participants.items():
                if other==key or actor.kind=='pedestrian':
                    continue
                if actor.kind!='static_obstacle':
                    other_chain=diagnostics.get(other,{}).get('successors',())
                    if actor.lane_id not in chain and actor.lane_id not in adjacent and chain.isdisjoint(other_chain):
                        continue
                    if np.dot(actor.velocity,[math.cos(actor.heading),math.sin(actor.heading)])<0:
                        continue
                candidates.append(other)
            if not candidates:
                continue
            # 仅有向链内、实际在前、车体横向相交才会触发IDM。横穿车仍独立参与碰撞检查。
            neighbors={}
            for other in candidates:
                actor=participants[other]
                trajectory=paths[other]
                ls,ld,lh=_projections(trajectory[:,:2],reference)
                # 折线端点的正交投影会截断。保留真实纵向残差，避免虚假近距离前车。
                end=(ls<1e-8)|(ls>=reference.arc[-1]-1e-8)
                if np.any(end):
                    feet,_=_at(reference,ls[end])
                    ls[end]+=np.sum((trajectory[end,:2]-feet)*np.column_stack(
                        (np.cos(lh[end]),np.sin(lh[end]))),axis=1)
                occ=Occupancy.projected(actor,trajectory,ls,ld,lh)
                if actor.kind=='static_obstacle':
                    occ.alignment.fill(1.)
                if (np.max(ls)>s[0] and np.max(occ.alignment)>=math.cos(self.motion['same_direction_rad'])
                        and np.min(ld-occ.width)<np.max(d+own.width)
                        and np.max(ld+occ.width)>np.min(d-own.width)):
                    neighbors[other]=occ
            if neighbors:
                limit=lanes[follower.lane_id].speed_limit
                desired=max(float(limit or 0.),float(paths[key][0,3]))
                corridors[key]=(own,neighbors,desired)
                diagnostics[key]['idm']['desired_speed_mps']=desired
        return corridors

    def predict(self, scene: SceneSnapshot, horizon=None, step=None, *, frozen_paths=None,
                frozen_diagnostics=None):
        self.tracks.clear()
        horizon=self.cfg['diagnostic_horizon_s'] if horizon is None else horizon
        step=self.cfg.get('step_s',.1) if step is None else step
        if step<=0 or horizon<step:
            raise ValueError('预测时域应至少包含一个正采样间隔')
        times = np.arange(round(horizon/step)+1,dtype=float)*step
        trajectories, diag, projections, distances = {}, {}, {}, {}
        observed_tracks = {}
        low_speed = self.cfg.get('low_speed_mps',.3)
        actors={actor.id:actor for actor in scene.actors if actor.visible}
        participants=dict(actors)
        if scene.ego.id in actors:
            raise ValueError('自车ID不能与周车相同')
        # 自车只以当前公开状态作为潜在前车。禁止读候选控制、规划结果或未来状态。
        if actors:
            participants[scene.ego.id]=scene.ego
        for actor in participants.values():
            if frozen_paths is not None and actor.id in frozen_paths and actor is not scene.ego:
                # 补算原帧时只读复用已验过的周车，不能日后重算前车影响后车。
                path=np.asarray(frozen_paths[actor.id],float)
                if path.shape!=(len(times),4) or not np.isfinite(path).all() or np.any(path[:,3]<0):
                    raise ValueError('冻结前车预测无效或时间轴不一致')
                trajectories[actor.id]=path.copy()
                if frozen_diagnostics and actor.id in frozen_diagnostics:
                    diag[actor.id]=dict(frozen_diagnostics[actor.id])
                continue
            if actor.kind == 'static_obstacle':
                trajectories[actor.id] = np.tile([*actor.position,actor.heading,0.],(len(times),1))
                trajectories[actor.id][0,3]=np.linalg.norm(actor.velocity)
                continue
            if actor is scene.ego:
                # 不给自车创建周车滤波轨迹或利用预设的导航分支。
                track={'z':motion_measurement(actor,self.cfg)[0],'observation_dt':0.,'history_bootstrap_pending':False}
            else:
                track = self._bootstrap_navsim_history(actor,scene.time)
            if actor.kind == 'pedestrian':
                z, p = track['z'].copy(), track['p'].copy()
                output = [[*actor.position,actor.heading,float(np.linalg.norm(actor.velocity))]]
                f,q = singer_matrices(step,self.cfg.get('singer_tau_s',1.),self.cfg.get('singer_accel_std_mps2',1.5))
                ff=np.kron(np.eye(2),f);qq=np.kron(np.eye(2),q)
                for _ in times[1:]:
                    z,p=ff@z,ff@p@ff.T+qq
                    output.append([z[0],z[3],np.arctan2(z[4],z[1]),np.hypot(z[1],z[4])])
                output=np.asarray(output)
                info={'map_applied':False,'valid':True,'trajectory_source':'singer'}
            else:
                free,distance,motion=free_motion(actor,track,times,low_speed,self.motion)
                observed_tracks[actor.id]=dict(track)
                output,info=self._mapped(actor,scene,track,free,times)
                projection=info.pop('_projection',None)
                if projection is not None and actor is not scene.ego:
                    projections[actor.id]=projection
                distances[actor.id]=distance
                info['motion']=motion
                info['idm']={'leaders':[],'limited_steps':0}
                info['trajectory_source']='frenet_decay_idm' if info['map_applied'] else 'decay_free'
            # 地图先验失败不等于基础物理预测不存在；保留对象和失败原因，明确实际来源。
            info['map_valid']=bool(info.get('map_applied') and info.get('valid'))
            trajectories[actor.id],diag[actor.id]=output,info
        corridors=self._corridors(scene,participants,trajectories,projections,diag)
        # 先冻结起步证据，再同步扩展可走行程。重算沿用映射前的状态，不累计两次变道时间。
        releases=list(queue_releases(trajectories,corridors,diag,times,self.motion))
        for key,leader,ceiling in releases:
            actor,track=participants[key],observed_tracks[key]
            free,distance,motion=free_motion(actor,track,times,low_speed,self.motion,release_ceiling=ceiling)
            output,info=self._mapped(actor,scene,track,free,times)
            projection=info.pop('_projection',None)
            if projection is None:
                continue
            motion['release_leader_id']=leader
            info.update(motion=motion,idm={'leaders':[],'limited_steps':0},
                        trajectory_source='frenet_decay_idm',map_valid=True)
            trajectories[key],distances[key],projections[key],diag[key]=output,distance,projection,info
            self.tracks[key]=track
        if releases:
            corridors=self._corridors(scene,participants,trajectories,projections,diag)
        interact(trajectories,distances,corridors,diag,times,self.motion)
        for key,track in self.tracks.items():
            if key in diag and 'history_bootstrap' in track:
                diag[key]['history_bootstrap']=track['history_bootstrap']
                diag[key]['motion_observation_filter']=track['derived_motion_filter']
        trajectories.pop(scene.ego.id,None)
        diag.pop(scene.ego.id,None)
        for key,info in diag.items():
            output=trajectories[key]
            info['kinematic_valid']=bool(np.isfinite(output).all() and np.all(output[:,3]>=-1e-8))
            if not info['kinematic_valid']:
                raise ValueError(f'对象 {key} 的物理预测包含非法数值')
        # 留历史只用于再次观测滤波；从不为被遮挡对象输出当前预测。
        self.tracks={k:v for k,v in self.tracks.items() if 0<=scene.time-v['time']<=self.cfg.get('horizon_s',3.)}
        self.preparation_seconds=0.
        return PredictionBundle(scene.frame_id,scene.time,times,trajectories,actors,diag)
