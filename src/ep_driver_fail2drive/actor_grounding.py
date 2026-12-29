"""Inspect current public height evidence; never query/tick/control a world.

Only clearly below all supplied local native road surfaces is exclusion.
Unknown layers and overhead/roadside actors preserve the previous policy.
This is not a complete3D visibility or physical-grounding proof.
"""
from copy import deepcopy
import math
from .contracts import ContractError,finite
from .spatial import rigid_matrix,vector3

VERSION='public-current-clear-underworld-exclusion-1.0'


def _float32_spacing(value):
    value=abs(value)
    return max(math.ldexp(1.,-149),math.ldexp(1.,math.frexp(value)[1]-24)) if value else math.ldexp(1.,-149)


def observe_actor_height(vertices,*,source,world_id,actor_id,ego_ground_relative_height_m,public_ground_surfaces):
    if len(vertices)!=8 or any(len(point)!=3 for point in vertices):
        raise ContractError('actor height evidence requires eight current3D corners')
    corners=[[finite(value,'height corner') for value in point] for point in vertices]
    surfaces=deepcopy(public_ground_surfaces)
    ranges=[]
    center=[sum(point[i] for point in corners)/8 for i in range(3)]
    for item in surfaces:
        low,high=[finite(value,'public road height') for value in item['z_range_world_m']]
        if low>high or item.get('source') not in ('public_native_driving_cross_sections','public_nearest_height_reference_only'):
            raise ContractError('invalid public native ground-height reference')
        if item['source']=='public_nearest_height_reference_only':
            query=vector3(item.get('query_location_world_m'),'native height query location')
            if query!=tuple(center):
                raise ContractError('native height reference was not queried at the current actor XYZ center')
        ranges.append((low,high))
    interval=[min(p[2] for p in corners),max(p[2] for p in corners)]
    values=[*interval,*(value for pair in ranges for value in pair)]
    precision=2*max(_float32_spacing(value) for value in values)
    below=bool(ranges and all(any(item['source']==kind for item in surfaces) for kind in
               ('public_native_driving_cross_sections','public_nearest_height_reference_only'))
               and interval[1]<min(low for low,_ in ranges)-precision)
    band=None
    if ego_ground_relative_height_m is not None:
        band=[finite(value,'ego ground-relative height') for value in ego_ground_relative_height_m]
        if len(band)!=2 or band[0]>band[1]:raise ContractError('invalid observed ego vertical band')
    overlaps=bool(band is not None and any(interval[1]>low+band[0] and interval[0]<high+band[1]
                                         for low,high in ranges))
    return {'schema_version':VERSION,'source':deepcopy(source),'world_id':world_id,'actor_id':str(actor_id),
        'vertices_world_m':corners,'actor_z_interval_world_m':interval,
        'public_ground_surfaces':surfaces,'ego_ground_relative_height_m':band,
        'z_comparison_precision_m':precision,'clear_underworld_exclusion':below,
        'positive_local_body_height_overlap':overlaps,
        'height_status':'clear_below_all_supplied_local_native_surfaces' if below else 'not_excluded_height_unknown',
        'limitation':'local_public_height_evidence_only;not_complete_multilayer_visibility_or_3D_collision_proof'}


def validate_actor_height(evidence,vertices,*,source,world_id,actor_id,raw_actor=None):
    if (evidence.get('schema_version')!=VERSION or evidence.get('source')!=source
            or evidence.get('world_id')!=world_id or evidence.get('actor_id')!=str(actor_id)):
        raise ContractError('actor height evidence is not bound to its current world/source/actor')
    if raw_actor is not None:
        matrix=rigid_matrix(raw_actor['pose']['matrix']);box=raw_actor['bounding_box']
        center=vector3(box['center_actor_m']);extent=vector3(box['extent_m'])
        pitch,yaw,roll=[math.radians(finite(box.get('rotation_deg',{}).get(key,0.),'box rotation'))
                        for key in ('pitch','yaw','roll')]
        cp,sp,cy,sy,cr,sr=math.cos(pitch),math.sin(pitch),math.cos(yaw),math.sin(yaw),math.cos(roll),math.sin(roll)
        rotation=((cp*cy,cy*sp*sr-sy*cr,-cy*sp*cr-sy*sr),
                  (cp*sy,sy*sp*sr+cy*cr,-sy*sp*cr+cy*sr),(sp,-cp*sr,cp*cr))
        expected=[]
        for x in (-1.,1.):
            for y in (-1.,1.):
                for z in (-1.,1.):
                    local=[center[i]+sum(rotation[i][j]*sign*extent[j]
                             for j,sign in enumerate((x,y,z))) for i in range(3)]
                    expected.append([sum(matrix[i][j]*local[j] for j in range(3))+matrix[i][3] for i in range(3)])
        precision=2*max(_float32_spacing(abs(v)) for point in expected+list(vertices) for v in point)*math.sqrt(3.)
        matches=[min(range(len(vertices)),key=lambda j:math.dist(point,vertices[j])) for point in expected]
        if len(set(matches))!=8 or any(math.dist(point,vertices[j])>precision for point,j in zip(expected,matches)):
            raise ContractError('height corners differ from the frozen actor pose and physical box')
    actual=observe_actor_height(vertices,source=source,world_id=world_id,actor_id=actor_id,
        ego_ground_relative_height_m=evidence['ego_ground_relative_height_m'],
        public_ground_surfaces=evidence['public_ground_surfaces'])
    if evidence!=actual:raise ContractError('actor height exclusion differs from its current corner/native-height evidence')
    return actual
