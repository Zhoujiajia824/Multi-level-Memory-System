import numpy as np
from shapely.geometry import MultiPolygon, Polygon

def iter_polygons(geometry):
    """只遍历面分量，点、线接触没有占据面积，面内孔洞保持不变。"""
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
    elif geometry.geom_type in ("MultiPolygon", "GeometryCollection"):
        for part in geometry.geoms:
            yield from iter_polygons(part)


def polygonal_part(geometry):
    """从道路裁剪结果取全部面。无面时返回空面，交由调用方检查。"""
    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry
    # 两个区域可能在别处仅边界相切。不能用凸包、扩边或选最大面替代原区域。
    parts = list(iter_polygons(geometry))
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def lane_speed_limits(scene, maximum):
    """冻结本帧有序导航与同路段邻道限速，排除路口相交的无关分支。"""
    import shapely
    initial = min(maximum, float(scene.rules.get("speed_limit", maximum)))
    ids = set(scene.route_lane_ids) | {scene.ego.lane_id}
    for lane in scene.lanes:
        if lane.id in scene.route_lane_ids or lane.id == scene.ego.lane_id:
            ids.update((lane.left,lane.right))
    limits = [(lane,min(maximum,float(lane.speed_limit))) for lane in scene.lanes
              if lane.id in ids and lane.speed_limit is not None and lane.speed_limit>0]
    regions = []
    if any(value!=initial for _,value in limits):
        for lane,value in limits:
            poly=Polygon(lane.polygon)
            shapely.prepare(poly)
            regions.append((poly,min(initial,value) if lane.id==scene.ego.lane_id else value))

    def at(world_xy):
        if not regions:
            return np.full(len(world_xy),initial)
        result=np.full(len(world_xy),np.inf)
        for region,value in regions:
            mask=shapely.intersects_xy(region,world_xy[:,0],world_xy[:,1])
            result[mask]=np.minimum(result[mask],value)
        return np.where(np.isfinite(result),result,initial)
    return at
