"""可选开发图。只读取最终仲裁后的轨迹，独立于模型输入及评分。"""
import numpy as np
from PIL import Image, ImageDraw

from nine_grid.geometry import rectangle_corners, world_to_ego


COLORS = {"KEEP_LANE":"#87909e", "CHANGE_LEFT":"#2875dc", "CHANGE_RIGHT":"#e88619",
          "SEMANTIC":"#9b47ce", "FINAL":"#14954d"}


def draw_candidates(scene, stages, final, destination):
    image = Image.new("RGB", (720, 840), "#fbfcfd")
    draw = ImageDraw.Draw(image)
    ego = scene.ego
    # 每帧固定比例，长轨迹自动缩小。上方为车辆前进方向，左侧为车身左方。
    candidates = [item for stage in stages for item in stage.candidates]
    extent = np.abs(world_to_ego(np.vstack([p.states[:,:2] for p in candidates+[final]]),ego)).max(axis=0)
    scale = min(20., 640./max(1.,extent[0]), 335./max(1.,extent[1]))

    def pixels(points):
        xy = world_to_ego(np.asarray(points)[:,:2], ego)
        return [tuple(p) for p in np.array([360.,735.])-xy[:,::-1]*scale]

    for lane in scene.lanes:
        draw.line(pixels(lane.center), fill="#dde3e8")
        for edge in lane.boundaries:
            draw.line(pixels(edge["points"]), fill="#ccd3db" if edge.get("crossable") else "#7f909e")
    for actor in scene.actors+[ego]:
        draw.polygon(pixels(rectangle_corners(actor.position,actor.heading,actor.length,actor.width)),
                     fill="#495263" if actor is ego else "#bdc5cf")
    seen = set()
    markers = []
    for item in candidates:
        data = item.diagnostics
        if data["candidate_id"] in seen:
            continue
        seen.add(data["candidate_id"])
        kind = data["lateral_behavior"] if data["source"] == "base_pdm" else "SEMANTIC"
        points = pixels(item.states)
        draw.line(points, fill=COLORS[kind], width=2)
        markers.append((*points[-1], COLORS[kind]))
    for x,y,color in markers:
        draw.ellipse((x-4,y-4,x+4,y+4),fill=color)
    draw.line(pixels(final.states), fill=COLORS["FINAL"], width=5)
    draw.rectangle((0,0,719,55), fill="white")
    for index, (name, color) in enumerate(COLORS.items()):
        x = index*143+10
        draw.line((x,16,x+18,16), fill=color, width=4)
        draw.text((x+22,9), name, fill="#283442")
    stats = final.diagnostics["pdm"]
    draw.text((10,33), f"{scene.time:.2f}s   {stats['selected_id']}   {stats['selected_lateral_behavior']}"
                       f"   target {stats['selected_target_lane_id']}   v x {stats['selected_speed_fraction']:.2f}"
                       f"   score {stats['stage_score']:.4f}", fill="#283442")
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
