# -*- coding: utf-8 -*-
"""Read one Fail2Drive run without connecting to CARLA or modifying artifacts."""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
from pathlib import Path
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
MAX_JSON_BYTES = 32*1024*1024
MODEL_TEXT_LIMIT = 200000
MODE_NAMES = {"mpc_iterate":"MPC轨迹","initialization":"观测初始化"}
GROUP_NAMES = {"A_base":"A：纯基础规划","B_model":"B：模型引导",
               "C0_reflection":"C0：无记忆反思","C_memory":"C：经验反思"}


def _finite(value):
    import math
    return value if type(value) in (int,float) and math.isfinite(value) else None


class RunArchive:
    def __init__(self, run_dir, *, workspace=ROOT):
        self.workspace = Path(workspace).resolve()
        self.root = Path(run_dir).resolve()
        if not any(self.root.is_relative_to(self.workspace/name) and self.root!=self.workspace/name
                   for name in ("test","output")):
            raise ValueError("请选择本代码仓库test/或output/中的单轮运行目录")

    def checked(self, value):
        path = Path(value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("资源不属于指定运行目录")
        return path

    def read_json(self, path):
        try:
            path = self.checked(path)
            if not path.is_file() or path.stat().st_size>MAX_JSON_BYTES:
                return None
            value = json.loads(path.read_text(encoding="utf-8"),parse_constant=lambda _:None)
            return value if isinstance(value,dict) else None
        except (OSError,ValueError,UnicodeError):
            return None

    def tail(self, path, *, limit=12):
        try:
            path = self.checked(path)
            with path.open("rb") as stream:
                size = stream.seek(0,2)
                stream.seek(max(0,size-4*1024*1024))
                data = stream.read()
            if size>len(data):
                data = data.partition(b"\n")[2]
            rows=[]
            for line in reversed(data.splitlines()):
                try:
                    row=json.loads(line.decode("utf-8"),parse_constant=lambda _:None)
                    if isinstance(row,dict): rows.append(row)
                except (ValueError,UnicodeError):
                    continue
                if len(rows)>=limit: break
            return list(reversed(rows))
        except (OSError,ValueError):
            return []

    def children(self, path, *, numeric=False):
        try:
            path=self.checked(path)
            values=[Path(entry.path) for entry in os.scandir(path)
                    if entry.is_dir(follow_symlinks=False) and (not numeric or entry.name.isdecimal())]
            return sorted(values,key=lambda value:int(value.name) if numeric else value.name)
        except (OSError,ValueError):
            return []

    def agent_root(self):
        runs=self.children(self.root/"agent_runs")
        if len(runs)>1:
            raise ValueError("该目录包含多条路线，请指定单轮运行目录")
        return runs[0] if runs else self.root

    def latest_state(self, agent):
        for folder in reversed(self.children(agent/"camera_frames",numeric=True)[-3:]):
            value=self.read_json(folder/"current_observed_state.json") or self.read_json(folder/"raw_scene_observation.json")
            if value: return value
        return None

    def image_asset(self, agent, value):
        if not isinstance(value,str) or "://" in value or ".." in Path(value).parts:
            return None
        raw=Path(value)
        candidates=[raw] if raw.is_absolute() else [agent/"pipeline"/raw,self.root/raw]
        for candidate in candidates:
            try:
                path=self.checked(candidate)
                if (path.is_relative_to(agent/"pipeline"/"captures") and path.is_file()
                        and path.suffix.lower() in (".png",".jpg",".jpeg")):
                    return path
            except (OSError,ValueError):
                pass
        return None

    def media(self):
        agent=self.agent_root()
        result={}
        for name,file in (("live",agent/"live.jpg"),("video",agent/"video.mp4")):
            try:
                path=self.checked(file)
                if path.is_file(): result[name]=path
            except (OSError,ValueError):
                pass
        latest=self.read_json(agent/"pipeline"/"latest.json") or {}
        assets=latest.get("assets") or {}
        for name,key in (("bev","bev"),("goal","goal_overlay_png")):
            path=self.image_asset(agent,assets.get(key))
            if path: result[name]=path
        for folder in reversed(self.children(agent/"pipeline"/"captures",numeric=True)[-3:]):
            if "bev" not in result:
                for name in ("bev.png",):
                    path=self.image_asset(agent,str(folder/name))
                    if path: result["bev"]=path; break
                if "bev" not in result:
                    for path in sorted(folder.glob("*_bev.png")):
                        selected=self.image_asset(agent,str(path))
                        if selected: result["bev"]=selected; break
            if "goal" not in result:
                selected=self.image_asset(agent,str(folder/"goal_overlay.png"))
                if selected: result["goal"]=selected
            if "bev" in result and "goal" in result: break
        return result

    def official(self, launch):
        tag=str(launch.get("route_id", "")).zfill(4)
        paths=[self.root/"res"/(tag+"_res.json")] if tag.strip("0") else []
        try:
            paths+=sorted((self.root/"res").glob("*_res.json"))
        except OSError:
            pass
        paths=list(dict.fromkeys(paths))
        present=[(path,self.read_json(path)) for path in paths]
        present=[(path,value) for path,value in present if value is not None]
        if len(present)>1:
            return {"available":False,"completed":False,"message":"发现多份官方结果，请选择单轮目录"}
        if not present:
            return {"available":False,"completed":False,"message":"官方结果尚未生成"}
        value=present[0][1]
        records=(value.get("_checkpoint") or {}).get("records") or []
        if len(records)!=1 or not isinstance(records[0],dict):
            return {"available":False,"completed":False,"message":"官方结果正在更新，尚无唯一完整记录"}
        record=records[0]
        status=str(record.get("status", ""))
        scores=record.get("scores") or {}
        penalties=[]
        for key,events in (record.get("infractions") or {}).items():
            if events:
                penalties.append({"type":str(key),"count":len(events) if isinstance(events,list) else None,"events":events})
        return {"available":True,"completed":status.lower()=="completed","status":status,
            "entry_status":value.get("entry_status"),"route_completion":_finite(scores.get("score_route")),
            "driving_score":_finite(scores.get("score_composed")),"penalty_factor":_finite(scores.get("score_penalty")),
            "penalties":penalties,"message":"官方已确认完成路线" if status.lower()=="completed" else "尚未获官方完成确认",
            "route_id":record.get("route_id")}

    @staticmethod
    def model_view(event):
        if not event: return None
        answer=event.get("answer")
        accepted=isinstance(answer,dict)
        structured=answer.get("model_output") if accepted else None
        if not isinstance(structured,dict):
            structured={}
        explanation=answer.get("explanation") or {} if accepted else {}
        raw=event.get("raw") or (answer.get("raw") if accepted else "") or ""
        raw=str(raw)
        return {"frame_id":event.get("frame_id"),"time":event.get("time"),"role":event.get("role"),
            "accepted":accepted,"scene":structured.get("scene") or {"description":explanation.get("情境"),"reason":explanation.get("依据")},
            "decision":structured.get("decision") or {},"attention":structured.get("attention") or (answer.get("attention") if accepted else []) or [],
            "local_goal":structured.get("local_goal") or (answer.get("local_goal") if accepted else {}) or {},
            "error":event.get("error"),"wall_seconds":event.get("wall_seconds"),
            "raw":raw[:MODEL_TEXT_LIMIT],"raw_truncated":len(raw)>MODEL_TEXT_LIMIT}

    def snapshot(self):
        agent=self.agent_root()
        launch=self.read_json(self.root/"launch.json") or {}
        latest=self.read_json(agent/"pipeline"/"latest.json") or {}
        state=self.latest_state(agent) or {}
        controls=self.tail(agent/"execution_audit.jsonl",limit=20)
        command=next((row for row in reversed(controls) if row.get("kind") in
                     ("planner_control_returned_to_official_manager","initialization_not_planning")),{})
        receipt=next((row for row in reversed(controls) if row.get("kind")=="actual_next_frame_receipt"),{})
        output=self.tail(agent/"pipeline"/"model_outputs.jsonl",limit=16)
        decision=next((row for row in reversed(output) if row.get("role")=="fast"),None)
        reflection=next((row for row in reversed(output) if row.get("role")=="reflection"),None)
        reflection_events=self.tail(agent/"pipeline"/"reflection.jsonl",limit=16)
        reflection_status=next((row for row in reversed(reflection_events)
            if reflection and row.get("frame_id")==reflection.get("frame_id")),{})
        quality=latest.get("quality")
        if not isinstance(quality,dict):
            values=self.tail(agent/"pipeline"/"quality.jsonl",limit=1)
            quality=(values[-1].get("selected") or {}) if values else {}
        plan=latest.get("plan") or {}
        mode=(command.get("execution_mode") or (plan.get("diagnostics") or {}).get("execution_mode")
              or ("initialization" if command.get("kind")=="initialization_not_planning" else None))
        motion=state.get("ego_motion") or {}
        source=state.get("source") or {}
        time_s=None
        if _finite(source.get("world_elapsed_s")) is not None and _finite(source.get("episode_start_elapsed_s")) is not None:
            time_s=source["world_elapsed_s"]-source["episode_start_elapsed_s"]
        official=self.official(launch)
        operation=self.read_json(self.root/"operational_receipt.json") or {}
        finalized=(operation.get("schema_version")=="fail2drive-operational-receipt-1.0"
            and operation.get("classified_after_cleanup") is True
            and operation.get("classification") in ("completed","interrupted","operational_failure"))
        ended=(agent/"agent_cleanup.json").is_file() or finalized
        if finalized and operation["classification"]=="operational_failure": stage="本轮接入或收尾失败"
        elif finalized and operation["classification"]=="interrupted": stage="本轮已中止"
        elif official["completed"]: stage="官方已完成"
        elif official.get("status", "").lower().startswith(("failed","crashed","rejected")): stage="本轮未完成"
        elif ended: stage="本轮已结束，等待官方结算" if not official["available"] else "本轮已结束，未获完成确认"
        elif state: stage="运行中／等待下一仿真帧"
        else: stage="等待实验生成画面"
        media=self.media()
        media_urls={key:"/media/"+key+"?v="+str(path.stat().st_mtime_ns) for key,path in media.items()}
        recording=self.read_json(agent/"video_recording.json") or {}
        failures=self.tail(agent/"pipeline"/"failures.jsonl",limit=1)
        failure=failures[-1] if failures else None
        if failure is None and finalized and operation["classification"]=="operational_failure":
            result=operation.get("official_result") or {}
            failure={"kind":"operational_failure","error":result.get("route_status") or
                "评测或收尾未完成，请检查本轮启动日志与清理回执"}
        return {"title":"Fail2Drive 路线 "+str(launch.get("route_id",agent.name)),
            "execution_group":GROUP_NAMES.get(launch.get("execution_mode"),launch.get("execution_mode") or ""),
            "stage":stage,"ended":ended,"source_frame":source.get("world_frame"),"simulation_time_s":time_s,
            "speed_mps":_finite(motion.get("speed_mps")),"mode":mode,"mode_name":MODE_NAMES.get(mode,mode or "等待规划"),
            "plan_source":latest.get("source"),
            "command":command.get("command"),"actual_control":receipt.get("reported_control"),
            "actual_control_verified":receipt.get("applied_control_match") is True,
            "quality":quality.get("score") if quality.get("valid") is True else None,
            "quality_valid":quality.get("valid") is True,"official":official,"media":media_urls,
            "video_ready":recording.get("playback_verified") is True and "video" in media,
            "video_frames":recording.get("decoded_frames"),"decision":self.model_view(decision),
            "reflection":self.model_view(reflection),
            "reflection_event":{key:reflection_status.get(key) for key in
                ("frame_id","time","triggered","selected","trigger","first_score","selection_reason","error","candidate_error")},
            "failure":failure}


PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fail2Drive运行查看器</title><style>
*{box-sizing:border-box}body{margin:0;background:#f1f5fa;color:#172b46;font:15px system-ui,"Microsoft YaHei",sans-serif}header{background:#142b48;color:white;padding:22px 30px}header h1{font-size:24px;margin:0 0 8px}header p{margin:0;color:#c4d2e4}main{max-width:1760px;margin:auto;padding:22px}.metrics{display:grid;grid-template-columns:repeat(6,1fr);gap:12px}.card{background:white;border:1px solid #dbe4f0;border-radius:12px;padding:18px;margin-bottom:18px;overflow:hidden}.metrics .card{margin-bottom:0;padding:14px}.label,.muted{color:#61758e}.value{display:block;font-size:23px;font-weight:650;margin-top:8px}.row{display:grid;grid-template-columns:1.65fr 1fr;gap:18px;margin-top:18px}.models{display:grid;grid-template-columns:1fr 1fr;gap:18px}.card h2{font-size:19px;margin:0 0 12px}.card h3{font-size:15px;margin:18px 0 6px}.picture{background:#e8edf5;border-radius:8px;min-height:180px;display:grid;place-items:center;overflow:hidden}.picture img{width:100%;height:auto;display:block}.waiting{padding:30px;color:#63758e;text-align:center}.note{line-height:1.7;color:#61758e;font-size:13px}.bad{color:#b12f35}.good{color:#18704a}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:330px;overflow:auto;background:#f3f6fa;border-radius:7px;padding:12px;font-size:13px}details{margin-top:14px}summary{cursor:pointer;color:#4b6380}p{line-height:1.65;margin:6px 0}.item{padding:8px 0;border-bottom:1px solid #e7edf4}video{width:100%;max-height:700px;background:#142b48;border-radius:8px}.small{font-size:13px}#error{display:none}.status{font-size:15px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{text-align:left;padding:8px;border-bottom:1px solid #e6edf5}@media(max-width:950px){.metrics{grid-template-columns:repeat(3,1fr)}.row,.models{grid-template-columns:1fr}main{padding:12px}}
</style><header><h1 id="title">Fail2Drive运行查看器</h1><p><span id="group"></span>　<span id="stage">等待实验生成画面</span></p></header><main>
<div id="error" class="card bad"></div><section class="metrics">
<div class="card"><span class="label">仿真时间</span><span class="value" id="sim">—</span></div><div class="card"><span class="label">实际车速</span><span class="value" id="speed">—</span></div>
<div class="card"><span class="label">规划执行状态</span><span class="value status" id="mode">等待规划</span></div><div class="card"><span class="label">官方路线完成率 RC</span><span class="value" id="rc">待结算</span></div>
<div class="card"><span class="label">官方违规系数</span><span class="value" id="penalty">待结算</span></div><div class="card"><span class="label">官方驾驶分 DS</span><span class="value" id="ds">待结算</span></div></section>
<section class="row"><div class="card"><h2>第三人称实时画面</h2><div class="picture" id="live"></div><p class="note" id="source">按实际仿真帧更新；等待规划或模型时，画面会暂停。</p></div>
<div class="card"><h2>最近的BEV与规划引导</h2><div class="picture" id="bev"></div><p class="note" id="planSource"></p><details><summary>查看局部引导点叠加图</summary><div class="picture" id="goal"></div></details></div></section>
<section class="models"><div class="card"><h2>决策模型</h2><div id="decision"></div></div><div class="card"><h2>反思模型</h2><div id="reflection"></div></div></section>
<section class="row"><div class="card"><h2>官方结算与扣分</h2><p id="officialStatus"></p><div id="infractions"></div><p class="note">以上为官方路线结果。内部候选质量与实际路线成功分别记录；开发中断和部分结果不计作成功。</p></div>
<div class="card"><h2>执行与内部候选质量</h2><p id="control"></p><p id="quality"></p><p id="failure" class="bad"></p><p class="note">停车保持由实际轨迹控制意图决定。</p></div></section>
<section class="card"><h2>本轮录像</h2><p id="videoWait" class="note">录像结束并通过检查后，可在这里播放。</p><video id="video" controls preload="metadata" hidden></video></section>
</main><script>
const el=id=>document.getElementById(id);const put=(id,value)=>{el(id).textContent=value??''};
const fmt=(value,d=2)=>typeof value==='number'&&Number.isFinite(value)?value.toFixed(d):'—';
const action=(value)=>{if(!value)return '未提供';return [value.action,value.reason].filter(Boolean).join('：')};
function picture(id,url){const box=el(id);let image=box.querySelector('img');if(!url){box.replaceChildren();const wait=document.createElement('div');wait.className='waiting';wait.textContent='等待生成画面';box.append(wait);return}if(!image){image=document.createElement('img');image.alt=id==='live'?'CARLA实时归档画面':'规划场景图';box.replaceChildren(image)}if(image.dataset.source!==url){image.dataset.source=url;image.src=url}}
function paragraph(box,title,value){if(value===undefined||value===null||value==='')return;const h=document.createElement('h3');h.textContent=title;const p=document.createElement('p');p.textContent=typeof value==='string'?value:JSON.stringify(value,null,2);box.append(h,p)}
function model(id,data){const box=el(id);box.replaceChildren();if(!data){const p=document.createElement('p');p.className='muted';p.textContent=id==='reflection'?'尚未触发反思':'本组未调用模型，或正在等待输出';box.append(p);return}const stamp=document.createElement('p');stamp.className='note';stamp.textContent='对应仿真 '+fmt(data.time)+' s；'+(data.accepted?'输出已解析':'输出未被接纳');box.append(stamp);if(data.accepted){paragraph(box,'场景理解',data.scene?.description);paragraph(box,'判断依据',data.scene?.reason);paragraph(box,'横向决策',action(data.decision?.lateral));paragraph(box,'纵向决策',action(data.decision?.longitudinal));paragraph(box,'关注对象',data.attention.length?data.attention.map((item,i)=>(i+1)+'. '+item.id+'：'+(item.reason||'')).join('\n'):'无额外关注对象');const goal=data.local_goal||{};paragraph(box,'局部通过目标','沿参考前进 '+fmt(goal.delta_s_m)+' m，横向偏移 '+fmt(goal.d_m)+' m（左正右负）');paragraph(box,'目标依据',goal.reason)}if(data.error){const error=document.createElement('p');error.className='bad';error.textContent='未接纳原因：'+(data.error.message||JSON.stringify(data.error));box.append(error)}if(data.raw){const details=document.createElement('details');const summary=document.createElement('summary');summary.textContent=data.accepted?'查看模型原文':'查看失败原文';const pre=document.createElement('pre');pre.textContent=data.raw+(data.raw_truncated?'\n（原文较长，此处只显示开头部分）':'');details.append(summary,pre);box.append(details)}}
const penaltyNames={collisions_pedestrian:'行人碰撞',collisions_vehicle:'车辆碰撞',collisions_layout:'固定物体碰撞',red_light:'红灯',stop_infraction:'停车标志',outside_route_lanes:'驶出车道',route_dev:'路线偏离',route_timeout:'路线超时',vehicle_blocked:'车辆阻塞',min_speed_infractions:'低速扣分',scenario_timeouts:'场景超时'};
let polling=false;async function update(){if(polling)return;polling=true;try{const response=await fetch('/api/status',{cache:'no-store'});const data=await response.json();if(!response.ok)throw new Error(data.error||'暂时无法读取运行目录');el('error').style.display='none';put('title',data.title);put('group',data.execution_group);put('stage',data.stage);put('sim',data.simulation_time_s===null?'—':fmt(data.simulation_time_s)+' s');put('speed',data.speed_mps===null?'初始化／未知':fmt(data.speed_mps*3.6)+' km/h');put('mode',data.mode_name);const official=data.official;put('rc',official.route_completion===null||official.route_completion===undefined?'待结算':fmt(official.route_completion)+'%');put('penalty',official.penalty_factor===null||official.penalty_factor===undefined?'待结算':fmt(official.penalty_factor,4));put('ds',official.driving_score===null||official.driving_score===undefined?'待结算':fmt(official.driving_score));picture('live',data.media.live);picture('bev',data.media.bev);picture('goal',data.media.goal);put('source','最近完整状态帧：'+(data.source_frame??'等待')+'。按实际仿真帧更新；等待规划或模型时，画面会暂停。');const ps=data.plan_source;put('planSource',ps?'最近规划对应仿真 '+fmt(ps.world_elapsed_s-ps.episode_start_elapsed_s)+' s，源帧 '+ps.world_frame+'；BEV按语义周期更新。':'等待规划与BEV');model('decision',data.decision);model('reflection',data.reflection);if(data.reflection&&data.reflection_event.frame_id===data.reflection.frame_id){paragraph(el('reflection'),'规划采用情况',data.reflection_event.selected?'已采用反思修正':'保留首轮规划')}put('officialStatus',official.message+(official.status?'（'+official.status+'）':''));el('officialStatus').className=official.completed?'good':'';const penalties=el('infractions');penalties.replaceChildren();if(!official.available){penalties.textContent='尚无正式结算，当前画面与内部指标仅用于观察运行。'}else if(!official.penalties.length){penalties.textContent='当前官方记录没有列出扣分事件。'}else for(const item of official.penalties){const details=document.createElement('details');const summary=document.createElement('summary');summary.textContent=(penaltyNames[item.type]||item.type)+(item.count!==null?'：'+item.count+'项':'');const pre=document.createElement('pre');pre.textContent=typeof item.events==='string'?item.events:JSON.stringify(item.events,null,2);details.append(summary,pre);penalties.append(details)}const control=data.actual_control||data.command;put('control',control?(data.actual_control_verified?'已核验的实际踏板':'最近返回的控制')+'：油门 '+fmt(control.throttle,3)+'，刹车 '+fmt(control.brake,3)+'，转向 '+fmt(control.steer,3):'等待控制记录');put('quality',data.quality_valid?'内部候选质量 q：'+fmt(data.quality,3)+'（不是官方驾驶分）':'内部候选质量尚不可评分');put('failure',data.failure?'最近运行异常：'+data.failure.error:'');const video=el('video');if(data.video_ready){video.hidden=false;el('videoWait').hidden=true;if(!video.getAttribute('src'))video.src=data.media.video}else{video.hidden=true;el('videoWait').hidden=false}}catch(error){put('error','读取暂不可用：'+error.message);el('error').style.display='block'}finally{polling=false}}update();setInterval(update,500);
</script></html>'''


def byte_range(value, size):
    if value is None: return None
    match=re.fullmatch(r"bytes=(\d*)-(\d*)",value)
    if not match or size<=0 or not any(match.groups()): raise ValueError("invalid range")
    a,b=match.groups()
    if not a:
        count=int(b)
        if count<=0: raise ValueError("invalid suffix")
        return max(0,size-count),size-1
    start=int(a); end=min(size-1,int(b)) if b else size-1
    if start>=size or end<start: raise ValueError("unsatisfiable range")
    return start,end


def make_handler(archive):
    class Handler(BaseHTTPRequestHandler):
        protocol_version="HTTP/1.1"

        def log_message(self,*args):
            pass

        def send_headers(self,code,kind,length,extra=None):
            self._response_started=True
            self.send_response(code)
            for key,value in {"Content-Type":kind,"Content-Length":str(length),"Cache-Control":"no-store",
                "X-Content-Type-Options":"nosniff","X-Frame-Options":"DENY","Cross-Origin-Resource-Policy":"same-origin",
                "Content-Security-Policy":"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self'; media-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",**(extra or {})}.items():
                self.send_header(key,value)
            self.end_headers()

        def data(self,code,value,kind="application/json; charset=utf-8",head=False):
            encoded=value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False,allow_nan=False).encode("utf-8")
            self.send_headers(code,kind,len(encoded))
            if not head: self.wfile.write(encoded)

        def dispatch(self,head=False):
            self._response_started=False
            try:
                host=self.headers.get("Host","").split(":",1)[0]
                if host not in ("127.0.0.1","localhost") or self.headers.get("Sec-Fetch-Site")=="cross-site":
                    return self.data(403,{"error":"仅允许本机访问"},head=head)
                path=unquote(urlsplit(self.path).path)
                if "\\" in path or "\x00" in path or ".." in path.split("/"):
                    return self.data(403,{"error":"不允许的资源路径"},head=head)
                if path=="/": return self.data(200,PAGE.encode("utf-8"),"text/html; charset=utf-8",head)
                if path=="/api/status": return self.data(200,archive.snapshot(),head=head)
                if not path.startswith("/media/") or path[len("/media/"):] not in ("live","bev","goal","video"):
                    return self.data(404,{"error":"资源尚未生成"},head=head)
                selected=archive.media().get(path[len("/media/"):])
                if selected is None: return self.data(404,{"error":"资源尚未生成"},head=head)
                selected=archive.checked(selected)
                with selected.open("rb") as stream:
                    # Atomic live.jpg replacement must not mix the old file's
                    # length with a newly opened image from the next frame.
                    size=os.fstat(stream.fileno()).st_size
                    try:
                        interval=byte_range(self.headers.get("Range"),size)
                    except ValueError:
                        self.send_headers(416,"text/plain",0,{"Content-Range":"bytes */"+str(size)})
                        return
                    start,end=interval if interval is not None else (0,size-1)
                    length=max(0,end-start+1)
                    extra={"Accept-Ranges":"bytes"}
                    if interval is not None: extra["Content-Range"]=f"bytes {start}-{end}/{size}"
                    kind=mimetypes.guess_type(selected.name)[0] or "application/octet-stream"
                    self.send_headers(206 if interval is not None else 200,kind,length,extra)
                    if head: return
                    stream.seek(start)
                    remaining=length
                    while remaining:
                        block=stream.read(min(256*1024,remaining))
                        if not block: break
                        self.wfile.write(block);remaining-=len(block)
            except (BrokenPipeError,ConnectionResetError):
                pass
            except ValueError as exc:
                self.data(400,{"error":str(exc)},head=head)
            except OSError:
                if self._response_started: self.close_connection=True
                else: self.data(404,{"error":"资源正在更新，请稍后刷新"},head=head)
            except Exception:
                if self._response_started: self.close_connection=True
                else: self.data(500,{"error":"运行记录正在更新或格式不可读，请稍后刷新"},head=head)

        def do_GET(self): self.dispatch()
        def do_HEAD(self): self.dispatch(head=True)
    return Handler


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--host",choices=["127.0.0.1"],default="127.0.0.1")
    parser.add_argument("--port",type=int,default=39080)
    args=parser.parse_args(argv)
    if not 1<=args.port<=65535: parser.error("端口必须位于1至65535")
    try:
        archive=RunArchive(args.run_dir)
        server=ThreadingHTTPServer((args.host,args.port),make_handler(archive))
        server.daemon_threads=True
        server.block_on_close=False
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    print(f"Fail2Drive查看器：http://127.0.0.1:{args.port}/",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__=="__main__": raise SystemExit(main())
