"""Current native-lane OpenDRIVE speed limits, with explicit units and evidence.

No simulator mutation, nearest-road reassignment, benchmark speed table or
hidden scenario information is used. The SDK's vehicle-state value remains
available as an explicitly unconfirmed fallback when the map is ambiguous.
"""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
import hashlib
import io
import math
import operator
import xml.etree.ElementTree as ET

from .contracts import ContractError

VERSION='fail2drive-public-speed-limit-1.0'
_UNIT_TO_MPS={'m/s':1.,'km/h':1/3.6,'kmh':1/3.6,'mph':.44704}


def _number(value):
    if isinstance(value,bool):return None
    try:value=float(value)
    except (TypeError,ValueError,OverflowError):return None
    return value if math.isfinite(value) else None


def _record(element,*,start_s,kind,extra=None):
    speed=element.find('speed') if kind=='road_type_speed' else element
    raw_max=None if speed is None else speed.get('max')
    raw_unit=None if speed is None else speed.get('unit')
    value=_number(raw_max);unit='' if raw_unit is None else raw_unit.strip().lower()
    factor=_UNIT_TO_MPS.get(unit)
    selected={'kind':kind,'record_road_s_m':start_s,'maximum_raw':raw_max,'unit_raw':raw_unit,
              'unit_normalized':unit,'valid':False,'speed_limit_mps':None,**(extra or {})}
    if speed is None:selected['reason']='active_road_type_has_no_explicit_speed'
    elif value is None or value<=0:selected['reason']='speed_maximum_not_finite_positive'
    elif factor is None:selected['reason']='speed_unit_missing_or_unknown'
    elif not math.isfinite(value*factor):selected['reason']='converted_speed_not_finite'
    else:selected.update(valid=True,speed_limit_mps=value*factor,reason='explicit_unit_conversion')
    return selected


def _active(records,s):
    available=[r for r in records if r['record_road_s_m']<=s]
    if not available:return None,None
    start=max(r['record_road_s_m'] for r in available)
    matches=[r for r in available if r['record_road_s_m']==start]
    if len(matches)!=1:return None,'duplicate_active_speed_record'
    return matches[0],None


class PublicSpeedLimits:
    """Parse one actual map once; resolve by exact native identity and station."""
    def __init__(self,xml_text,*,map_name=None):
        self.map_name=str(map_name) if map_name is not None else None
        self.map_xml_sha256=None;self.parse_error=None;self.roads={}
        try:
            if not isinstance(xml_text,str) or not xml_text.strip():
                raise ValueError('OpenDRIVE text unavailable')
            self.map_xml_sha256=hashlib.sha256(xml_text.encode('utf8')).hexdigest()
            for _,road in ET.iterparse(io.StringIO(xml_text),events=('end',)):
                if road.tag!='road':continue
                identity=int(road.attrib['id']);length=_number(road.get('length'))
                if identity in self.roads:raise ValueError('duplicate native road identity')
                if length is None or length<=0:raise ValueError('invalid road length')
                types=[]
                for node in road.findall('type'):
                    start=_number(node.get('s'))
                    if start is None or not 0<=start<=length:raise ValueError('invalid road type station')
                    types.append(_record(node,start_s=start,kind='road_type_speed',
                        extra={'road_type':node.get('type'),'road_type_s_raw':node.get('s')}))
                sections=[]
                for index,node in enumerate(road.findall('./lanes/laneSection')):
                    start=_number(node.get('s'))
                    if start is None or not 0<=start<length:raise ValueError('invalid lane section station')
                    if sections and start<=sections[-1]['start_s_m']:raise ValueError('nonincreasing lane sections')
                    lanes={}
                    for lane in node.findall('./left/lane')+node.findall('./center/lane')+node.findall('./right/lane'):
                        lane_id=int(lane.attrib['id'])
                        if lane_id in lanes:raise ValueError('duplicate native lane identity')
                        records=[]
                        for speed in lane.findall('speed'):
                            offset=_number(speed.get('sOffset'))
                            if offset is None or offset<0:raise ValueError('invalid lane speed offset')
                            records.append(_record(speed,start_s=start+offset,kind='lane_speed',
                                extra={'lane_s_offset_m':offset,'lane_s_offset_raw':speed.get('sOffset'),
                                    'section_start_s_m':start,'section_start_s_raw':node.get('s')}))
                        lanes[lane_id]={'type':lane.get('type'),'records':records}
                    sections.append({'index':index,'start_s_m':start,'lanes':lanes})
                for index,section in enumerate(sections):
                    section['end_s_m']=sections[index+1]['start_s_m'] if index+1<len(sections) else length
                    for lane in section['lanes'].values():
                        if any(r['record_road_s_m']>=section['end_s_m'] for r in lane['records']):
                            raise ValueError('lane speed offset outside its own section')
                self.roads[identity]={'length_m':length,'types':types,'sections':sections}
                road.clear()
            if not self.roads:raise ValueError('OpenDRIVE contains no native roads')
        except (ET.ParseError,ValueError,KeyError,TypeError) as exc:
            self.roads={};self.parse_error=type(exc).__name__+': '+str(exc)

    @classmethod
    def from_carla_map(cls,map_obj):
        name=getattr(map_obj,'name',None)
        try:text=map_obj.to_opendrive()
        except Exception as exc:
            result=cls('',map_name=name);result.parse_error='map_to_opendrive_unavailable: '+str(exc)[:500]
            return result
        return cls(text,map_name=name)

    def resolve(self,waypoint,*,sdk_speed_limit_kmh,source=None,forward_world=None):
        sdk=_number(sdk_speed_limit_kmh)
        evidence={'schema_version':VERSION,'observation_source':deepcopy(source),
            'map_name':self.map_name,'map_xml_sha256':self.map_xml_sha256,
            'raw_sdk_speed_limit_kmh':sdk,'raw_sdk_speed_limit_mps':None if sdk is None else sdk/3.6,
            'sdk_state_is_independent_sign_evidence':False,'native_waypoint':None,'selected_record':None,
            'authority':'sdk_vehicle_state_unconfirmed','map_record_verified':False,
            'reason':self.parse_error or 'native_waypoint_unavailable'}
        def fallback(reason,record=None):
            evidence.update(reason=reason,selected_record=deepcopy(record))
            if sdk is None or sdk<=0:
                raise ContractError('neither an unambiguous public map nor positive SDK speed limit is available: '+reason)
            evidence['selected_speed_limit_mps']=sdk/3.6
            return evidence
        if self.parse_error:return fallback('opendrive_parse_unavailable: '+self.parse_error)
        if waypoint is None:return fallback('native_waypoint_unavailable')
        try:
            ids=[]
            for key in ('road_id','section_id','lane_id'):
                value=getattr(waypoint,key)
                if isinstance(value,bool):raise TypeError('boolean native identity')
                ids.append(operator.index(value))
            road_id,section_id,lane_id=ids;s=_number(waypoint.s)
            if s is None:raise ValueError('native station not finite')
        except (AttributeError,ValueError,TypeError):return fallback('native_waypoint_identity_or_station_invalid')
        evidence['native_waypoint']={'road_id':road_id,'section_id':section_id,'lane_id':lane_id,'s_m':s}
        if forward_world is not None:
            try:
                heading=waypoint.transform.get_forward_vector()
                own=[_number(x) for x in forward_world[:2]];other=[_number(heading.x),_number(heading.y)]
                if (len(own)!=2 or any(x is None for x in own+other)
                        or sum(a*b for a,b in zip(own,other))<=0):
                    return fallback('native_lane_direction_not_aligned_with_current_body')
            except (AttributeError,TypeError):return fallback('native_lane_direction_unavailable')
        road=self.roads.get(road_id)
        if road is None:return fallback('native_road_not_in_actual_opendrive')
        if not 0<=s<=road['length_m']:return fallback('native_station_outside_road')
        if not 0<=section_id<len(road['sections']):return fallback('native_section_not_in_road')
        section=road['sections'][section_id]
        valid_station=section['start_s_m']<=s<section['end_s_m']
        if section_id==len(road['sections'])-1 and s==road['length_m']:valid_station=True
        if not valid_station:return fallback('native_section_station_mismatch')
        lane=section['lanes'].get(lane_id)
        if lane is None or lane['type']!='driving':return fallback('native_driving_lane_not_in_section')
        record,error=_active(lane['records'],s)
        if error:return fallback(error)
        if record is None:record,error=_active(road['types'],s)
        if error:return fallback(error)
        if record is None:return fallback('no_applicable_explicit_lane_or_road_speed')
        if not record['valid']:return fallback('active_public_speed_record_invalid: '+record['reason'],record)
        evidence.update(authority='opendrive_'+record['kind'],map_record_verified=True,
            reason='exact_native_road_section_lane_station;explicit_units',selected_record=deepcopy(record),
            selected_speed_limit_mps=record['speed_limit_mps'])
        return evidence
