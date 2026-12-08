"""Floor broadcasts derived from static plans and observed devices only."""
from collections import defaultdict
from statistics import median
from time import perf_counter
from evacuation.guides.floor_guides import FloorGuides, distances
from evacuation.reward import PHASE_TO_EXIT


class SensorGuides(FloorGuides):
    instruction = (
        "你负责一层的模拟疏散。根据本层探测器和上一轮相邻层通报，先预测下一巡检时本层最高"
        "报警等级将上升、持平还是下降（UP/SAME/DOWN），再给各广播区选一个表内目标，或 AUTO "
        "让学生自行选路。distance 是静态距离；温度、烟度、报警数和过梯计数仅代表观测。"
        "缺测表示未知。只返回 JSON，将 forecast 和每个广播区键分别映射到一个合法值。"
    )

    def __init__(self, config):
        super().__init__(config)
        self.reports = {}
        self.broadcasts = {}
        self.finished = set()
        self.receivers = {}

    def prepare_map(self, world, exits):
        self.prepare(world)
        self.fields = {}
        # Door targets are approach waypoints, released once reached; ground-floor
        # exits are also selectable so a completed door cannot trap a recipient.
        for i,p in enumerate(exits):
            self.gates[f"EXIT_{i+1}"] = (world.floors[p], {p}, 'exit')
        for name,(f,ends,kind) in self.gates.items():
            if f not in self.by_floor:
                continue
            field = distances(world, ends, self.by_floor[f] | ends)
            self.fields[name] = (name,ends,field,f)
        # Virtual PA zones defined from the floor plan, before the first fire sample.
        self.zones = {}
        self.choices = {}
        for f,cells in self.by_floor.items():
            trunk = sorted(n for n,o in self.fields.items() if o[3]==f and
                           self.gates[n][2] in ('stair','exit'))
            groups = defaultdict(list)
            for p in cells:
                possible = [n for n in trunk if p in self.fields[n][2]]
                if possible:
                    name = min(possible,key=lambda n:(self.fields[n][2][p],n))
                    self.zones[p] = name
                    groups[name].append(p)
            for zone, points in groups.items():
                candidates = []
                for n,(_,_,field,level) in self.fields.items():
                    if level!=f or any(p not in field for p in points):
                        continue
                    d=median(field[p] for p in points)
                    if self.gates[n][2]=='door' and d>6:
                        continue
                    candidates.append(dict(target=n,distance=round(d,1)))
                self.choices[zone]=sorted(candidates,key=lambda r:(r['distance'],r['target']))[:3]

    def floor_packet(self,tick,floor,readings,counters,previous,interval):
        """Project device and neighbor reports onto this floor before inference."""
        devices = [{k:r[k] for k in ('id','monitors','temp_c','delta_t','smoke','alert_level')}
                   for r in readings if r['floor']==floor]
        summary = dict(as_of=tick, max_alert=max((r['alert_level'] for r in devices),default=None))
        zones = {z:rows+[dict(target='AUTO')] for z,rows in self.choices.items()
                 if self.fields[z][3]==floor}
        candidates = dict(forecast=[dict(target=k) for k in ('UP','SAME','DOWN')], **zones)
        observed = {}
        for frame in counters:
            for gate,row in frame['gates'].items():
                if gate.endswith(f'_F{floor}') and gate in self.fields:
                    observed[gate]=observed.get(gate,0)+row.get('entries',0)
        if counters:
            for name in self.fields:
                if name.startswith('STAIR') and self.fields[name][3]==floor:
                    observed.setdefault(name,0)
        payload=dict(tick=tick,floor=floor,horizon=interval,devices=devices,
                     crossings_in_window=observed if counters else None,
                     crossing_window_steps=len(counters),
                     neighbor_reports={f:r for f,r in previous.items() if abs(f-floor)==1},
                     candidates=candidates)
        return summary, payload

    def advise(self,payload):
        """Only the projected observation is passed to the decision function."""
        candidates=payload['candidates']
        zones={z:rows for z,rows in candidates.items() if z!='forecast'}
        try:
            reply=self.model_choices(payload)
            if reply.get('forecast') not in ('UP','SAME','DOWN'):
                raise ValueError('invalid forecast')
            for z,rows in zones.items():
                if reply.get(z) not in {r['target'] for r in rows}:
                    raise ValueError('invalid zone target')
            source='model'
        except (OSError,ValueError,TypeError,KeyError,IndexError):
            reply=dict(forecast=None,**{z:'AUTO' for z in zones})
            source='release_on_error'
        return dict(floor=payload['floor'],source=source,input=payload,output=reply)

    def receiver_target(self, zone, agent_id):
        return self.broadcasts.get(zone)

    def dispatch(self,world,static_exits,tick,active,readings,counters,interval):
        started=perf_counter()
        if not hasattr(self,'fields'):
            self.prepare_map(world,static_exits)
        log=[]
        if tick%interval==0:
            reports={}
            for f in sorted(self.by_floor):
                summary,payload=self.floor_packet(tick,f,readings,counters,self.reports,interval)
                entry=self.advise(payload)
                reports[f]=summary
                log.append(entry)
                self.broadcasts.update({k:v for k,v in entry['output'].items() if k!='forecast'})
            self.reports=reports
        changes=set()
        orders={}
        delivery=[]
        for a in active:
            if a.phase!=PHASE_TO_EXIT:
                continue
            old=self.orders.get(a.agent_id)
            if old and a.pos in old[1]:
                self.finished.add((a.agent_id,old[0]))
            z=self.zones.get(a.pos)
            receiver = self.receivers.get(a.agent_id)
            floor = world.floors[a.pos]
            if receiver is None or receiver[0]!=floor or tick%interval==0:
                receiver = (floor,z)
                self.receivers[a.agent_id]=receiver
            gid=self.receiver_target(receiver[1], a.agent_id)
            order=self.fields.get(gid)
            if order and a.pos not in order[1] and (a.agent_id,gid) not in self.finished:
                orders[a.agent_id]=order
                if not old or old[0]!=gid:
                    delivery.append(dict(agent=a.agent_id,floor=order[3],target=gid,source='zone_broadcast',
                                         zone=receiver[1],broadcast=self.broadcasts.get(receiver[1])))
        for aid in self.orders.keys()|orders.keys():
            if aid not in self.orders or aid not in orders or self.orders[aid][0]!=orders[aid][0]:
                changes.add(aid)
        self.orders=orders
        event=dict(tick=tick,commander_mode=self.config.get('mode', 'floor_sensor_llm'),orders=delivery,reports=log,
                   inferred_fires=[],closures=[],latency_ms=round((perf_counter()-started)*1000,2)) if log or changes else None
        return changes,event
