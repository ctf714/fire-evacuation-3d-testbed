"""Experimental shared Qwen planner with floor-local reception and route reservations."""
from collections import defaultdict
from statistics import median
import hashlib
import json
from evacuation.guides.sensor_guides import SensorGuides
from evacuation.reward import PHASE_TO_EXIT


class NetworkGuides(SensorGuides):
    needs_queue_meter = True
    shafts = {'A':'STAIR_NC','B':'STAIR_NE'}
    instruction = ('楼层引导员。表中每条路线依次经过各下行梯段直到一楼出口。每段列为'
                   '[到达步,预计等待,当前报警,预计到达报警]，null表示未知。ETA是相对当前的步数。'
                   '权衡绕行和风险，面对未知避免过度分流。KEEP保留现计划，其余选项为路线@本区比例。'
                   'schemes 表按方案列出改派人数、整条路线的额外步行步数、改派者平均等待、原队伍节省的总人步、改派花费的总人步、净收益 person_steps_net 与两侧报警；'
                   '收益不明显时保留 KEEP。'
                   '只返回一个 JSON 对象，顶层必须包含字符串字段 "plan"，'
                   '其值必须逐字选自输入里 candidates.plan 的某个 target（例如 {"plan":"KEEP"}），'
                   '不要输出解释或额外字段。')

    def __init__(self, config):
        super().__init__(config)
        self.arm=config.get('observation','eta')
        self.period=config.get('period',2)
        self.paths={}
        self.book={}
        self.log=[]
        self.prev={}
        self.last_review={}
        self.live=config.get('live',True)
        self.memo=config.get('memo',{})

    def set_meter_period(self,period):
        self.period=period

    def set_period_lookup(self,fn):
        self.period_lookup=fn

    def _period_for(self,shaft,floor):
        fn=getattr(self,'period_lookup',None)
        return int(fn(f'{shaft}_F{floor}')) if fn else int(self.period)

    def gate(self,letter,floor):
        return self.shafts[letter]+f'_F{floor}'

    def prepare_map(self,world,exits):
        super().prepare_map(world,exits)
        self.walk={}
        for floor in (2,3,4):
            for letter in 'AB':
                g=self.gate(letter,floor)
                for other in 'AB':
                    target=self.gate(other,floor-1) if floor>2 else None
                    fields=[self.fields[target]] if target else [v for k,v in self.fields.items() if k.startswith('EXIT_')]
                    steps=[min((v[2][p] for v in fields if p in v[2]),default=None) for p in self.fields[g][1]]
                    valid=[x for x in steps if x is not None]
                    self.walk[floor,letter,other]=median(valid) if valid else None

    def observe(self,readings,counters):
        board={}
        for floor in (1,2,3,4):
            for letter,shaft in self.shafts.items():
                gate=shaft+f'_F{floor}'
                levels=[r['alert_level'] for r in readings if r['floor']==floor and shaft in r['monitors']]
                rows=[fr['gates'].get(gate,{}) for fr in counters]
                board[floor,letter]=(max(levels,default=None),rows[-1].get('waiting',0) if rows else 0,
                                     sum(r.get('entries',0) for r in rows),len(rows))
        return board


    @staticmethod
    def _pick_plan(reply, actions):
        """Accept the documented {"plan": ...} shape and common variants."""
        value = reply
        if isinstance(value, dict):
            for key in ("plan", "action", "choice", "route", "target", "answer"):
                if key in value:
                    value = value[key]
                    break
            else:
                if len(value) == 1:
                    value = next(iter(value.values()))
                else:
                    raise KeyError(f"no plan field, got keys {list(value)}")
        if isinstance(value, dict):
            for key in ("target", "plan", "route", "action", "choice"):
                if key in value:
                    value = value[key]
                    break
        if not isinstance(value, str):
            raise TypeError(f"plan is {type(value).__name__}")
        return value

    def route(self,floor,path,board,tick):
        cells=self.zone_cells[floor]
        field=self.fields[self.gate(path[0],floor)][2]
        possible=[field[p] for p in cells if p in field]
        if not possible:return None
        eta=round(median(possible))
        stages=[]
        walks=[]
        for idx,letter in enumerate(path):
            f=floor-idx
            key=(f,letter)
            visible=f==floor or self.arm!='local'
            level,waiting,cross,window=board[key]
            wait=None
            risk=None
            if visible:
                period=self._period_for(letter,f)
                rate=(cross+1)/(window+max(1,period)) if window else 1/max(1,period)
                if period>0:rate=min(1/period,rate)
                queue=waiting
                risk=level
                if self.arm=='eta':
                    # Outstanding announced arrivals in the interval before this cohort arrives.
                    # Clear the queue between scheduled arrivals, at observed local service rate.
                    last=0
                    for (person,res_floor),(tm,shaft) in sorted(self.book.items(),key=lambda item:item[1][0]):
                        if person in self.reviewing:continue
                        due=(tm,res_floor,shaft)
                        count=1
                        tm,ledger_floor,shaft=due
                        if (ledger_floor,shaft)!=key or not tick<tm<=tick+eta:continue
                        queue=max(0,queue-rate*(tm-tick-last))+count
                        last=tm-tick
                    queue=max(0,queue-rate*(eta-last))
                    prev=self.prev.get(key)
                    if level is not None and prev is not None and level>prev:
                        risk=min(3,level+min(1,eta//12))
                wait=round(queue/rate)
            stages.append([eta,wait,level if visible else None,risk])
            eta+=wait or 0
            other=path[idx+1] if idx+1<len(path) else letter
            walk=self.walk[f,letter,other]
            if walk is None:return None
            walks.append(round(walk))
            eta+=round(walk)
        ground=board[1,path[-1]][0] if self.arm!='local' else None
        return dict(segments=stages,to_exit=eta,ground_alarm=ground,walks=walks)

    def receiver_target(self,zone,agent_id):
        f=self.receivers[agent_id][0]
        return self.paths.get(agent_id,{}).get(f,super().receiver_target(zone,agent_id))

    def advise(self,packet):
        out={zone:min((r for r in rows if r['target']!='AUTO'),key=lambda r:r['distance'],
                      default={'target':'AUTO'})['target'] for zone,rows in packet['candidates'].items() if zone!='forecast'}
        return dict(source='nearest',floor=packet['floor'],output=out)

    def dispatch(self,world,static_exits,tick,active,readings,counters,interval):
        if not hasattr(self,'fields'):
            self.prepare_map(world,static_exits)
        if not hasattr(self,'zone_cells'):
            self.zone_cells={f:[p for p,z in self.zones.items() if z==self.gate('A',f)] for f in (3,4)}
        if tick%interval==0:
            board=self.observe(readings,counters)
            groups=defaultdict(list)
            roster={}
            # Receiver registration is reduced to anonymous zone totals before planning.
            for a in active:
                if a.phase!=PHASE_TO_EXIT:continue
                f=world.floors[a.pos]; z=self.zones.get(a.pos)
                if f in (2,3,4):
                    tgt=self.paths.get(a.agent_id,{}).get(f,z)
                    for l in 'AB':
                        if tgt==self.gate(l,f):roster[a.agent_id]=(f,l)
                    if f in (3,4) and z==self.gate('A',f):groups[f].append(a.agent_id)
            # Rebuild reservations from current registrations, including previous commands;
            # never count more people at a gate than are registered to that destination.
            self.book={}
            for aid,(f,l) in roster.items():
                # Four arrival batches over the next two reporting windows.
                slot=int.from_bytes(hashlib.sha256(str(aid).encode()).digest()[:2],'big')%4
                eta=3+slot*6
                for level in range(f,1,-1):
                    target=self.paths.get(aid,{}).get(level,self.gate(l,level))
                    current='B' if target==self.gate('B',level) else 'A'
                    self.book[aid,level]=(tick+eta,current)
                    step=self.walk.get((level,current,current))
                    eta+=round(step or 12)+self.period
                    l=current
            if tick in (0,12,24,48) or (self.live and tick>48):
                for f in (3,4):
                    ids=groups[f]
                    if not ids:continue
                    # Later reviews are triggered by changes since the last decision, not by future truth.
                    signature={k:(v[0],v[1]) for k,v in board.items()
                               if k[0]<=f and (self.arm!='local' or k[0]==f)}
                    previous=self.last_review.get(f,{})
                    if tick>48 and not any(k not in previous or alarm!=previous[k][0]
                                           or abs(wait-previous[k][1])>=2
                                           for k,(alarm,wait) in signature.items()):
                        continue
                    self.last_review[f]=signature
                    self.reviewing=set(ids)
                    paths=['A'*(f-1),'B'*(f-1)]
                    if f==4:paths.append('ABB')
                    routes={p:self.route(f,p,board,tick) for p in paths}
                    routes={k:v for k,v in routes.items() if v is not None}
                    actions=['KEEP']+[p+'@'+str(n) for p in routes for n in (25,50)]
                    # Scheme table: pair every action with its cohort effect so the model
                    # can weigh "these movers walk further" against "the old queue shortens".
                    base_route='A'*(f-1)
                    base_r=routes.get(base_route) or next(iter(routes.values()))
                    base_walks=sum(base_r.get('walks') or [])
                    base_wait=base_r['segments'][0][1] or 0
                    scheme_rows=[]
                    for act in actions:
                        if act=='KEEP':
                            movers,route=0,base_route
                        else:
                            route,share=act.split('@')
                            movers=(len(ids)*int(share)+50)//100
                        r=routes.get(route)
                        if r is None:
                            continue
                        # drop a candidate that reproduces the students' current route
                        if act!='KEEP' and route==base_route and not any(
                                self.paths.get(aid,{}).get(f)==self.gate('B',f) for aid in ids):
                            continue
                        # pure walking over the whole remaining route: approach to the
                        # first gate + every gate-to-gate leg
                        extra_walk=(r['segments'][0][0]+sum(r.get('walks') or []))-\
                                   (base_r['segments'][0][0]+base_walks)
                        period=self._period_for(route[0],f)
                        # queues anywhere along the route matter, not just the first leg
                        base_waits=sum((s[1] or 0) for s in base_r['segments'])
                        route_waits=sum((s[1] or 0) for s in r['segments'])
                        wait_moving_avg=period*(movers-1)/2 if movers>0 else 0
                        person_steps_moving=period*movers*(movers-1)/2 if movers>0 else 0
                        movers_delta=extra_walk+(route_waits-base_waits)
                        saved_per_stayer=min(base_waits,movers*period)
                        person_steps_saved=saved_per_stayer*max(0,len(ids)-movers)
                        person_steps_net=person_steps_saved-(movers_delta*movers+person_steps_moving)
                        scheme_rows.append(dict(
                            action=act,movers=movers,extra_walk=extra_walk,
                            wait_moving_avg=round(wait_moving_avg,1),
                            person_steps_saved=round(person_steps_saved,1),
                            person_steps_spent=round(extra_walk*movers+person_steps_moving,1),
                            person_steps_net=round(person_steps_net,1),
                            alarm_current=base_r['segments'][0][2],alarm_new=r['segments'][0][2]))
                    packet=dict(floor=f,zone_count=len(ids),routes=routes,schemes=scheme_rows,
                                candidates={'plan':[dict(target=s) for s in actions]})
                    key=json.dumps(packet,sort_keys=True)
                    if key not in self.memo:
                        if self.config.get("replay_only"):
                            raise RuntimeError("No recorded decision for this model input")
                        try:
                            choice=self._pick_plan(self.model_choices(packet), actions)
                            if choice not in actions:raise ValueError('Invalid route')
                            self.memo[key]=choice
                        except (KeyError, ValueError, OSError, TypeError, IndexError) as err:
                            if self.config.get('strict_model'):raise
                            self.log.append(dict(tick=tick,input=packet,choice='KEEP',error=f'{type(err).__name__}: {err}'))
                            continue
                    choice=self.memo[key]
                    self.log.append(dict(tick=tick,input=packet,choice=choice))
                    if choice=='KEEP':continue
                    route,share=choice.split('@')
                    ids.sort(key=lambda x:hashlib.sha256(str(x).encode()).digest())
                    selected=ids[:(len(ids)*int(share)+50)//100]
                    for aid in selected:
                        self.paths.setdefault(aid,{}).update({f-i:self.gate(l,f-i) for i,l in enumerate(route)})
                    # Announce new downstream arrivals to upstairs planner during this round.
                    if f==3:
                        for i,l in enumerate(route):
                            tm=tick+max(1,routes[route]['segments'][i][0])
                            for aid in selected:self.book[aid,f-i]=(tm,l)
            self.prev={k:v[0] for k,v in board.items()}
        changes,event=super().dispatch(world,static_exits,tick,active,readings,counters,interval)
        if event:
            event['route_reviews']=[d for d in self.log if d['tick']==tick]
            for order in event['orders']:
                if self.paths.get(order['agent'],{}).get(order['floor'])==order['target']:
                    order.update(source='network_goal',broadcast=order['target'])
        return changes,event
