"""Privileged simulation-only building commander; no sensor inference."""
from collections import Counter, defaultdict, deque
from evacuation.guides.floor_guides import FloorGuides, distances
from evacuation.closures import ClosureZone, BroadcastAlert
from evacuation.reward import PHASE_TO_EXIT


def change(series, tick, value):
    if not series or series[-1][1] != value:
        series.append([tick, value])


class OracleGuides(FloorGuides):
    needs_queue_meter = True
    instruction = (
        '你是仿真上帝视角调度员。以后每一步的火场是真值。变化表[t,值]在下一项前持续有效。'
        'ground_exit_links是每座楼梯一楼落点经室内非致命格连通的出口，按每一拍计算；'
        '瞬时连通不保证全过程无烟或赶得上。gate_open_edges是未被致命火覆盖的跨层边数。'
        '这些物理表不含人为封路。兼顾烟热、队列、学生位置，优先安全到达。'
        '返回 {"keep":true} 保留全局计划，或 {"closed":["STAIR_SC_F2"],'
        '"routes":{"2":{"STAIR_NW_F2":60,"AUTO":40},"1":{"E1":100}}}。'
        'closed和routes为完整替换，空列表解除自己的封路，未列楼层自主寻路；'
        '每层百分比正整数合计100。可只封、只引导、多梯分流，也可重新开放。'
        '需要逐格真值时可先返回 {"inspect":{"t":整数,"floor":整数,"offset":0}}，'
        '读取该楼层该步非零火热烟格的分页，再作决定。'
    )

    def __init__(self, config):
        super().__init__(config)
        self.closed = {}
        self.routes = {}
        self.fields = {}
        self.assigned = {}
        self.counts = defaultdict(Counter)
        self.state = None
        self.version = 0

    def set_meter_period(self, period):
        self.period = period

    def setup(self, w, hazard, meter, exits):
        self.pairs = defaultdict(list)
        self.floor_cells = defaultdict(set)
        for p in w.indoor:
            self.floor_cells[w.floors[p]].add(p)
        for (p,q), gate in meter.crossing.items():
            if gate.startswith('STAIR_') and w.floors[p] > w.floors[q]:
                self.pairs[gate].append((p,q))
        self.exits = {f'E{i}':p for i,p in enumerate(exits,1)}
        self.targets = {g:w.floors[pairs[0][0]] for g,pairs in self.pairs.items()}
        self.targets.update({g:1 for g in self.exits})
        open_edges = {g:[] for g in self.pairs}
        links = {g:[] for g,f in self.targets.items() if f==2}
        ground = self.floor_cells[1] | set(exits)
        fire_counts = {f:[] for f in sorted(set(w.floors.values()))}
        self.ground_paths = {}
        for g in links:
            starts = sorted({q for _,q in self.pairs[g]} & ground)
            parent = dict.fromkeys(starts)
            todo = deque(starts)
            while todo:
                for q in sorted(w.edges[todo[0]]):
                    if q in ground and q not in parent:
                        parent[q] = todo[0]
                        todo.append(q)
                todo.popleft()
            self.ground_paths[g] = {}
            for eid,end in self.exits.items():
                if end not in parent:
                    continue
                path = []
                while end is not None:
                    path.append(end)
                    end = parent[end]
                self.ground_paths[g][eid] = path[::-1]
        for t,fire in enumerate(hazard.fire):
            counts = Counter(w.floors[p] for p,v in fire.items() if v>0)
            for floor,series in fire_counts.items():
                change(series,t,counts[floor])
            bad = {p for p,v in fire.items() if v >= hazard.config.lethal_fire_threshold}
            # Connected components on the ground floor, without crossing the outdoor plaza.
            accessible = {}
            unseen = ground-bad
            for eid,p in self.exits.items():
                if p not in unseen:
                    continue
                group = {p}
                todo = deque([p])
                unseen.remove(p)
                while todo:
                    for q in w.edges[todo.popleft()]:
                        if q in unseen:
                            unseen.remove(q)
                            group.add(q)
                            todo.append(q)
                ids = {k for k,v in self.exits.items() if v in group}
                for cell in group:
                    accessible[cell] = ids
            for g,pairs in self.pairs.items():
                good = [(p,q) for p,q in pairs if p not in bad and q not in bad]
                change(open_edges[g],t,len(good))
                if g in links:
                    reachable = set()
                    for _,q in good:
                        reachable.update(accessible.get(q,()))
                    change(links[g],t,sorted(reachable))
        self.timeline = dict(gate_open_edges=open_edges,ground_exit_links=links,fire_cell_count_by_floor=fire_counts)

    def validate(self, reply):
        if reply == {'keep':True}:
            return None
        if set(reply) != {'closed','routes'} or not isinstance(reply['closed'],list) or not isinstance(reply['routes'],dict):
            raise ValueError('expected complete closed/routes plan')
        closed = set(reply['closed'])
        if closed - self.pairs.keys():
            raise ValueError('unknown segment')
        routes = {}
        for f, shares in reply['routes'].items():
            if f not in ('1','2','3','4') or not isinstance(shares,dict) or not shares:
                raise ValueError('invalid floor or shares')
            floor = int(f)
            for g,n in shares.items():
                if (g!='AUTO' and self.targets.get(g)!=floor) or g in closed or type(n)!=int or n<=0:
                    raise ValueError('invalid target or share')
            if sum(shares.values())!=100:
                raise ValueError('shares must sum to 100')
            routes[floor]=shares
        return closed,routes

    def inspect(self, query, w, h):
        t,f,offset = (query[k] for k in ('t','floor','offset'))
        if any(type(v)!=int for v in (t,f,offset)) or not 0<=t<=h.total_ticks or f not in (0,1,2,3,4) or offset<0:
            raise ValueError('invalid grid query')
        maps = (h.fire[t],h.heat[t],h.smoke[t])
        cells = sorted(p for p in set().union(*maps) if w.floors[p]==f)
        return dict(query=query,total=len(cells),columns=['x','y','z','fire','heat','smoke'],
                    cells=[[*p,*(m.get(p,0) for m in maps)] for p in cells[offset:offset+160]])

    def review(self,w,h,meter,exits,agents,t,manager,interval):
        if t%interval:
            return None
        if not hasattr(self,'timeline'):
            self.setup(w,h,meter,exits)
        def conditions(points,dt):
            k=min(h.total_ticks,t+dt)
            return [round(max((m[k].get(p,0) for p in points),default=0),3) for m in (h.fire,h.heat,h.smoke)]
        points = {g:{p for pair in pairs for p in pair} for g,pairs in self.pairs.items()}
        points.update({g:{p} for g,p in self.exits.items()})
        packet=dict(tick=t,last_tick=h.total_ticks,exits=self.exits,
                    ignitions=[dict(pos=i.position,t=i.start_tick,intensity=i.initial_intensity) for i in h.ignitions],
                    targets=self.targets,truth=self.timeline,closed=sorted(self.closed),routes=self.routes,
                    active_closures=[z.target_id or z.id for z in manager.zones if z.is_active(t)],
                    positions=[[a.agent_id,w.floors[a.pos],a.pos,a.phase] for a in agents],
                    queues=meter.timeline[-1]['gates'] if meter.timeline else {},
                    service_period={g:meter.period_of(g) if hasattr(meter,'period_of') else meter.period for g in self.pairs},
                    offsets=[0,12,24,48],peak_fire_heat_smoke={g:[conditions(ps,d) for d in (0,12,24,48)] for g,ps in points.items()})
        # Replay the fire along each example walk at its actual future passage ticks.
        # Cohort travel to the landing is separate, so include three departure delays.
        walks = {}
        for gate,paths in self.ground_paths.items():
            walks[gate] = {}
            for eid,path in paths.items():
                rows = []
                for delay in (0,12,24):
                    if t+delay+len(path)-1 > h.total_ticks:
                        rows.append(None)
                        continue
                    steps = [(p,t+delay+i) for i,p in enumerate(path)]
                    rows.append([next((k for p,k in steps if h.is_lethal(p,k)),None),
                                 round(sum(h.get_heat(p,k) for p,k in steps),2),
                                 round(sum(h.get_smoke(p,k) for p,k in steps),2)])
                walks[gate][eid] = [len(path)-1,rows]
        packet['ground_walks'] = walks
        packet['walk_schema'] = '各一楼落点到出口的一条静态最短路径：[长度,3种延迟的结果]；延迟0/12/24步出发，每步走一格；结果为[首次遇致命格的绝对tick或null,累计热,累计烟]。整项null表示超出仿真。未模拟人群或其他路线。'
        event=dict(tick=t,commander_mode='oracle',input=packet,orders=[],inspections=[])
        try:
            reply=self.model_choices(packet)
            for _ in range(3):
                if 'inspect' not in reply: break
                event['inspections'].append(self.inspect(reply['inspect'],w,h))
                reply=self.model_choices(dict(packet,inspections=event['inspections']))
            plan=self.validate(reply)
        except (ValueError,KeyError,IndexError,TypeError,OSError) as err:
            event.update(error=str(err),choice='retain_previous')
            if self.config.get('strict_model'): raise
            return event
        event['choice']=reply
        if plan is None: return event
        closed,routes=plan
        if closed==self.closed.keys() and routes==self.routes: return event
        for g in self.closed.keys()-closed:
            self.closed.pop(g).end_tick=t-1
        for g in sorted(closed-self.closed.keys()):
            cells={p for p,_ in self.pairs[g]}
            zone=ClosureZone(f'ORACLE_{g}_{t}',g,'oracle','segment',g,min(cells),0,t,manager.max_ticks,'oracle close',cells)
            manager.zones.append(zone)
            self.closed[g]=zone
        self.routes=routes
        self.version+=1
        self.assigned.clear()
        self.counts.clear()
        manager.add_broadcast_only(BroadcastAlert(t,'oracle',f'封段 {sorted(closed)}；楼层目标比例 {routes}',[z.id for z in self.closed.values()]))
        return event

    def dispatch_orders(self,w,active,blocked,safe):
        state=(self.version,frozenset(blocked),frozenset(safe))
        if state!=self.state:
            self.state=state
            self.fields={}
            for floor,shares in self.routes.items():
                for g in shares:
                    if g=='AUTO': continue
                    ends=({self.exits[g]} & set(safe) if g in self.exits else
                          {q for p,q in self.pairs[g] if p not in blocked}) - blocked
                    if ends:
                        self.fields[g]=(g,ends,distances(w,ends,(self.floor_cells[floor]-blocked)|ends),floor)
        previous=self.orders
        self.orders={}
        delivery=[]
        for a in sorted(active,key=lambda a:a.agent_id):
            floor=w.floors[a.pos]
            if a.phase!='to_exit' or floor not in self.routes: continue
            key=(a.agent_id,floor)
            shares=self.routes[floor]
            available=[g for g in shares if g=='AUTO' or (g in self.fields and a.pos in self.fields[g][2])]
            target=self.assigned.get(key)
            if target not in available:
                counts=self.counts[floor]
                total=sum(counts.values())+1
                target=max(available,key=lambda g:shares[g]*total-100*counts[g],default='AUTO')
                counts[target]+=1
                self.assigned[key]=target
            if target!='AUTO': self.orders[a.agent_id]=self.fields[target]
        changes={i for i in previous.keys()|self.orders.keys() if previous.get(i) is not self.orders.get(i)}
        floors = {a.agent_id:w.floors[a.pos] for a in active}
        for i in sorted(changes):
            delivery.append(dict(agent=i,target=self.orders[i][0] if i in self.orders else 'AUTO',source='oracle',floor=floors.get(i,0)))
        return changes,delivery
