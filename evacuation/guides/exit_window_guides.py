"""Simulation oracle constrained to last-available exit routing."""
from collections import Counter, defaultdict, deque
from evacuation.guides.oracle_guides import OracleGuides
from evacuation.guides.floor_guides import distances
from evacuation.closures import ClosureZone, BroadcastAlert


class ExitWindowGuides(OracleGuides):
    instruction = (
        '按真值选逃生楼梯：primary必须从latest中选一座，考虑可服务人数、烟热和拥堵来打破并列。'
        '为较晚失效的备选梯选择near_steps（6、12或18个实际步行格）。附近且能赶上的人立即前往；'
        '其余优先去primary，赶不上才用其他可行路线。最早失效且无人来得及通过的梯段将自动封闭。'
        '本轮必须返回 {"primary":"梯段ID","near_steps":12}。不返回keep。'
    )

    def prepare_windows(self,w,h,meter,exits):
        self.setup(w,h,meter,exits)
        self.keys=sorted(g for g,paths in self.ground_paths.items() if paths)
        self.bits={g:1<<i for i,g in enumerate(self.keys)}
        self.outlets={g:min(self.ground_paths[g],key=lambda e:(len(self.ground_paths[g][e]),e)) for g in self.keys}
        self.horizon=h.total_ticks
        self.nodes=sorted(w.indoor | set(exits))
        self.index={p:i for i,p in enumerate(self.nodes)}
        self.all_bits=sum(self.bits.values())
        self.edges=[[] for p in self.nodes]
        self.crossings=meter.crossing
        self.step_fields={}
        for g in self.keys:
            shaft=g.rsplit('_F',1)[0]
            for f in (2,3,4):
                local=f'{shaft}_F{f}'
                if local in self.pairs:
                    upper={a for a,b in self.pairs[local]}
                    self.step_fields[g,f]=distances(w,upper,self.floor_cells[f])
        for i,p in enumerate(self.nodes):
            f=w.floors[p]
            for q in w.edges[p]:
                if q not in self.index or w.floors[q]>f: continue
                mask=self.all_bits
                if w.floors[q]<f and f>=2:
                    gate=meter.crossing.get((p,q))
                    mask=sum(self.bits[g] for g in self.keys if
                             gate==g.rsplit('_F',1)[0]+f'_F{f}' or (f>2 and (g,f) not in self.step_fields))
                if mask: self.edges[i].append((self.index[q],mask))
        self.endbits=Counter()
        for g,e in self.outlets.items(): self.endbits[self.index[self.exits[e]]]|=self.bits[g]
        self.exit_indices={self.index[p] for p in exits}
        self.dead=[{self.index[p] for p,v in frame.items() if v>=h.config.lethal_fire_threshold and p in self.index}
                   for frame in h.fire]
        self.dirty=None
        self.primary=None
        self.radius=12
        self.sticky={}
        self.fields={}
        self.field_key=None

    def reachability(self,blocked):
        # Backward dynamic programming: wait or move one legal edge, on the true fire frame.
        key=frozenset(blocked)
        if key==self.dirty: return
        self.dirty=key
        bans={self.index[p] for p in blocked if p in self.index}
        n=len(self.nodes)
        self.frames=[None]*(self.horizon+1)
        following=bytearray(n)
        for t in range(self.horizon,-1,-1):
            danger=self.dead[t] | bans
            now=bytearray(n)
            for i,edges in enumerate(self.edges):
                if i in danger: continue
                if i in self.exit_indices:
                    now[i]=self.endbits[i]
                    continue
                mask=following[i]
                for j,allowed in edges: mask |= following[j]&allowed
                now[i]=mask
            self.frames[t]=following=now

    def loss_tick(self,g,t):
        # Earliest loss of the shaft's physical connection to its paired ground exit.
        eid=self.outlets[g]
        changes=self.timeline['ground_exit_links'][g]
        current=next(value for tick,value in reversed(changes) if tick<=t)
        if eid not in current: return t
        return next((tick for tick,values in changes if tick>t and eid not in values),self.horizon+1)

    def review(self,w,h,meter,exits,active,t,manager,interval):
        if not hasattr(self,'keys'): self.prepare_windows(w,h,meter,exits)
        self.tick=t
        physical=manager.active_blocked_cells(t)
        self.reachability(physical)
        if t%interval: return None
        agents=[a for a in active if a.phase=='to_exit']
        upstairs=[a for a in agents if w.floors[a.pos]>=2]
        def feasible(a,g):
            return a.pos in self.index and bool(self.frames[t][self.index[a.pos]] & self.bits[g])
        loss={g:self.loss_tick(g,t) for g in self.keys if g not in self.closed and
              any(p not in physical for p,_ in self.pairs[g])}
        if not loss:
            self.ranked=[]
            self.primary=None
            self.sticky.clear()
            return None
        earliest=min(loss.values())
        closable=[g for g in loss if loss[g]==earliest<=self.horizon and upstairs and
                  not any(feasible(a,g) for a in upstairs)]
        for g in closable:
            cells={p for p,_ in self.pairs[g]}
            z=ClosureZone('WINDOW_'+g,g,'oracle','segment',g,min(cells),0,t,manager.max_ticks,
                          '最早失联且无人可及时通过',cells)
            manager.zones.append(z)
            self.closed[g]=z
            loss.pop(g)
        if closable:
            self.reachability(manager.active_blocked_cells(t))
        usable=[g for g in loss if any(feasible(a,g) for a in (upstairs or agents))]
        ranked=sorted(usable,key=lambda g:(-loss[g],g))
        self.ranked=ranked
        tiers=sorted({loss[g] for g in ranked},reverse=True)
        latest=[g for g in ranked if loss[g]==tiers[0]]
        self.late={g for g in ranked if loss[g] in tiers[:2] and (len(tiers)<=1 or loss[g]!=min(loss.values()))}
        rows={}
        for g in self.keys:
            people=[a for a in upstairs if feasible(a,g)]
            path=self.ground_paths[g][self.outlets[g]]
            rows[g]=dict(exit=self.outlets[g],loss_tick=loss.get(g,self.loss_tick(g,t)),
                         closed=g in self.closed,can_finish_from_upstairs=len(people),
                         ground_steps=len(path)-1,wait=meter.timeline[-1]['gates'].get(g,{}).get('waiting',0) if meter.timeline else None,
                         walking_heat=sum(h.get_heat(p,t+i) for i,p in enumerate(path)),
                         walking_smoke=sum(h.get_smoke(p,t+i) for i,p in enumerate(path)))
        packet=dict(tick=t,horizon=self.horizon,latest=latest,routes=rows,closing=closable,
                    interpretation='horizon+1=截至末步未失联；can_finish 为忽略人群竞争时的可行人数。')
        error=None
        if latest:
            try:
                answer=self.model_choices(packet)
                primary=answer['primary']
                radius=answer['near_steps']
                if primary not in latest or type(radius)!=int or radius not in (6,12,18):
                    raise ValueError('ineligible primary or radius')
                self.primary,self.radius=primary,radius
            except (ValueError,KeyError,IndexError,TypeError,OSError) as exc:
                if self.config.get('strict_model'): raise
                error=str(exc)
                if self.primary not in latest:
                    self.primary=max(latest,key=lambda g:(rows[g]['can_finish_from_upstairs'],-rows[g]['walking_heat']))
        else: self.primary=None
        self.sticky.clear()
        event=dict(tick=t,commander_mode='oracle',input=packet,orders=[],choice=dict(primary=self.primary,near_steps=self.radius,closed=closable),
                   source='rule_fallback' if error else ('model' if latest else 'no_feasible_route'))
        if error: event['error']=error
        manager.add_broadcast_only(BroadcastAlert(t,'oracle',f'主梯 {self.primary}，附近范围 {self.radius}，本轮封段 {closable}',[self.closed[g].id for g in closable]))
        return event

    def dispatch_orders(self,w,active,blocked,safe):
        state=frozenset(blocked)
        if self.field_key!=state:
            self.field_key=state
            self.fields={}
            for name in self.targets:
                f=self.targets[name]
                ends=({self.exits[name]} if name in self.exits else {q for p,q in self.pairs[name] if p not in blocked})-blocked
                if ends: self.fields[name]=(name,ends,distances(w,ends,(self.floor_cells[f]-blocked)|ends),f)
        old=self.orders
        self.orders={}
        deliveries=[]
        for a in active:
            if a.phase!='to_exit' or a.pos not in self.index: continue
            f=w.floors[a.pos]
            mask=self.frames[self.tick][self.index[a.pos]]
            options={}
            for g in getattr(self,'ranked',[]):
                if not mask & self.bits[g]: continue
                name=self.outlets[g] if f<=1 else g.rsplit('_F',1)[0]+f'_F{f}'
                if name in self.pairs or name in self.exits:
                    names=[name]
                else:
                    # Transfer from a floor that the preferred shaft does not serve.
                    names=[n for n,pairs in self.pairs.items() if self.targets[n]==f and any(
                        self.frames[min(self.tick+1,self.horizon)][self.index[q]] & self.bits[g] for _,q in pairs)]
                candidates=[(self.fields[n][2][a.pos],n) for n in names if n in self.fields and a.pos in self.fields[n][2]]
                if candidates: options[g]=min(candidates)
            if not options: continue
            key=(a.agent_id,f)
            g=self.sticky.get(key)
            if g not in options:
                near=[g for g,(d,n) in options.items() if g in self.late and d<=self.radius and
                      (f<=1 or (g,f) in self.step_fields)]
                g=min(near,key=lambda v:(options[v][0],v!=self.primary)) if near else (
                    self.primary if self.primary in options else next(iter(options)))
                self.sticky[key]=g
            self.orders[a.agent_id]=self.fields[options[g][1]]
        changes={aid for aid in old.keys()|self.orders.keys() if old.get(aid) is not self.orders.get(aid)}
        floors={a.agent_id:w.floors[a.pos] for a in active}
        for aid in sorted(changes):
            deliveries.append(dict(agent=aid,floor=floors.get(aid,0),target=self.orders[aid][0] if aid in self.orders else 'AUTO',source='exit_window'))
        return changes,deliveries
