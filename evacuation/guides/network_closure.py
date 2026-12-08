"""Building-wide simulated segment closure for the shared floor planner."""
from copy import copy
from evacuation.closures import BroadcastAlert, ClosureZone, PRESET_BY_ID
from evacuation.reward import PHASE_TO_EXIT


class NetworkClosure:
    instruction = (
        '你负责教学楼仿真的跨楼层封路决策。segment 的 F2 表示二楼到一楼。'
        '根据各层实际监测报警、温升、烟度、人流和剩余替代梯判断。缺测表示未知。'
        'KEEP 继续观察；CLOSE 段 TO 梯 将禁止任何人新进入该段，并给该层及以上'
        '所有尚在楼内的人指定替代梯；AUTO 由学生自行绕行。'
        '预测模式请考虑人在到达时报警可能继续恶化。封路持续至本场结束。'
        '只返回 JSON，顶层 plan 必须逐字选自 candidates.plan 中某项的 target。'
    )

    def __init__(self, guide, meter):
        from evacuation.guides.route_observations import RouteObservations
        self.route_observations = RouteObservations(meter)
        self.guide = guide
        self.upper = {}
        for (p, q), gate in meter.crossing.items():
            if meter.world.floors[p] > meter.world.floors[q] and gate.rsplit('_F', 1)[0] in PRESET_BY_ID:
                self.upper.setdefault(gate, set()).add(p)
        self.entry_cells = set()
        self.selected = None
        self.fields = {}
        self.map_state = None

    def review(self, tick, interval, readings, counters, manager):
        if self.selected or tick % interval:
            return
        actions = {}
        blocked = manager.active_blocked_cells(tick)
        available = {g for g, pts in self.upper.items() if pts - blocked}
        for gate in sorted(available):
            shaft, level = gate.rsplit('_F', 1)
            floor = int(level)
            sensors = [r for r in readings if r['floor'] == floor and shaft in r['monitors']]
            if not any(r['alert_level'] > 0 for r in sensors):
                continue
            others = sorted(g for g in available if g.endswith('_F' + level) and g != gate)
            for alt in others + (['AUTO'] if others else []):
                actions[f'CLOSE {gate} TO {alt}'] = (gate, alt, floor)
        if not actions:
            return
        packet = dict(tick=tick, observation=self.guide.arm,
                      sensors=[{k:r.get(k) for k in ('id','floor','monitors','alert_level','delta_t','smoke','temp_c')} for r in readings],
                      queues=counters[-1]['gates'] if counters else {}, available=sorted(available),
                      candidates={'plan':[{'target':a} for a in ['KEEP', *actions]]})
        packet['route_observations'] = self.route_observations.packet(
            tick, readings, counters, manager, self.guide.config)
        model = copy(self.guide)
        model.instruction = self.instruction
        model.instruction += self.route_observations.instruction
        event = dict(tick=tick, commander_mode='network_closure', orders=[], closures=[], input=packet)
        forced = self.guide.config.get('forceClosure')
        try:
            # forced choice bypasses the model but keeps the same code path
            choice = forced if forced else model.model_choices(packet)['plan']
            if choice != 'KEEP' and choice not in actions:
                raise ValueError('Unlisted closure action')
        except (KeyError, IndexError, OSError, TypeError, ValueError) as err:
            if self.guide.config.get('strict_model'):
                raise
            event.update(choice='KEEP', error=type(err).__name__)
            return event
        event['choice'] = choice
        if choice == 'KEEP':
            return event
        gate, alt, floor = actions[choice]
        cells = self.upper[gate]
        zone = ClosureZone(f'NET_{gate}', gate, 'network_closure', 'segment', gate,
                           min(cells), 0, tick, manager.max_ticks, choice, set(cells))
        manager.zones.append(zone)
        manager.add_broadcast_only(BroadcastAlert(tick, 'network_closure', choice, [zone.id]))
        self.entry_cells = cells
        self.selected = (floor, alt)
        event['closures'] = [zone.to_dict()]
        return event

    def assign(self, world, active, blocked, exit_dist, event):
        if not self.selected:
            return
        floor_min, alt = self.selected
        state = (frozenset(blocked), id(exit_dist))
        if self.map_state != state:
            self.map_state = state
            self.fields = {}
            if alt != 'AUTO':
                shaft = alt.rsplit('_F', 1)[0]
                for floor in range(floor_min, 5):
                    target = f'{shaft}_F{floor}'
                    if target not in self.guide.fields:
                        continue
                    ends = self.guide.fields[target][1].intersection(exit_dist).difference(blocked)
                    if ends:
                        field = world.geodesic_distances(ends, blocked=blocked)
                        self.fields[floor] = (target, ends, field, floor)
        affected = set()
        for agent in active:
            floor = world.floors[agent.pos]
            if floor < floor_min or agent.phase != PHASE_TO_EXIT:
                continue
            aid = agent.agent_id
            affected.add(aid)
            order = self.fields.get(floor)
            if order and agent.pos in order[2]:
                self.guide.orders[aid] = order
            else:
                self.guide.orders.pop(aid, None)
        if event is not None:
            event['orders'] = [o for o in event.get('orders', []) if o['agent'] not in affected]
            event['closure_coverage'] = len(affected)
            event['closure_targets'] = {aid:self.guide.orders[aid][0] if aid in self.guide.orders else 'AUTO'
                                        for aid in sorted(affected)}

