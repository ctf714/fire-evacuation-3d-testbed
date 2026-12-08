"""One logical guide per floor, sharing a single dispatch board and optional model."""
from collections import Counter, deque
import json
import time
import urllib.request

from evacuation.closures import PRESET_STAIRWELLS, resolve_preset_cells
from evacuation.reward import PHASE_TO_EXIT


def distances(world, seeds, allowed):
    field = {p: 0 for p in seeds if p in allowed}
    todo = deque(field)
    while todo:
        p = todo.popleft()
        for q in world.edges[p]:
            if q in allowed and q not in field:
                field[q] = field[p] + 1
                todo.append(q)
    return field


class FloorGuides:
    def __init__(self, config):
        self.queue = {}
        self.period = 0
        self.config = config
        self.goal_only = config.get('mode') != 'floor_llm_step_legacy'
        self.orders = {}
        self.used_doors = set()
        self.hold = config.get("mode") in ('floor_llm_hold','floor_llm_step_legacy')
        self.last_unsafe = frozenset()
        self.last_model_tick = None
        self.last_picks = {}
        self.known = None

    def prepare(self, world):
        self.gates = {}
        for spec in PRESET_STAIRWELLS:
            shaft = resolve_preset_cells(world, spec['id'])
            for floor in spec['floors']:
                # A stair command completes on crossing into the lower floor.
                landing = {q for p in shaft if world.floors[p] == floor
                           for q in world.edges[p] if world.floors[q] == floor - 1 and floor > 1}
                if landing:
                    self.gates[f"{spec['id']}_F{floor}"] = (floor, landing, 'stair')
        doors = set(world.is_door)
        while doors:
            p = min(doors)
            floor = world.floors[p]
            group = distances(world, [p], {q for q in doors if world.floors[q] == floor})
            doors.difference_update(group)
            if floor > 0:
                self.gates[f'DOOR_{len(self.gates)}'] = (floor, set(group), 'door')
        self.gates = dict(sorted(self.gates.items()))
        self.by_floor = {f: {p for p in world.indoor if world.floors[p] == f}
                         for f in range(1, 5)}

    def model_choices(self, payload):
        url = self.config['baseUrl'].rstrip('/')
        if not url.endswith('/chat/completions'):
            url += '/chat/completions'
        message = ('为每层楼的引导员分配路线。每个学生只可选择其候选目标之一；'
                   '综合到达距离、剩余距离、当前人流、热度，协调各层分流。'
                   '只返回 JSON 对象，键为学生编号，值为目标编号。')
        message = getattr(self, 'instruction', message)
        body = {'model': self.config['model'], 'temperature': 0, 'messages': [
            {'role':'system','content':message},
            {'role':'user','content':json.dumps(payload, ensure_ascii=False)}]}
        headers = {'Content-Type':'application/json'}
        if self.config.get('apiKey'):
            headers['Authorization'] = 'Bearer ' + self.config['apiKey']
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=float(self.config.get('timeout',60))) as res:
            answer = json.load(res)['choices'][0]['message']['content']
        from evacuation.commander import _extract_json_block
        result = _extract_json_block(answer)
        if not isinstance(result, dict):
            raise ValueError('Expected object')
        return result

    def refresh(self, world, hazard, tick, agents, exits, blocked, interval):
        started = time.perf_counter()
        if not hasattr(self, 'gates'):
            self.prepare(world)
        burning = hazard.fire[hazard.clamp_t(tick)]
        unsafe = frozenset(blocked) | {p for p in burning if hazard.is_lethal(p,tick)}
        active = [a for a in agents if a.phase == PHASE_TO_EXIT]
        changed = set()
        for a in agents:
            order = self.orders.get(a.agent_id)
            if order and (a.phase != PHASE_TO_EXIT or a.pos in order[1] or
                          world.floors[a.pos] != order[3]):
                if order[0].startswith('DOOR') and a.pos in order[1]:
                    self.used_doors.add((a.agent_id, order[3]))
                del self.orders[a.agent_id]
                changed.add(a.agent_id)
        closed = tuple(gid for gid, (_, g, _) in self.gates.items() if g <= unsafe)
        signature = (frozenset(blocked), frozenset(exits), closed)
        cut = False
        if self.hold and self.orders and unsafe - self.last_unsafe and tick % interval and signature == self.known:
            reachable = distances(world, exits, world.node_set - unsafe)
            # Check whole paths, including a severed corridor before an intact landing.
            fields_now = {}
            for a in active:
                order = self.orders.get(a.agent_id)
                if order is None or not order[0].startswith('STAIR'):
                    continue
                gid, ends, _, floor = order
                if gid not in fields_now:
                    valid = ends & reachable.keys()
                    fields_now[gid] = distances(world, valid, (self.by_floor[floor] - unsafe) | valid)
                if a.pos not in fields_now[gid]:
                    cut = True
                    break
        self.last_unsafe = unsafe
        if tick % interval and signature == self.known and not cut:
            return changed, None
        self.known = signature
        available = world.node_set - unsafe
        downstream = distances(world, exits, available)
        fields, options, occupied, heat = {}, {}, {}, {}
        counts = Counter(a.pos for a in active)
        for gid,(floor, gate, kind) in self.gates.items():
            ends = gate & downstream.keys()
            if not ends:
                continue
            allowed = (self.by_floor[floor] - unsafe) | ends
            field = distances(world, ends, allowed)
            fields[gid] = (gid, ends, field, floor)
            area = gate | {q for p in gate for q in world.edges[p]}
            occupied[gid] = sum(counts[q] for q in area)
            heat[gid] = round(max(hazard.get_heat(q,tick) for q in ends), 3)
        stair_load = Counter()
        for gid, count in occupied.items():
            if gid.startswith('STAIR'):
                stair_load[gid.rsplit('_F',1)[0]] += count
        previous_rows = {}
        for a in active:
            rows = []
            for gid,(_,ends,field,floor) in fields.items():
                steps = field.get(a.pos)
                if not steps or world.floors[a.pos] != floor:
                    continue
                remaining = min(downstream[q] for q in ends)
                if gid.startswith('DOOR') and (steps > 6 or (a.agent_id,floor) in self.used_doors
                                               or remaining >= downstream.get(a.pos,0)):
                    continue
                rows.append(dict(target=gid,steps=steps,remaining=remaining,
                                 occupancy=occupied[gid],queue_ticks=0 if self.config.get("ignore_queue") else self.period*self.queue.get(gid,0),shaft_load=stair_load[gid.rsplit('_F',1)[0]],heat=heat[gid]))
            if self.hold and a.agent_id in self.orders:
                previous_rows[a.agent_id] = next((r for r in rows if r["target"] == self.orders[a.agent_id][0]), None)
            if rows:
                options[a.agent_id] = sorted(rows,key=lambda r:r['steps']+r['remaining'])[:4]
        floor_groups = {f:[a.agent_id for a in active if world.floors[a.pos]==f] for f in self.by_floor}
        payload = dict(tick=tick, floors=floor_groups, candidates=options,
                       closed=[gid for gid,(_,g,_) in self.gates.items() if g <= unsafe])
        picks, source = {}, 'floor_rule'
        payload['burning_cells_by_floor'] = dict(Counter(world.floors[p] for p in burning if p in world.floors))
        if options and self.config.get('mode') in ('floor_llm','floor_llm_hold','floor_llm_step_legacy') and (
                self.last_model_tick is None or tick - self.last_model_tick >= interval):
            self.last_model_tick = tick
            try:
                picks = self.model_choices(payload)
                self.last_picks = picks
                source = 'floor_llm'
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                self.last_picks = {}
                source = 'floor_rule_fallback_' + type(error).__name__
        elif self.last_picks:
            picks = self.last_picks
            source = 'floor_llm_cached'
        booked = Counter()
        orders, audit = {}, []
        for aid, rows in options.items():
            def cost(r):
                return r['steps']+r['remaining']+r['queue_ticks']+r['occupancy']+r['shaft_load']+2*booked[r['target'].rsplit('_F',1)[0]]+8*r['heat']
            selected = next((r for r in rows if r['target']==picks.get(aid)), None)
            origin = 'model' if selected else 'rule'
            selected = selected or min(rows,key=cost)
            proposal = selected['target']
            old = self.orders.get(aid)
            old_id = old[0] if old else None
            previous = previous_rows.get(aid)
            retained = False
            gain = None
            if self.hold and old_id and old_id.startswith("STAIR") and previous and proposal != old_id:
                gain = cost(previous) - cost(selected)
                if gain < 6:
                    selected = previous
                    retained = True
            gid = selected['target']
            booked[gid.rsplit('_F',1)[0]] += 1
            orders[aid] = fields[gid]
            audit.append(dict(agent=aid,floor=fields[gid][3],target=gid,source=origin,previous=old_id,proposed=proposal,
                              held=retained,estimated_gain=gain))
        changed.update(self.orders.keys() | orders.keys())
        self.orders = orders
        return changed, dict(tick=tick,commander_mode=source,orders=audit,
                             closed=payload['closed'],broadcast_message='楼层引导指令更新',
                             inferred_fires=[], closures=[], reasoning='',
                             latency_ms=round((time.perf_counter()-started)*1000, 2))
