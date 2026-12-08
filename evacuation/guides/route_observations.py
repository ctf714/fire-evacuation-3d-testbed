"""Decision-time observations for simulator routes, independent of the hazard engine."""
from collections import deque
from math import ceil, dist
from statistics import median


def paths_from(world, starts, allowed):
    parent = {p:None for p in sorted(starts) if p in allowed}
    todo = deque(parent)
    while todo:
        p = todo.popleft()
        for q in sorted(world.edges[p]):
            if q in allowed and q not in parent:
                parent[q] = p
                todo.append(q)
    return parent


def path_to(parent, end):
    path = []
    if end in parent:
        p = end
        while p is not None:
            path.append(p)
            p = parent[p]
    return path[::-1]


def distances_from(world, pos, allowed):
    parent = paths_from(world, [pos], allowed)
    lengths = {}
    for p, prev in parent.items():
        lengths[p] = lengths[prev]+1 if prev is not None else 0
    return lengths


class RouteObservations:
    instruction = (
        ' route_observations 按楼梯给出一楼落点到各出口的样例路径。比较封哪段与改派到哪座梯，'
        '同时评估KEEP及AUTO。直线近不代表火能穿墙。探测器会感受周围热烟，报警点不是起火点。'
        'path_steps 是一楼静态步数；服务等待是当前计数的粗估，均不代表安全通行时间。'
        'route_device 给出沿路径邻近报警的设备、距路径的图步数和从落点走到最近路径点的步数。'
        'reported_fire 仅用于已报告坐标，graph_steps 是同层绕墙距离；不得据此假设传播速度。'
        '只有预测模式提供设备温烟按两次观测趋势推算达到三级阈值的相对步数，最多外推24步，非路径失效时刻。'
        '无覆盖或无报告表示未知。空路径表示此落点在当前地图约束下无法从室内直达该出口。'
    )

    def __init__(self, meter):
        self.world = meter.world
        self.meter = meter
        self.ground = {p for p in self.world.indoor if self.world.floors[p] == 1}
        self.endpoints = {}
        self.floor_cells = {}
        for p in self.world.indoor:
            self.floor_cells.setdefault(self.world.floors[p],set()).add(p)
        self.landings = {}
        for (p,q), gate in meter.crossing.items():
            if self.world.floors[p] > self.world.floors[q] and gate.startswith("STAIR_"):
                self.endpoints.setdefault(gate,set()).update((p,q))
            if self.world.floors[p]==2 and self.world.floors[q]==1:
                self.landings.setdefault(gate, set()).add(q)
        self.cache = {}
        self.samples = {}
        self.exits = ()

    def floor_dist(self, p):
        # Physical connectivity stays the same when the guide forbids student entry.
        if p not in self.cache:
            self.cache[p] = distances_from(self.world, p, self.floor_cells.get(self.world.floors.get(p),set()))
        return self.cache[p]

    def packet(self, tick, readings, counters, manager, config):
        blocked = manager.active_blocked_cells(tick)
        goals = {f'E{i}':tuple(p) for i,p in enumerate(self.exits,1)}
        devices = {r['id']:r for r in readings if r['floor']==1 and tuple(r.get('pos',())) in self.ground}
        dists = {k:self.floor_dist(tuple(r['pos'])) for k,r in devices.items()}
        reports = []
        for r in config.get('reportedFires',[]) or []:
            if isinstance(r,dict) and isinstance(r.get('tick'),int) and 0 <= r['tick'] <= tick:
                p = tuple(r.get('position') or ())
                if p in self.ground:
                    reports.append((p,self.floor_dist(p)))
        # Linear projections use two distinct observed reviews; no extrapolation past 24 ticks.
        forecasts = {}
        if config.get('observation','eta') == 'eta':
            for sid,r in devices.items():
                sample = (tick,r['temp_c'],r['smoke'])
                previous,current = self.samples.get(sid,(None,None))
                if current is None or current[0] < tick:
                    previous,current = current,sample
                    self.samples[sid] = previous,current
                estimates = []
                for idx, threshold in ((1,260.),(2,.65)):
                    if current[idx] >= threshold:
                        estimates.append(0)
                    elif previous and current[idx] > previous[idx]:
                        delay = ceil((threshold-current[idx])*(tick-previous[0])/(current[idx]-previous[idx]))
                        if 0 <= delay <= 24:
                            estimates.append(delay)
                forecasts[sid] = min(estimates, default=None)
        endpoint_evidence = {}
        for gate, points in self.endpoints.items():
            rows = []
            for r in readings:
                pos = tuple(r.get('pos', ()))
                if pos not in self.world.node_set or not r['alert_level']:
                    continue
                same_floor = [p for p in points if self.world.floors[p] == r['floor']]
                if not same_floor:
                    continue
                straight = round(min(dist(pos,p) for p in same_floor),1)
                field = self.floor_dist(pos)
                graph = min((field[p] for p in same_floor if p in field), default=None)
                if straight<=12 or (graph is not None and graph<=12):
                    rows.append(dict(sensor=r['id'],floor=r['floor'],alarm=r['alert_level'],
                                     temp_c=r['temp_c'],rise=r.get('delta_t'),smoke=r.get('smoke'),
                                     straight_blocks=straight,same_floor_graph_steps=graph))
            endpoint_evidence[gate]=rows
        routes = {}
        for gate, starts in sorted(self.landings.items()):
            if not gate.startswith('STAIR_'):
                continue
            shaft = gate.rsplit('_F',1)[0]
            tree = paths_from(self.world, starts-blocked, (self.ground|set(goals.values()))-blocked)
            options = {}
            for eid, end in goals.items():
                path = path_to(tree,end)
                if not path:
                    continue
                # End a route at the first exit it actually reaches.
                other_exits = set(goals.values()) - {end}
                if other_exits.intersection(path[:-1]):
                    route_tree = paths_from(self.world, starts-blocked-other_exits,
                                            (self.ground|{end})-blocked-other_exits)
                    path = path_to(route_tree,end)
                    if not path:
                        continue
                hits = [(k,min((field.get(p,10**8),i) for i,p in enumerate(path))) for k,field in dists.items()]
                near = [(k,d,i) for k,(d,i) in hits if d <= 6]
                alert = max(near,key=lambda h:(devices[h[0]]['alert_level'], -h[1], devices[h[0]]['temp_c']),default=None)
                alarmed = [(k,d,i) for k,(d,i) in hits if devices[k]['alert_level'] and d < 10**8]
                nearest = min(alarmed,key=lambda h:h[1],default=None)
                fire = min(((field[p],i,round(dist(origin,p),1)) for origin,field in reports
                            for i,p in enumerate(path) if p in field),default=None)
                coverage = sum(any(field.get(p,10**8)<=6 for field in dists.values()) for p in path)
                options[eid] = dict(path_steps=len(path)-1,door_cells=sum(p in self.world.is_door for p in path),
                                    covered_cells=coverage,total_cells=len(path),route_device=alert,
                                    nearest_alarmed_device=nearest,reported_fire=fire)
            routes[shaft] = options
        recent = counters[-6:]
        delays = {}
        for g in sorted(set(self.meter.crossing.values())):
            if not g.startswith('STAIR_'):
                continue
            period = self.meter.period_of(g) if hasattr(self.meter,'period_of') else self.meter.period
            waits = [frame['gates'].get(g,{}).get('waiting',0) for frame in recent]
            delays[g] = dict(waiting_now=waits[-1] if waits else None,
                             wait_ticks_current_queue=waits[-1]*period if waits else None,
                             waiting_recent_median=median(waits) if waits else None)
        if not goals:
            # Surface the gap instead of letting empty dicts read as 'no route'.
            return dict(as_of=tick,route_evidence='missing_exits',segment_alarm_geometry=endpoint_evidence,
                        ground_routes=routes,exit_positions=goals,segment_queues=delays)
        return dict(as_of=tick,segment_alarm_geometry=endpoint_evidence,ground_routes=routes,exit_positions=goals,segment_queues=delays,
                    ground_device_ticks_to_level3_if_trend_holds=forecasts,
                    ground_devices={k:{n:r.get(n) for n in ('temp_c','delta_t','smoke','alert_level')} for k,r in devices.items()},
                    device_tuple=['id','graph_steps_to_route','steps_from_landing_to_nearest_point'],
                    reported_fire_tuple=['graph_steps_to_route','steps_from_landing_to_nearest_point','straight_line_blocks_to_same_point'])
