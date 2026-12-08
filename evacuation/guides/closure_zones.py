"""Build post-closure PA zones on the remaining directed descent routes."""
from evacuation.guides.floor_guides import distances
from evacuation.reward import PHASE_TO_EXIT


def _rebuild(policy, world, blocked, exits):
    guide = policy.guide
    floor_min, alternative = policy.selected
    # Keep only goals whose landing has a remaining route down to a safe exit.
    shaft = alternative.rsplit('_F', 1)[0]
    fields, zones = {}, {}
    next_floor = set()
    for floor in sorted(guide.by_floor):
        cells = guide.by_floor[floor] - blocked
        options = []
        for name, (level, ends, kind) in guide.gates.items():
            if level != floor:
                continue
            if kind == 'exit':
                ends = (ends & exits) - blocked
            elif kind == 'stair' and name in policy.upper:
                upper = policy.upper[name] - blocked
                ends = {q for p in upper for q in world.edges[p]
                        if q in next_floor and world.floors[q] == floor - 1}
            else:
                continue
            if not ends:
                continue
            field = distances(world, ends, cells | ends)
            fields[name] = (name, ends, field, floor)
            options.append(name)
        preferred = f'{shaft}_F{floor}' if floor >= floor_min else None
        for cell in cells:
            if preferred in fields and cell in fields[preferred][2]:
                zones[cell] = preferred
                continue
            reachable = [g for g in options if cell in fields[g][2]]
            if reachable:
                zones[cell] = min(reachable, key=lambda g:(fields[g][2][cell], g))
        next_floor = cells.intersection(zones)
    guide.fields = fields
    guide.zones = zones
    guide.choices = {g:[dict(target=g, distance=0)] for g in set(zones.values())}
    guide.broadcasts = {g:g for g in guide.choices}
    guide.receivers.clear()
    guide.paths.clear()
    guide.book.clear()


def dispatch_closed(policy, world, static_exits, active_exits, tick, active, blocked, interval):
    guide = policy.guide
    if not hasattr(guide, 'fields'):
        guide.prepare_map(world, static_exits)
    state = (frozenset(blocked), frozenset(active_exits))
    rebuilt = getattr(policy, '_zone_state', None) != state
    if rebuilt:
        _rebuild(policy, world, blocked, set(active_exits))
        policy._zone_state = state
    previous = guide.orders
    orders, delivery, targets = {}, [], {}
    for a in active:
        if a.phase != PHASE_TO_EXIT:
            continue
        name = guide.zones.get(a.pos)
        old = previous.get(a.agent_id)
        # Hold a reachable same-floor goal through collisions and zone boundaries.
        if not rebuilt and old and old[3] == world.floors[a.pos] and a.pos in old[2]:
            name = old[0]
        targets[a.agent_id] = name or 'AUTO'
        if name:
            orders[a.agent_id] = guide.fields[name]
            if rebuilt or not old or old[0] != name:
                delivery.append(dict(agent=a.agent_id,floor=world.floors[a.pos],
                                     target=name,source='closure_zone',broadcast=name))
    changes = {aid for aid in previous.keys() | orders.keys()
               if rebuilt or previous.get(aid) is not orders.get(aid)}
    guide.orders = orders
    event = None
    if rebuilt or changes or tick % interval == 0:
        event = dict(tick=tick, commander_mode='closure_zones', orders=delivery,
                     closure_targets=targets, closure_coverage=len(targets),
                     zone_rebuilt=rebuilt)
    return changes, event
