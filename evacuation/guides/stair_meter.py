"""Shared admission clock per staircase and adjacent pair of indoor floors."""
from collections import Counter, defaultdict, deque
from evacuation.closures import PRESET_STAIRWELLS, resolve_preset_cells


class StairMeter:
    def __init__(self, world, period, periods=None):
        if period < 0:
            raise ValueError("Negative admission interval")
        self.period = period
        self.periods = dict(periods or {})
        self.crossing = {}
        names = {}
        for spec in PRESET_STAIRWELLS:
            for p in resolve_preset_cells(world, spec["id"]):
                names[p] = spec["id"]
        # Group unlabelled adjacent portals by their connected boundary cells.
        unknown = defaultdict(list)
        for p in world.indoor:
            for q in world.edges[p]:
                upper = world.floors[p]
                if world.floors[q] != upper - 1 or upper < 2:
                    continue
                name = names.get(p) or names.get(q)
                if name:
                    self.add(p, q, f"{name}_F{upper}")
                else:
                    unknown[upper].append((p,q))
        for upper, pairs in unknown.items():
            cells = {p for pair in pairs for p in pair}
            labels = {}
            while cells:
                root = min(cells)
                name = f"OTHER_{root}_F{upper}"
                todo = [root]
                cells.remove(root)
                while todo:
                    p = todo.pop()
                    labels[p] = name
                    for q in world.edges[p]:
                        if q in cells:
                            cells.remove(q)
                            todo.append(q)
            for p,q in pairs:
                self.add(p,q,labels[p])
        self.world = world
        self.approaches = None
        self.next = Counter()
        self.wait = Counter()
        self.timeline = []
        self.queue = Counter()
        self.segment_cells = defaultdict(set)
        for (p,q),name in self.crossing.items():
            self.segment_cells[p].add(name)

        self.segment = {}
        todo = deque()
        for p in sorted(self.segment_cells):
            gate = min(self.segment_cells[p])
            self.segment[p] = gate
            todo.append(p)
        while todo:
            p = todo.popleft()
            for q in world.edges[p]:
                if q not in self.segment and q in names and names.get(p) == names[q]:
                    self.segment[q] = self.segment[p]
                    todo.append(q)

    def period_of(self, gate):
        return int(self.periods.get(gate, self.period))

    def add(self,p,q,name):
        self.crossing[p,q] = self.crossing[q,p] = name

    def begin(self,t,active):
        self.row = defaultdict(Counter)
        for a in active:
            if a.pos in self.segment:
                self.row[self.segment[a.pos]]["inside"] += 1
            for gate in self.segment_cells.get(a.pos,()):
                self.row[gate]["boundary_occupancy"] += 1

    def observe_wait(self, pos, desired, chosen):
        """Local descent-side counter, limited to three graph edges of a portal."""
        if self.approaches is None:
            self.approaches = {}
            pending = deque()
            for (p,q), gate in sorted(self.crossing.items()):
                if self.world.floors[p] > self.world.floors[q]:
                    self.approaches[p] = (gate, 0)
                    pending.append(p)
            while pending:
                p = pending.popleft()
                gate, dist = self.approaches[p]
                if dist >= 3:
                    continue
                for q in sorted(self.world.edges[p]):
                    if q not in self.approaches and self.world.floors[q] == self.world.floors[p]:
                        self.approaches[q] = (gate, dist+1)
                        pending.append(q)
        approach = self.approaches.get(pos)
        if not approach or chosen != pos or desired == pos:
            return
        gate, distance = approach
        if self.crossing.get((pos,desired)) == gate or self.approaches.get(desired) == (gate,distance-1):
            self.row[gate]['waiting'] += 1

    def finish(self,t):
        self.queue = Counter({g:v["denied"] for g,v in self.row.items()})
        self.timeline.append(dict(tick=t, gates=dict(self.row)))
