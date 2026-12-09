"""纯最短路径基线算法（Shortest Path Baseline）。

严格沿 3D 建筑导航图的无火/无烟/无拥堵最短路径（BFS）前往最近出口及集合点，
仅遵守物理墙体与指挥官广播的封路格（``ctx.blocked_cells``）。
用作衡量各类避火、避烟、拥堵感知、类脑及大模型算法增益的标准基线对照。
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional

from evacuation.algorithms import EvacuationAlgorithm, PlanContext, register_algorithm
from evacuation.world import Coord


@register_algorithm
class ShortestPathBaseline(EvacuationAlgorithm):
    algo_id = "shortest_path"
    display_name = "最短路径基线 (Shortest Path)"
    description = "纯 3D 测地最短路径对照基线（不避火、不避烟、不避拥堵，仅遵守墙体与封路）"
    color = "#94a3b8"
    uses_crowd_field = False
    default_params = {}

    def plan(self, ctx: PlanContext) -> List[Coord]:
        start = ctx.start
        if start in ctx.targets:
            return [start]

        # Fast path: descend ctx.potential_field directly if start is on a valid gradient
        # and no target mismatch exists (potential_field already respects ctx.blocked_cells).
        pfield = ctx.potential_field
        if start in pfield:
            path: List[Coord] = [start]
            cur = start
            seen = {start}
            for _ in range(300):
                if cur in ctx.targets:
                    return path
                cur_d = pfield.get(cur, float("inf"))
                best_nb: Optional[Coord] = None
                best_d = cur_d
                for nb in ctx.world.edges.get(cur, ()):
                    if nb in seen:
                        continue
                    if nb in ctx.blocked_cells and cur not in ctx.blocked_cells:
                        continue
                    nd = pfield.get(nb, float("inf"))
                    if nd < best_d or (nd == best_d and best_nb is not None and nb < best_nb):
                        if nd < cur_d:
                            best_d = nd
                            best_nb = nb
                if best_nb is None:
                    break
                path.append(best_nb)
                seen.add(best_nb)
                cur = best_nb
            if cur in ctx.targets:
                return path

        # Exact BFS fallback (handles starting inside a blocked cell or disconnected potential_field)
        parent: Dict[Coord, Optional[Coord]] = {start: None}
        q = deque([start])
        reached: Optional[Coord] = None
        while q:
            u = q.popleft()
            if u in ctx.targets:
                reached = u
                break
            u_in_blocked = u in ctx.blocked_cells
            for v in ctx.world.edges.get(u, ()):
                if v in parent:
                    continue
                if v in ctx.blocked_cells and not u_in_blocked:
                    continue
                parent[v] = u
                q.append(v)

        if reached is None:
            return [start]

        rev: List[Coord] = []
        node: Optional[Coord] = reached
        while node is not None:
            rev.append(node)
            node = parent[node]
        rev.reverse()
        return rev
