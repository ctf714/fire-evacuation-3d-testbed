"""可选算法：用 JuPedSim 的行人运动模型做 3D 网格测试台的「局部行走层」。

最小侵入的接入方式（不改 crowd.py 的格子引擎）：

1. 全局路线仍由 RewardDrivenPlanner（时空 A*）决定，保留避火、避烟、出口约束；
2. 取智能体所在楼层、前方若干格的同层局部区域，拼成连续可走多边形；
3. 用 JuPedSim 的 CollisionFreeSpeedModel 在局部连续空间里走一段，同层邻居
   按 crowd_field 的占位投影成少量「同向行人」一起走；
4. 把连续轨迹采样映射回网格，补齐相邻步后与全局路径拼接返回；
5. 楼梯/跨层、依赖缺失、局部仿真停滞或任何异常，都回退到全局规划器。

为什么只做「局部」：JuPedSim 的状态空间是 2D（Agent.position -> (x, y)），
3D 测试台的楼梯是逐格升降的第三维。把每层楼单独看作一个 2D 平面、楼梯交给
原来的规划器，是接入成本最低、又不动原引擎的办法。这个算法是实验性可选项，
用于对比「格子式局部裁决」与「连续空间行人模型」的差异。

依赖（可选）：jupedsim >= 1.4、shapely >= 2.0。未安装时算法仍会出现在下拉框，
但每次规划都直接回退到奖励规划器，不影响其他算法。
"""
from __future__ import annotations

import math
import sys
from collections import deque
from typing import Dict, List, Optional, Set, Tuple

from evacuation.algorithms import EvacuationAlgorithm, PlanContext, register_algorithm
from evacuation.planner import RewardDrivenPlanner
from evacuation.world import Coord

try:  # 可选依赖：缺失时只回退，不阻断服务器启动
    import jupedsim as _jps
    from shapely.geometry import box as _shapely_box

    try:
        from shapely import union_all as _union_all
    except ImportError:  # shapely < 2.0
        from shapely.ops import unary_union as _union_all

    _JPS_ERROR = ""
except Exception as _exc:  # pragma: no cover - 取决于运行环境
    _jps = None
    _shapely_box = None
    _union_all = None
    _JPS_ERROR = f"{type(_exc).__name__}: {_exc}"
    print(
        f"[jupedsim-local] 可选依赖不可用（{_JPS_ERROR}），"
        "jupedsim_local 将自动回退到奖励规划器。",
        file=sys.stderr,
    )

# 每个格子内最多放几个「投影邻居」，以及整场局部仿真最多几个。
# 1 格 4 个固定角落偏移，保证同格代理之间至少 0.7 m，不会因初始重叠报错。
_GHOST_OFFSETS = ((0.5, 0.5), (0.25, 0.25), (0.75, 0.75), (0.25, 0.75))


def _same_level_cells(
    world,
    start: Coord,
    radius: int,
    blocked: Set[Coord],
) -> Set[Coord]:
    """从 start 出发，在同楼层、同 y 的格子上做限定半径 BFS。

    只收同 y 的格子：跨一格高度就是楼梯/台阶，交给原来的 3D 规划器。
    返回的集合天然与 start 连通，可直接作为 JuPedSim 的可走区域。
    """
    y = start[1]
    floor = world.floors[start]
    seen: Set[Coord] = {start}
    q = deque([(start, 0)])
    while q:
        cell, dist = q.popleft()
        if dist >= radius:
            continue
        for nb in world.edges.get(cell, ()):
            if nb in seen or nb in blocked:
                continue
            if nb[1] != y or world.floors.get(nb) != floor:
                continue
            seen.add(nb)
            q.append((nb, dist + 1))
    return seen


def _map_to_cell(pos: Tuple[float, float], y: int, cells: Set[Coord]) -> Coord:
    """连续坐标 -> 最近的局部网格格心。"""
    cx = int(math.floor(pos[0]))
    cz = int(math.floor(pos[1]))
    cell = (cx, y, cz)
    if cell in cells:
        return cell
    return min(
        cells,
        key=lambda c: (c[0] + 0.5 - pos[0]) ** 2 + (c[2] + 0.5 - pos[1]) ** 2,
    )


def _bfs_bridge(
    world,
    cells: Set[Coord],
    src: Coord,
    dst: Coord,
) -> Optional[List[Coord]]:
    """在局部同层格子内求 src -> dst 的最短格路径（不含 src）。"""
    if src == dst:
        return []
    parent: Dict[Coord, Optional[Coord]] = {src: None}
    q = deque([src])
    while q:
        cur = q.popleft()
        for nb in world.edges.get(cur, ()):
            if nb in parent or nb not in cells:
                continue
            parent[nb] = cur
            if nb == dst:
                out: List[Coord] = []
                node: Optional[Coord] = dst
                while node is not None and node != src:
                    out.append(node)
                    node = parent[node]
                out.reverse()
                return out
            q.append(nb)
    return None


def _close_grid_gaps(
    world,
    cells: Set[Coord],
    path: List[Coord],
) -> Optional[List[Coord]]:
    """把轨迹采样得到的格子序列补成严格的 4 邻接路径。"""
    if not path:
        return None
    out = [path[0]]
    for cell in path[1:]:
        if cell == out[-1]:
            continue
        if cell in world.edges.get(out[-1], ()):
            out.append(cell)
            continue
        bridge = _bfs_bridge(world, cells, out[-1], cell)
        if bridge is None:
            return None
        out.extend(bridge)
    return out


@register_algorithm
class JuPedSimLocalAlgorithm(EvacuationAlgorithm):
    """全局 A* + 局部 JuPedSim 连续行走（实验性可选项）。"""

    algo_id = "jupedsim_local"
    display_name = "JuPedSim 局部行走（实验）"
    if _jps is not None:
        description = (
            "全局仍用奖励规划器选路；在本层局部区域用 JuPedSim 的 "
            "CollisionFreeSpeedModel 做连续空间短程行走与避让，再映射回网格。"
            "楼梯、跨层或局部仿真停滞时自动回退"
        )
    else:
        description = (
            "全局仍用奖励规划器选路；本层局部区域改用 JuPedSim 连续行走。"
            "当前未安装 jupedsim/shapely，运行时会自动回退到奖励规划器"
        )
    color = "#34d399"
    uses_crowd_field = True
    default_params = {
        # 局部区域：以智能体为中心、同层同高度的 BFS 半径（格）
        "local_radius": 10,
        # 沿全局路径往前取多少格作为局部目标（必须同 y）
        "lookahead_cells": 8,
        # JuPedSim 步长与最多迭代步数（900 × 0.01 s = 9 s 模拟时间）
        "jps_dt": 0.01,
        "max_jps_steps": 900,
        # 轨迹采样间隔（每多少个 JuPedSim 步取一个点映射回网格）
        "sample_every": 6,
        # 投影邻居：每格最多几个人、总共最多几个人
        "ghost_cap_per_cell": 2,
        "ghost_cap_total": 8,
        "ghost_radius": 0.12,
        "ghost_speed": 1.0,
        # 主智能体参数
        "agent_radius": 0.22,
        "agent_speed": 1.2,
        "waypoint_tolerance": 0.45,
        # 局部轨迹至少前进这么多格才采用，否则回退全局路径
        "min_progress_cells": 2,
        # 回退规划器参数
        "horizon": 140,
        "max_expansions": 12000,
    }

    def __init__(self, params: Optional[Dict] = None):
        super().__init__(params)
        self._warned = False

    # -- 主接口 --------------------------------------------------------
    def plan(self, ctx: PlanContext) -> List[Coord]:
        base = RewardDrivenPlanner(
            world=ctx.world,
            hazard=ctx.hazard,
            cfg=ctx.reward_cfg,
            horizon=int(self.params.get("horizon", 140)),
            max_expansions=int(self.params.get("max_expansions", 12000)),
        ).plan(
            start=ctx.start,
            prev_pos=ctx.prev_pos,
            start_tick=ctx.start_tick,
            targets=set(ctx.targets),
            potential_field=ctx.potential_field,
            phase=ctx.phase,
            crowd_field=ctx.crowd_field,
            local_crowd_field=ctx.local_crowd_field,
            blocked_cells=ctx.blocked_cells,
            local_vision_radius=ctx.local_vision_radius,
        )
        if _jps is None or len(base) < 3:
            return base
        try:
            local = self._local_plan(ctx, base)
        except Exception as exc:  # JuPedSim 内部错误不能打断整个仿真
            local = None
            if not self._warned:
                self._warned = True
                print(
                    f"[jupedsim-local] 局部仿真失败，后续自动回退: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
        return local or base

    # -- 局部仿真 ------------------------------------------------------
    def _local_plan(self, ctx: PlanContext, base: List[Coord]) -> Optional[List[Coord]]:
        world = ctx.world
        start = ctx.start
        y = start[1]

        # 1. 沿全局路径取同层前缀；遇到第一处升降（楼梯）就停。
        max_k = min(len(base) - 1, int(self.params.get("lookahead_cells", 8)))
        k = 0
        for i in range(1, max_k + 1):
            if base[i][1] != y:
                break
            k = i
        if k < 1:
            return None  # 下一步就要上下楼，交给全局规划器
        subgoal = base[k]

        # 2. 局部同层可走区域（只含未封锁格子）。
        cells = _same_level_cells(
            world,
            start,
            int(self.params.get("local_radius", 10)),
            set(ctx.blocked_cells or ()),
        )
        if start not in cells or subgoal not in cells or len(cells) < 4:
            return None

        # 3. 连续可走多边形：每个格子是一个 1 m × 1 m 方块。
        geometry = _union_all(
            [_shapely_box(c[0], c[2], c[0] + 1, c[2] + 1) for c in cells]
        )
        if geometry is None or geometry.is_empty or not geometry.is_valid:
            return None

        dt = float(self.params.get("jps_dt", 0.01))
        sim = _jps.Simulation(
            model=_jps.CollisionFreeSpeedModel(),
            geometry=geometry,
            dt=dt,
        )
        stage = sim.add_waypoint_stage(
            (subgoal[0] + 0.5, subgoal[2] + 0.5),
            float(self.params.get("waypoint_tolerance", 0.45)),
        )
        journey = sim.add_journey(_jps.JourneyDescription([stage]))

        # 4. 投影邻居：crowd_field 的「下一 tick 占位」转成同向行走的临时行人。
        #    他们和主智能体共用一个 waypoint，等于一起往同一个方向走；
        #    只取局部区域内、按到目标的潜力排序的前几格，避免把整栋楼搬进来。
        self._add_ghosts(ctx, sim, journey, stage, cells, start)

        # 5. 主智能体从当前格心出发。
        agent_id = sim.add_agent(
            _jps.CollisionFreeSpeedModelAgentParameters(
                position=(start[0] + 0.5, start[2] + 0.5),
                journey_id=journey,
                stage_id=stage,
                radius=float(self.params.get("agent_radius", 0.22)),
                desired_speed=float(self.params.get("agent_speed", 1.2)),
            )
        )

        # 6. 迭代并采样轨迹。
        goal = (subgoal[0] + 0.5, subgoal[2] + 0.5)
        tol = float(self.params.get("waypoint_tolerance", 0.45))
        sample_every = max(1, int(self.params.get("sample_every", 6)))
        positions: List[Tuple[float, float]] = []
        for step in range(int(self.params.get("max_jps_steps", 900))):
            sim.iterate()
            pos = sim.agent(agent_id).position
            if step % sample_every == 0:
                positions.append(pos)
            if math.dist(pos, goal) < tol:
                positions.append(pos)
                break
        if not positions:
            return None

        # 7. 连续轨迹 -> 网格序列 -> 严格邻接路径。
        mapped: List[Coord] = [start]
        for pos in positions:
            cell = _map_to_cell(pos, y, cells)
            if cell != mapped[-1]:
                mapped.append(cell)
        local_path = _close_grid_gaps(world, cells, mapped)
        if local_path is None or len(local_path) < 2:
            return None

        # 8. 至少前进若干格才采用；否则认为局部仿真被堵住/原地打转。
        last = local_path[-1]
        progress = (
            abs(last[0] - start[0])
            + abs(last[1] - start[1])
            + abs(last[2] - start[2])
        )
        if progress < int(self.params.get("min_progress_cells", 2)):
            return None

        # 9. 与全局路径拼接：找到 last 在 base 前缀中的位置（或最近格），
        #    必要时用局部 BFS 补齐，再接上 base 的剩余部分。
        search_end = min(len(base), max(k + 5, k + 1))
        candidates = list(range(1, search_end))
        if not candidates:
            return None
        exact = [j for j in candidates if base[j] == last]
        if exact:
            j = exact[0]
        else:
            j = min(
                candidates,
                key=lambda j: (
                    abs(base[j][0] - last[0]) + abs(base[j][2] - last[2])
                ),
            )
            bridge = _bfs_bridge(world, cells, last, base[j])
            if bridge is None:
                return None
            local_path = local_path + bridge

        if j <= 0:
            return None
        merged = local_path + base[j + 1 :]
        # 最后再校验一次：任何一步跳格都放弃，交回全局路径。
        for a, b in zip(merged, merged[1:]):
            if b not in world.edges.get(a, ()):
                return None
        return merged

    def _add_ghosts(
        self,
        ctx: PlanContext,
        sim,
        journey: int,
        stage: int,
        cells: Set[Coord],
        start: Coord,
    ) -> None:
        """把 crowd_field 的下一 tick 占位投影成少量同向行人。"""
        snapshot = (ctx.crowd_field or {}).get(ctx.start_tick + 1) or {}
        if not snapshot:
            return
        per_cell = max(0, int(self.params.get("ghost_cap_per_cell", 2)))
        total_cap = max(0, int(self.params.get("ghost_cap_total", 8)))
        if per_cell == 0 or total_cap == 0:
            return

        ranked: List[Tuple[float, Coord, int]] = []
        for cell, count in snapshot.items():
            if cell not in cells or cell == start or count <= 0:
                continue
            ranked.append((ctx.potential_field.get(cell, 1e9), cell, int(count)))
        ranked.sort(key=lambda item: item[0])

        radius = float(self.params.get("ghost_radius", 0.12))
        speed = float(self.params.get("ghost_speed", 1.0))
        added = 0
        for _potential, cell, count in ranked:
            if added >= total_cap:
                break
            n = min(count, per_cell, total_cap - added)
            for i in range(n):
                ox, oz = _GHOST_OFFSETS[i % len(_GHOST_OFFSETS)]
                px, pz = cell[0] + ox, cell[2] + oz
                # 避免和主智能体初始位置重叠
                if math.dist((px, pz), (start[0] + 0.5, start[2] + 0.5)) < 0.5:
                    continue
                sim.add_agent(
                    _jps.CollisionFreeSpeedModelAgentParameters(
                        position=(px, pz),
                        journey_id=journey,
                        stage_id=stage,
                        radius=radius,
                        desired_speed=speed,
                    )
                )
                added += 1
