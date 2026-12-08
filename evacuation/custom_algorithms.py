"""Custom Evacuation Algorithms —— 类脑疏散个体 + 消防演习预习路线。

在本测试台中接入三个算法（对应课题「类脑多智能体平台」的疏散个体）：

- ``evac_rule``   规则基线：势场梯度 + 热烟回避的稠密 argmin 决策；
- ``evac_snn``    类脑决策核：率编码 + LIF 脉冲积分做方向选择（确定性脉冲，稀疏）；
- ``evac_drill``  类脑决策核 + 消防演习：按「预习路线」优先疏散，被封堵时回退到 SNN。

三者都遵守同一套观测约束：
- ``ctx.blocked_cells``（引导员广播的封路）视为不可通行；
- ``ctx.local_vision_radius``（个体局部盲视野）内的火烟才可被感知，视野外视为未知。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from evacuation.algorithms import EvacuationAlgorithm, PlanContext, register_algorithm
from evacuation.reward import PHASE_TO_EXIT
from evacuation.world import Coord

# ---------------------------------------------------------------------------
# 消防演习预习路线（由 run_drill.py 生成 artifacts/drill_routes.json）
# key: "x,y,z" 起点坐标串；value: 从该起点到出口的无火最短路径（坐标三元组列表）
# ---------------------------------------------------------------------------
_DRILL_ROUTES: Optional[Dict[Coord, List[Coord]]] = None


def _load_drill_routes(path: str = "artifacts/drill_routes.json") -> Dict[Coord, List[Coord]]:
    global _DRILL_ROUTES
    if _DRILL_ROUTES is None:
        p = Path(path)
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            _DRILL_ROUTES = {
                tuple(int(x) for x in k.split(",")): [tuple(v) for v in route]
                for k, route in raw.items()
            }
        else:
            _DRILL_ROUTES = {}
    return _DRILL_ROUTES


def _manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])


def _can_see(ctx: PlanContext, cur: Coord, nb: Coord) -> bool:
    r = ctx.local_vision_radius
    if r is None:
        return True
    return _manhattan(cur, nb) <= r


def _candidate_costs(ctx: PlanContext, w_heat: float, w_smoke: float, w_crowd: float):
    """返回 (候选格列表, 成本列表)。成本越低越优先；不可走格被剔除。"""
    cur = ctx.start
    t1 = ctx.start_tick + 1
    c_map = ctx.crowd_field.get(t1) if ctx.crowd_field else None
    cands: List[Coord] = []
    costs: List[float] = []
    for nb in ctx.world.edges[cur]:
        if nb in ctx.blocked_cells:
            continue
        can_see = _can_see(ctx, cur, nb)
        if can_see and ctx.hazard.is_lethal(nb, t1):
            continue
        d = ctx.potential_field.get(nb, 999.0)
        h = ctx.hazard.get_heat(nb, t1) if can_see else 0.0
        s = ctx.hazard.get_smoke(nb, t1) if can_see else 0.0
        c = c_map.get(nb, 0) if (c_map and nb in ctx.world.indoor) else 0
        turn = 3.0 if (ctx.prev_pos is not None and nb == ctx.prev_pos) else 0.0
        cands.append(nb)
        costs.append(d + w_heat * h + w_smoke * s + w_crowd * c + turn)
    return cands, costs


def _snn_decide(cands: List[Coord], costs: List[float], T: int, beta: float):
    """确定性率编码 + LIF 膜电位积分，返回 (选中格, 平均发放率)。

    成本越低 → 发放率越高；用固定相位累加产生规则脉冲（无采样噪声），
    使决策与规则 argmin 一致，同时给出稀疏度（平均发放率）。
    """
    n = len(cands)
    if n == 0:
        return None, 0.0
    if n == 1:
        return cands[0], 1.0
    cmin, cmax = min(costs), max(costs)
    if cmax - cmin < 1e-9:
        return cands[0], 0.5
    rates = [1.0 - (c - cmin) / (cmax - cmin) for c in costs]
    mem = [0.0] * n
    acc = [0.0] * n
    for _ in range(T):
        for i in range(n):
            acc[i] += rates[i]
            fired = 1.0 if acc[i] >= 1.0 else 0.0
            if fired:
                acc[i] -= 1.0
            mem[i] = beta * mem[i] + fired
    idx = max(range(n), key=lambda i: mem[i])
    return cands[idx], sum(rates) / n


# ---------------------------------------------------------------------------
# 规则基线
# ---------------------------------------------------------------------------
@register_algorithm
class EvacRuleAgent(EvacuationAlgorithm):
    algo_id = "evac_rule"
    display_name = "疏散个体·规则基线"
    description = "势场梯度 + 热烟回避的反应式疏散（稠密 argmin，无类脑）"
    color = "#22d3ee"
    uses_crowd_field = True
    default_params = {"w_heat": 22.0, "w_smoke": 9.0, "w_crowd": 3.5}

    def plan(self, ctx: PlanContext) -> List[Coord]:
        cur = ctx.start
        if not ctx.world.edges[cur]:
            return [cur]
        cands, costs = _candidate_costs(
            ctx,
            float(self.params.get("w_heat", 22.0)),
            float(self.params.get("w_smoke", 9.0)),
            float(self.params.get("w_crowd", 3.5)),
        )
        if not cands:
            return [cur]
        return [cur, cands[min(range(len(costs)), key=costs.__getitem__)]]


# ---------------------------------------------------------------------------
# 类脑决策核（率编码 + LIF）
# ---------------------------------------------------------------------------
@register_algorithm
class EvacSNNAgent(EvacuationAlgorithm):
    algo_id = "evac_snn"
    display_name = "疏散个体·类脑决策核"
    description = "率编码 + LIF 脉冲积分做方向选择（确定性脉冲，稀疏事件驱动）"
    color = "#a855f7"
    uses_crowd_field = True
    default_params = {"w_heat": 22.0, "w_smoke": 9.0, "w_crowd": 3.5, "T": 16, "beta": 0.9}

    def _decide(self, ctx: PlanContext) -> Tuple[Optional[Coord], float]:
        cands, costs = _candidate_costs(
            ctx,
            float(self.params.get("w_heat", 22.0)),
            float(self.params.get("w_smoke", 9.0)),
            float(self.params.get("w_crowd", 3.5)),
        )
        if not cands:
            return None, 0.0
        return _snn_decide(cands, costs, int(self.params.get("T", 16)), float(self.params.get("beta", 0.9)))

    def plan(self, ctx: PlanContext) -> List[Coord]:
        cur = ctx.start
        if not ctx.world.edges[cur]:
            return [cur]
        nxt, _rate = self._decide(ctx)
        if nxt is None:
            return [cur]
        return [cur, nxt]


# ---------------------------------------------------------------------------
# 类脑决策核 + 消防演习（预习路线）
# ---------------------------------------------------------------------------
@register_algorithm
class EvacDrillAgent(EvacSNNAgent):
    algo_id = "evac_drill"
    display_name = "疏散个体·类脑决策核+消防演习"
    description = "按消防演习预习的无火最短路线优先疏散，被封堵/致命时回退到类脑决策核"
    color = "#f59e0b"
    uses_crowd_field = True
    default_params = {"w_heat": 22.0, "w_smoke": 9.0, "w_crowd": 3.5, "T": 16, "beta": 0.9,
                      "drill_path": "artifacts/drill_routes.json"}

    def __init__(self, params: Optional[Dict] = None):
        super().__init__(params)
        self._origin: Optional[Coord] = None
        self._mem: Optional[List[Coord]] = None

    def plan(self, ctx: PlanContext) -> List[Coord]:
        cur = ctx.start
        if self._origin is None:
            self._origin = cur
            routes = _load_drill_routes(str(self.params.get("drill_path", "artifacts/drill_routes.json")))
            self._mem = routes.get(cur)
        # 只在室内「逃往出口」阶段沿预习路线；拥堵/封路/致命时回退到类脑决策核
        if ctx.phase == PHASE_TO_EXIT and self._mem and cur in self._mem:
            i = self._mem.index(cur)
            if i + 1 < len(self._mem):
                nxt = self._mem[i + 1]
                t1 = ctx.start_tick + 1
                c_map = ctx.crowd_field.get(t1) if ctx.crowd_field else None
                congested = bool(c_map and c_map.get(nxt, 0) >= 1)
                if (
                    nxt in ctx.world.edges[cur]
                    and nxt not in ctx.blocked_cells
                    and not ctx.hazard.is_lethal(nxt, t1)
                    and not congested
                ):
                    return [cur, nxt]
        return super().plan(ctx)
