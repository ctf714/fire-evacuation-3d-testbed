"""果蝇中央复合体（CX）导航器插件。

自动发现：放进 ``evacuation/custom/`` 即被 ``algorithms._load_custom_plugins()`` 导入并注册，
不需要改 ``evacuation/custom_algorithms.py``，也不会与他人的 PR 冲突。

四个模块（对应 Hulse et al. 2021 描述的三个 CX 导航模体 + 网格动作量化）：
- M1 环吸引子航向估计：8 个航向单元，外部驱动来自实际位移；
- M2 PFL3 对手门控：目标方向群体在朝向两侧的放电差 → 转向；
- M3 LPLC2/LC4 looming 逃逸：扇区热烟覆盖率 E 与扩张率 Ė → TTC 阈值 → GF 逃逸窗口；
- M4 动作量化：水平格按目标朝向，楼梯格按势场净下降。

约束：只消费几何测地势场与火烟场；遵守 ``ctx.blocked_cells``；``to_assembly`` 阶段消费
``ctx.targets``（引擎传入的「尚未被占用」集合格），不修改共享物理规则。
自检：``python -m evacuation.custom.fly_cx``
"""
from __future__ import annotations

import math
import threading
from typing import List, Optional

from evacuation.algorithms import EvacuationAlgorithm, PlanContext, register_algorithm
from evacuation.reward import PHASE_TO_ASSEMBLY
from evacuation.world import Coord

_BINS = 8
_STEP = math.tau / _BINS  # 45°
_HALF = math.pi / 2  # 网格步长只有 90° 转向，等价于果蝇的扫视式转向
_SIN = [math.sin(i * _STEP) for i in range(_BINS)]
_COS = [math.cos(i * _STEP) for i in range(_BINS)]
# 环吸引子连接核（cosine 环形核，保证单一 bump 稳定）+ 行归一化因子
_KERNEL = [[math.exp(2.5 * math.cos((i - j) * _STEP)) for j in range(_BINS)] for i in range(_BINS)]
_KSUM = [sum(r) for r in _KERNEL]
# 感受野几何缓存（跨 agent 共享，纯几何、与火场无关）；只在无封路时缓存
# shortcut: 用 id(world) 作键依赖「一个进程只构建一个世界」，若未来支持热切换世界需改为内容哈希
_GEO: dict = {}
_GEO_LOCK = threading.Lock()


@register_algorithm
class FlyCentralComplexNavigator(EvacuationAlgorithm):
    """环吸引子航向 + PFL3 目标向量 + looming 逃逸的单步策略；纯 stdlib、确定性、无手调代价权重。"""

    algo_id = "fly_cx"
    display_name = "果蝇中央复合体导航 (CX)"
    description = "环吸引子航向 + PFL3 目标向量 + looming 逃逸的单步策略；纯 stdlib、确定性、无手调代价权重"
    color = "#facc15"
    uses_crowd_field = False
    default_params = {
        "ring_gain": 0.35,  # 航向环跟随实际位移的强度
        "vision_radius": 4,  # 视流感受半径（格）
        "coverage_min": 0.30,  # LPLC2 通道：扇区热烟覆盖率阈值（实测火在视野中占比的拐点约 0.3）
        "ttc_deadline": 6.0,  # LC4 通道：允许的碰撞剩余 tick 数
        "escape_ticks": 3,  # 逃逸窗口长度
    }

    def __init__(self, params: Optional[dict] = None):
        super().__init__(params)
        self._h: Optional[List[float]] = None  # 航向环 8 个单元
        self._tick = -1
        self._ck = None  # 决策缓存键 (tick, start)：同一 tick 内可能被调用两次
        self._cv: List[Coord] = []
        self._escape = 0  # 剩余逃逸 tick
        self._escape_sign = 0
        self._refractory = 0

    # -- 几何感受野 -----------------------------------------------------------
    @staticmethod
    def _bearing_bin(v: Coord, origin: Coord) -> Optional[int]:
        dx, dz = v[0] - origin[0], v[2] - origin[2]
        if dx == 0 and dz == 0:  # 正上/正下的楼梯格不进视流扇区
            return None
        return int(round(math.atan2(dz, dx) / _STEP)) % _BINS

    @classmethod
    def _ring(cls, world, pos: Coord, radius: int, blocked) -> list:
        """沿 world.edges 洪泛 radius 步，返回 [(cell, 方位bin, 距离权重)]。

        封路格既不进入结果、也不被穿越（与 ``planner.py`` 一样把 blocked 当硬障碍）。
        """
        key = (id(world), pos, radius)
        if not blocked:  # 有封路时结果随封路变化，不做缓存
            with _GEO_LOCK:
                cached = _GEO.get(key)
            if cached is not None:
                return cached
        cells = []
        seen = {pos}
        frontier = [pos]
        for d in range(1, radius + 1):
            nxt = []
            for u in frontier:
                for v in world.edges.get(u, ()):
                    if v in seen:
                        continue
                    seen.add(v)
                    if v in blocked:
                        continue
                    nxt.append(v)
                    b = cls._bearing_bin(v, pos)
                    if b is not None:
                        cells.append((v, b, 1.0 / (1.0 + d)))
            frontier = nxt
            if not frontier:
                break
        if not blocked:
            with _GEO_LOCK:
                _GEO[key] = cells
        return cells

    # -- M3 视流逃逸 ----------------------------------------------------------
    def _loom(self, ctx: PlanContext, theta: float) -> int:
        """GF 判决：返回逃逸转向符号（+1 / -1），0 表示不触发。"""
        r = int(self.params["vision_radius"])
        if ctx.local_vision_radius is not None:
            r = min(r, int(ctx.local_vision_radius))
        cells = self._ring(ctx.world, ctx.start, r, ctx.blocked_cells)
        if not cells:
            return 0
        hb = int(round(theta / _STEP)) % _BINS
        t = ctx.hazard.clamp_t(ctx.start_tick)
        t1 = ctx.hazard.clamp_t(ctx.start_tick + 1)
        haz = ctx.hazard
        h0, s0, h1, s1 = haz.heat[t], haz.smoke[t], haz.heat[t1], haz.smoke[t1]

        e = [0.0] * 4  # LPLC2：扇区热烟覆盖率
        de = [0.0] * 4  # LC4：覆盖率的一阶扩张率
        wt = [0.0] * 4
        for c, b, w in cells:
            d = (b - hb) % _BINS
            if d == 4 or d == -4:
                k = 2
            elif -1 <= d <= 1:
                k = 0
            elif d > 1:
                k = 1
            else:
                k = 3
            v0 = min(1.0, h0.get(c, 0.0) + s0.get(c, 0.0))
            v1 = min(1.0, h1.get(c, 0.0) + s1.get(c, 0.0))
            e[k] += v0 * w
            de[k] += (v1 - v0) * w
            wt[k] += w

        cov_min = float(self.params["coverage_min"])
        best, best_ttc = 0, 1e9
        for k in range(4):
            if wt[k] <= 0.0:
                continue
            ek = e[k] / wt[k]
            dk = de[k] / wt[k]
            if ek < cov_min or dk <= 1e-4:  # 只对「够大 + 还在扩张」的扇区响应
                continue
            ttc = ek / dk
            if ttc < best_ttc:
                best, best_ttc = k, ttc
        if best_ttc > float(self.params["ttc_deadline"]):
            return 0
        # 背离最紧急扇区：0 前（选更冷的一侧）/1 +θ 侧/2 后（保持航向，不误判成侧转）/3 -θ 侧
        if best == 1:
            return -1
        if best == 3:
            return 1
        if best == 2:
            return 0
        return 1 if e[3] <= e[1] else -1

    # -- 主决策 ---------------------------------------------------------------
    def plan(self, ctx: PlanContext) -> List[Coord]:
        key = (ctx.start_tick, ctx.start)
        if self._ck == key:
            return list(self._cv)
        path = self._decide(ctx, ctx.start_tick != self._tick)
        self._ck, self._cv, self._tick = key, list(path), ctx.start_tick
        return path

    def _decide(self, ctx: PlanContext, new_tick: bool) -> List[Coord]:
        start, t = ctx.start, ctx.start_tick
        t1 = min(t + 1, ctx.hazard.total_ticks)
        world, hazard, pf, blocked = ctx.world, ctx.hazard, ctx.potential_field, ctx.blocked_cells
        p0 = pf.get(start, 999.0)

        # M2 前置：目标方向群体（8 个罗盘单元）= 半径 2 内测地距离的加权下降量
        g = [0.0] * _BINS
        for c, b, w in self._ring(world, start, 2, blocked):
            d = p0 - pf.get(c, p0)
            if d > 0.0:
                g[b] += w * d
        tot = sum(g)
        g = [v / tot for v in g] if tot > 1e-9 else [1.0 / _BINS] * _BINS

        # M1 航向环：递归平滑 + 实际位移驱动（格子世界的位移本身就是朝向，无角速度可积分）
        if self._h is None:
            self._h = list(g)
        elif ctx.prev_pos is not None and ctx.prev_pos != start:
            obs = self._bearing_bin(start, ctx.prev_pos)
            if obs is not None:
                a = float(self.params["ring_gain"])
                h = self._h
                self._h = [
                    (1.0 - a) * sum(_KERNEL[i][j] * h[j] for j in range(_BINS)) / _KSUM[i]
                    + a * (1.0 if i == obs else 0.0)
                    for i in range(_BINS)
                ]
        h = self._h
        top = max(h) or 1.0
        h = [(v / top) ** 2 for v in h]  # 锐化，防止反复卷积把 bump 抹平成均匀分布
        sm = sum(h) or 1.0
        self._h = h = [v / sm for v in h]
        vx = sum(h[i] * _COS[i] for i in range(_BINS))
        vy = sum(h[i] * _SIN[i] for i in range(_BINS))
        theta = math.atan2(vy, vx) if vx * vx + vy * vy > 1e-12 else 0.0

        # M2 PFL3 对手门控：目标群体在朝向两侧的放电差 → 转向偏差 ∈ [-1, 1]
        right = sum(g[j] * max(0.0, math.sin(j * _STEP - theta)) for j in range(_BINS))
        left = sum(g[j] * max(0.0, math.sin(theta - j * _STEP)) for j in range(_BINS))
        steer = (right - left) / (right + left + 1e-9)

        # M3：每个新 tick 推进一次逃逸窗口与不应期
        if new_tick:
            self._escape = max(0, self._escape - 1)
            self._refractory = max(0, self._refractory - 1)
            if self._escape == 0 and self._refractory == 0:
                sign = self._loom(ctx, theta)
                if sign:
                    self._escape = int(self.params["escape_ticks"])
                    self._refractory = self._escape + 2
                    self._escape_sign = sign
        turn = _HALF * (self._escape_sign if self._escape > 0 else steer)

        # M4 动作量化：封路格与致死格剔除（已被封在里面的个体允许走出）
        in_blocked = start in blocked
        nbs = [
            nb
            for nb in world.edges.get(start, ())
            if not hazard.is_lethal(nb, t1) and not (nb in blocked and not in_blocked)
        ]
        if not nbs:
            return [start]
        # to_assembly 阶段消费 ctx.targets：只挑尚未被占用的集合格，避免与他人抢同一格
        if ctx.phase == PHASE_TO_ASSEMBLY:
            free = [nb for nb in nbs if nb in ctx.targets]
            if free:
                nbs = free

        horiz = [nb for nb in nbs if nb[1] == start[1]]
        best = None
        if horiz:
            best = max(
                horiz,
                key=lambda nb: (
                    round(
                        math.cos(math.atan2(nb[2] - start[2], nb[0] - start[0]) - theta - turn),
                        6,
                    ),
                    world.clearance.get(nb, 1),
                    -pf.get(nb, 999.0),
                ),
            )
        if best is None or pf.get(best, 999.0) >= p0:
            desc = min(nbs, key=lambda nb: pf.get(nb, 999.0))
            if pf.get(desc, 999.0) < p0 and (self._escape == 0 or best is None):
                best = desc
        if best not in nbs:  # 契约校验：返回值必须是真实相邻格
            return [start]
        return [start, best]


if __name__ == "__main__":  # 自检：python -m evacuation.custom.fly_cx

    class _World:  # 3 格走廊 + 顶端一格竖直楼梯
        edges = {
            (0, 0, 0): [(1, 0, 0)],
            (1, 0, 0): [(0, 0, 0), (2, 0, 0)],
            (2, 0, 0): [(1, 0, 0), (2, 1, 0)],
            (2, 1, 0): [(2, 0, 0)],
        }
        clearance: dict = {}

    class _Hazard:
        total_ticks = 1
        heat = [{(1, 0, 0): 0.6}, {(1, 0, 0): 0.95}]
        smoke = [{}, {}]

        @staticmethod
        def clamp_t(t):
            return min(max(t, 0), 1)

    class _Ctx:
        world, hazard, start, start_tick, local_vision_radius = _World, _Hazard, (0, 0, 0), 0, None
        blocked_cells: set = set()

    bin_of = FlyCentralComplexNavigator._bearing_bin
    ring_of = FlyCentralComplexNavigator._ring
    assert bin_of((1, 0, 0), (0, 0, 0)) == 0 and bin_of((0, 0, 1), (0, 0, 0)) == 2
    assert bin_of((2, 1, 0), (0, 0, 0)) is not None  # 正上方格不进扇区但水平投影仍可定方位
    ring = ring_of(_World, (0, 0, 0), 2, set())
    assert [c[0] for c in ring] == [(1, 0, 0), (2, 0, 0)] and ring[1][2] < ring[0][2]
    # 封路格既不被穿越也不出现在感受野里
    assert ring_of(_World, (0, 0, 0), 4, {(1, 0, 0)}) == []

    alg = FlyCentralComplexNavigator()
    alg.params["vision_radius"] = 2
    # 前方热烟覆盖率 0.36（>0.30）且一个 tick 内涨到 0.57 → GF 应发放并给出非零转向
    assert alg._loom(_Ctx, 0.0) != 0
    _Hazard.heat = [{}, {}]  # 无火烟 → 不发放
    assert alg._loom(_Ctx, 0.0) == 0
    print("fly_cx self-check ok")
