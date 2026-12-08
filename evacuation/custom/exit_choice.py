"""自定义算法接入：把 ped 项目的「出口选择」决策层接到 3D 测试台。

算法（重启 run_viewer.py 后自动出现在下拉框）：
  rule_exit_choice        规则基线：只按步行距离选最近出口（等价 sim_core 的 nearest 规则）
  rule_exit_choice_queue  规则基线：步行距离 + 排队惩罚（排队人数折算成米数）
  llm_exit_choice         大模型：复用包内 exit_choice_decider.LLMDecider（OpenAI 兼容接口），
                          并额外输出行为风格 fastest/balanced/cautious/avoid_crowd

共同机制：
  - 在「去出口」阶段，每个智能体先选一个出口（规则或 LLM）；
  - 再用测试台的 RewardDrivenPlanner 在所选出口的测地势场上避火避烟寻路；
  - 出口被火烧到 / 被封路切断时强制改选；平时每个体最多改派 max_switches 次；
  - 首次有效选口不算「改派」，t=0 第一轮无人群信息的预规划也不会消耗改派预算；
  - 到达室外集合点阶段不涉及出口选择，直接交给 RewardDrivenPlanner。
  - LLM 可在选出口时附带一个行为风格，映射成规划器 RewardConfig 的权重增量；
    评分/审计仍用原始 RewardConfig，避免“自己给自己打分”。

依赖与配置：
  - 决策器已收拢为包内模块 ``evacuation/custom/exit_choice_decider.py``，
    不再从仓库上级目录动态加载外部 decision.py。
  - LLM 配置与 ped/llm_env.sh 一致，也支持 EVAC_ 前缀：
      LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
      EVAC_LLM_BUDGET      每次仿真最多调用大模型的次数（默认 600）
      EVAC_LLM_TUNE_REWARD 设为 0 可关闭 LLM 对奖励权重的调整（做消融用）
  - 网页端「出口决策 LLM」输入框可在每次仿真前覆盖凭据，仅驻留进程内存。

没有 Key、网络失败或解析失败时，llm_exit_choice 自动退回规则，不会中断仿真。
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from evacuation.algorithms import EvacuationAlgorithm, PlanContext, register_algorithm
from evacuation.custom import exit_choice_decider as _DECISION
from evacuation.planner import RewardDrivenPlanner
from evacuation.world import Coord

_HERE = Path(__file__).resolve()

# LLM 能选的离散行为风格 -> RewardConfig 覆盖项。
# 只改规划器的权重，不改 crowd.py 里用于评分/审计的 cfg。
STYLE_DELTAS: Dict[str, Dict[str, float]] = {
    "balanced": {},
    "fastest": {
        "step_time_cost": -1.6,
    },
    "cautious": {
        "heat_weight": -40.0,
        "smoke_weight": -16.0,
        "fire_margin_weight": -24.0,
        "low_clearance_smoke_weight": -4.5,
    },
    "avoid_crowd": {
        "crowd_cell_weight": -11.0,
        "crowd_local_weight": -4.0,
    },
}


def _make_rule():
    return _DECISION.RuleDecider("nearest", lambda e, d, q: d[e], 1.0)


def _make_queue_rule(queue_weight: float = 2.0):
    w = float(queue_weight)
    return _DECISION.RuleDecider("queue", lambda e, d, q: d[e] + w * q[e], 1.0)


# ---------------------------------------------------------------------------
# 带行为风格的 LLM 决策器：仍是一行 JSON，只是多一个 style 字段
# ---------------------------------------------------------------------------

_STYLE_PREFIX = "__style__:"


class _StyleLLMDecider(_DECISION.LLMDecider):
    """在 LLMDecider 上增加 style 解析。

    模型输出示例：
        {"exit": "E2", "style": "cautious", "why": "北侧烟大"}
    style 会在 _ExitChoiceBase 中映射为 RewardConfig 的覆盖项，
    只影响后续 RewardDrivenPlanner 的寻路权重。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.styles: Dict[object, str] = {}

    def propose(self, obs, options):
        choice, gain = super().propose(obs, options)
        raw = self.notes.get(obs["agent_id"], "")
        style = "balanced"
        if raw.startswith(_STYLE_PREFIX):
            payload = raw[len(_STYLE_PREFIX):]
            token, _, why = payload.partition("|")
            token = token.strip().lower()
            if token in STYLE_DELTAS:
                style = token
            self.notes[obs["agent_id"]] = why
        self.styles[obs["agent_id"]] = style
        return choice, gain

    def _key(self, obs, options):
        # 当前风格、是否调参、火烟观测都会写进 prompt，因此也要进缓存 key。
        hazards = obs.get("hazards") or {}
        hazard_key = tuple(
            (
                round(float(hazards.get(e, {}).get("smoke", 0.0)), 2),
                round(float(hazards.get(e, {}).get("heat", 0.0)), 2),
                round(float(hazards.get(e, {}).get("fire", 0.0)), 2),
                round(float(hazards.get(e, {}).get("route_smoke", 0.0)), 2),
                round(float(hazards.get(e, {}).get("route_heat", 0.0)), 2),
                round(float(hazards.get(e, {}).get("route_fire", 0.0)), 2),
            )
            for e in options
        )
        local = obs.get("local_hazard") or {}
        local_key = (
            round(float(local.get("smoke", 0.0)), 2),
            round(float(local.get("heat", 0.0)), 2),
        )
        return super()._key(obs, options) + (
            obs.get("style", "balanced"),
            obs.get("tune_reward", True),
            hazard_key,
            local_key,
        )

    def _user_prompt(self, obs, options):
        base = super()._user_prompt(obs, options)
        if not obs.get("tune_reward", True):
            return base
        lines = base.split("\n")
        current = obs.get("style", "balanced")
        hazards = obs.get("hazards") or {}
        hazard_line = ""
        if hazards:
            parts = []
            for e in options:
                h = hazards.get(e) or {}
                parts.append(
                    f"{e} 路线烟峰值{h.get('route_smoke', 0.0):.2f}/"
                    f"热{h.get('route_heat', 0.0):.2f}/火{h.get('route_fire', 0.0):.2f}"
                    f"、出口到点烟{h.get('smoke', 0.0):.2f}/热{h.get('heat', 0.0):.2f}"
                )
            local = obs.get("local_hazard") or {}
            hazard_line = (
                "各出口的路线危险度（途中峰值）与到点危险度："
                + "，".join(parts)
                + f"。你当前位置 烟{local.get('smoke', 0.0):.2f}/"
                f"热{local.get('heat', 0.0):.2f}。"
            )
        style_line = (
            f"你当前的行为风格：{current}。可选风格："
            "fastest（赶时间，少绕路）、balanced（均衡）、"
            "cautious（远离火烟）、avoid_crowd（避开拥堵）。"
            "若某个出口路线烟/热/火明显偏高，应选 cautious 或改走更干净的出口；"
            "若各路线都很干净且想少绕路，可选 fastest；若目标出口排队明显多，可选 avoid_crowd。"
            "风格会改变你后续寻路对时间、火烟和拥堵的权重；"
            "如果当前风格仍然合适就保持，不要频繁改变。"
        )
        insert = ([hazard_line] if hazard_line else []) + [style_line]
        # 最后一行是 JSON 输出要求，把说明插在它前面。
        if len(lines) > 1:
            lines = lines[:-1] + insert + [lines[-1]]
        else:
            lines.extend(insert)
        lines[-1] = lines[-1].replace(
            '{"exit": "出口名", "why": "不超过20字的理由"}',
            '{"exit": "出口名", "style": "fastest|balanced|cautious|avoid_crowd", '
            '"why": "不超过20字的理由"}',
        )
        lines[-1] = lines[-1].replace(
            '{"exit": "出口名"}',
            '{"exit": "出口名", "style": "fastest|balanced|cautious|avoid_crowd"}',
        )
        return "\n".join(lines)

    @staticmethod
    def _parse(text, options):
        choice, why = _DECISION.LLMDecider._parse(text, options)
        style = ""
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                data = json.loads(match.group(0))
                style = str(data.get("style", "")).strip().lower()
            except (json.JSONDecodeError, TypeError):
                pass
        if style in STYLE_DELTAS:
            return choice, f"{_STYLE_PREFIX}{style}|{why}"
        return choice, why


# ---------------------------------------------------------------------------
# 共享 LLM 决策器（所有智能体共用一个，缓存与预算才有效）
# ---------------------------------------------------------------------------

_LLM_LOCK = threading.Lock()
_LLM_READY = False
_LLM = None
# 网页端每次运行传入的凭据（仅存进程内存，不写盘、不进 bundle）。
# 空字符串表示该字段不覆盖，回退到环境变量/默认值。
_LLM_OVERRIDE: Dict[str, str] = {}

# 每次仿真的算法实例：server 在 run 结束后从这里收集风格历史，
# 不需要修改核心评测引擎 crowd.py。
_RUN_LOCK = threading.Lock()
_RUN_INSTANCES: Dict[str, "_ExitChoiceBase"] = {}


def _env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def configure_llm(*, api_key: str = "", base_url: str = "", model: str = "") -> None:
    """设置本次仿真使用的出口决策 LLM 凭据，并重建共享决策器。

    由网页端「出口决策 LLM」输入框传入；留空的字段继续使用环境变量
    （``LLM_API_KEY`` / ``LLM_BASE_URL`` / ``LLM_MODEL``，即 ``llm_env.sh``）。
    重建决策器会同时重置请求缓存与调用预算，因此每次仿真都有独立的
    ``EVAC_LLM_BUDGET`` 配额，不需要重启网页后端。
    """
    global _LLM, _LLM_READY
    with _LLM_LOCK:
        _LLM_OVERRIDE.clear()
        for name, value in (("api_key", api_key), ("base_url", base_url), ("model", model)):
            value = (value or "").strip()
            if value:
                _LLM_OVERRIDE[name] = value
        _LLM = None
        _LLM_READY = False


def begin_run() -> None:
    """每次 /api/simulate 开始时调用：清空上一轮的实例与 LLM 预算。"""
    global _LLM, _LLM_READY
    with _RUN_LOCK:
        _RUN_INSTANCES.clear()
    with _LLM_LOCK:
        _LLM = None
        _LLM_READY = False


def attach_run_metadata(result: dict) -> None:
    """把出口选择与风格历史附到 crowd 结果的 agent 上（server 后处理）。"""
    agents = result.get("agents") or []
    with _RUN_LOCK:
        instances = dict(_RUN_INSTANCES)
    for agent in agents:
        inst = instances.get(str(agent.get("id")))
        if inst is None:
            continue
        agent["style_history"] = [list(item) for item in inst.style_history]
        agent["exit_choice"] = {
            "initial_exit": inst.initial_exit,
            "current_exit": inst.current_exit,
            "switches": inst.switch_count,
            "initial_style": inst.initial_style,
            "current_style": inst.current_style,
        }


def _get_llm():
    global _LLM_READY, _LLM
    with _LLM_LOCK:
        if _LLM_READY:
            return _LLM
        _LLM_READY = True
        api_key = _LLM_OVERRIDE.get("api_key") or _env("EVAC_LLM_API_KEY", "LLM_API_KEY")
        if not api_key:
            print(
                "[exit-choice] 未设置出口决策 LLM 的 API Key（网页输入框或环境变量 LLM_API_KEY），"
                "llm_exit_choice 将退回规则。可在 WSL 里 source ../llm_env.sh 后再启动。",
                file=sys.stderr,
            )
            return None
        base_url = _LLM_OVERRIDE.get("base_url") or _env(
            "EVAC_LLM_BASE_URL", "LLM_BASE_URL", default="https://api.deepseek.com/v1"
        )
        model = _LLM_OVERRIDE.get("model") or _env("EVAC_LLM_MODEL", "LLM_MODEL", default="deepseek-chat")
        instruction = _env(
            "EVAC_LLM_INSTRUCTION",
            default=(
                "这是三维教学楼疏散场景，每个格子约 1 米。"
                "请综合步行距离、出口前排队人数和已关闭出口，选择最安全的出口。"
            ),
        )
        try:
            budget = int(_env("EVAC_LLM_BUDGET", default="600"))
        except ValueError:
            budget = 600
        try:
            timeout = float(_env("EVAC_LLM_TIMEOUT", default="12"))
        except ValueError:
            timeout = 12.0
        try:
            _LLM = _StyleLLMDecider(
                api_key,
                base_url,
                model,
                timeout=timeout,
                budget=budget,
                explain=True,
                instruction=instruction,
                fallback=_make_rule(),
            )
        except Exception as exc:
            print(f"[exit-choice] LLM 初始化失败，退回规则: {exc}", file=sys.stderr)
            _LLM = None
            return None
        source = "网页输入" if _LLM_OVERRIDE.get("api_key") else "环境变量"
        print(
            f"[exit-choice] LLM 就绪({source}): {base_url} / {model}（budget={budget} 次/次仿真）",
            file=sys.stderr,
        )
        return _LLM


# ---------------------------------------------------------------------------
# 出口测地势场缓存（世界拓扑不变，只随封路变化重算）
# ---------------------------------------------------------------------------


class _ExitGeodesy:
    def __init__(self) -> None:
        self._world_ref = None
        self._table: List[Tuple[str, Coord, str]] = []
        self._blocked_fp: Optional[frozenset] = None
        self._fields: Dict[Tuple[str, Coord], Dict[Coord, float]] = {}
        self._lock = threading.Lock()

    def table(self, world) -> List[Tuple[str, Coord, str]]:
        with self._lock:
            if world is not self._world_ref:
                self._world_ref = world
                self._table = self._load_scenario_table(world)
                self._blocked_fp = None
                self._fields = {}
            return self._table

    @staticmethod
    def _load_scenario_table(world) -> List[Tuple[str, Coord, str]]:
        scenario = _HERE.parents[2] / "scenario.json"
        try:
            data = json.loads(scenario.read_text(encoding="utf-8"))
        except Exception:
            return []
        table: List[Tuple[str, Coord, str]] = []
        seen: Set[Coord] = set()
        for idx, ex in enumerate(data.get("exits", [])):
            try:
                cell = world.snap_node(
                    tuple(int(v) for v in ex["position"]), max_floor=1
                )
            except Exception:
                continue
            if cell in seen:
                continue
            seen.add(cell)
            table.append(
                (
                    str(ex.get("id") or f"E{idx + 1}"),
                    cell,
                    str(ex.get("name") or ""),
                )
            )
        return table

    def fields(
        self,
        world,
        exits: List[Tuple[str, Coord, str]],
        blocked: Set[Coord],
    ) -> Dict[str, Dict[Coord, float]]:
        with self._lock:
            fp = frozenset(blocked)
            if fp != self._blocked_fp:
                self._fields = {}
                self._blocked_fp = fp
            blocked_set = set(blocked)
            out: Dict[str, Dict[Coord, float]] = {}
            for label, cell, _name in exits:
                key = (label, cell)
                if key not in self._fields:
                    self._fields[key] = world.geodesic_distances(
                        [cell], blocked=blocked_set
                    )
                out[label] = self._fields[key]
            return out


_GEO = _ExitGeodesy()


def _active_exits(world, targets: Set[Coord]) -> List[Tuple[str, Coord, str]]:
    """把引擎给的出口格集合映射成有名字的出口；未知出口用 X1..Xn 命名。"""
    table = _GEO.table(world)
    active = [(label, cell, name) for label, cell, name in table if cell in targets]
    known = {cell for _label, cell, _name in active}
    extra = sorted(cell for cell in targets if cell not in known)
    for idx, cell in enumerate(extra):
        active.append((f"X{idx + 1}", cell, ""))
    return active


def _xz_distance(a: Coord, b: Coord) -> int:
    # 与 crowd.py 统计 exit_used 的口径一致：只看水平面 x/z
    return abs(a[0] - b[0]) + abs(a[2] - b[2])


def _nearest_exit_label(cell: Coord, table: List[Tuple[str, Coord, str]]) -> str:
    return min(table, key=lambda item: _xz_distance(item[1], cell))[0]


def _directly_reachable(
    world,
    field: Dict[Coord, float],
    start: Coord,
    label: str,
    cell: Coord,
    exit_cells: Set[Coord],
    table: List[Tuple[str, Coord, str]],
) -> bool:
    """沿该出口的最短路下降，判断会不会先踩到别的出口或室外。

    3D 测试台在“踩到任意出口格或室外格”时就判定疏散完成；如果 LLM 选了远处
    出口、但路线先经过近处出口/庭院，实际会从近处出去。这里把这类出口从
    候选里剔除，保证“选的出口 = 实际走的出口”。
    """
    if start not in field:
        return False
    cur = start
    for _ in range(3000):
        if cur == cell:
            return True
        next_cell = None
        next_dist = field.get(cur, float("inf"))
        for neighbor in world.edges[cur]:
            value = field.get(neighbor, float("inf"))
            if value < next_dist - 1e-9:
                next_dist = value
                next_cell = neighbor
        if next_cell is None:
            return False
        cur = next_cell
        if cur == cell:
            return True
        if cur in world.outdoor:
            return _nearest_exit_label(cur, table) == label
        if cur in exit_cells:
            return False
    return False


# ---------------------------------------------------------------------------
# 算法基类
# ---------------------------------------------------------------------------


class _ExitChoiceBase(EvacuationAlgorithm):
    uses_crowd_field = True
    decider_kind = "rule"
    tunes_reward = False
    default_params = {
        "decision_interval": 24,
        "max_switches": 1,
        "commit_radius": 5.0,
        "queue_radius": 4.0,
        "horizon": 140,
        "max_expansions": 12000,
    }

    def __init__(self, params: Optional[Dict] = None):
        super().__init__(params)
        self.current_exit: Optional[str] = None
        self.initial_exit: Optional[str] = None
        self.switch_count = 0
        # None 表示「还没有做过任何决定」；t=0 的两轮预规划会用到这一点。
        self.last_decide_tick: Optional[int] = None
        self.current_style = "balanced"
        self.initial_style: Optional[str] = None
        self.style_history: List[Tuple[int, str, str, str]] = []
        # 上一次选口时是否已经有人群占位信息（crowd_field）。
        self._chosen_with_crowd = False
        # 允许在 scenario/params 或环境变量里关掉风格调参，做「LLM 原版 vs +风格」消融。
        tune = bool(self.tunes_reward)
        if tune:
            raw_tune = self.params.get("tune_reward", True)
            if isinstance(raw_tune, str):
                tune = raw_tune.strip().lower() not in ("0", "false", "no", "off")
            else:
                tune = bool(raw_tune)
            env_tune = os.environ.get("EVAC_LLM_TUNE_REWARD")
            if env_tune is not None:
                tune = env_tune.strip().lower() not in ("0", "false", "no", "off")
        self.tunes_reward = tune

    # -- 运行态 --------------------------------------------------------
    def _register_instance(self, agent_id: str) -> None:
        with _RUN_LOCK:
            _RUN_INSTANCES[str(agent_id)] = self

    # -- 决策器 --------------------------------------------------------
    def _decider(self):
        if self.decider_kind == "llm":
            return _get_llm() or _make_rule()
        if self.decider_kind == "queue":
            return _make_queue_rule(float(self.params.get("queue_weight", 2.0)))
        return _make_rule()

    # -- 观测 ----------------------------------------------------------
    @staticmethod
    def _route_hazard(
        ctx: PlanContext,
        field: Dict[Coord, float],
        start: Coord,
        exit_cell: Coord,
        samples: int = 8,
    ) -> Dict[str, float]:
        """沿 start -> 出口的最短路径抽样火烟，估计途中风险。

        用该出口的距离场从 start 贪心下坡即可还原一条最短路；按到达
        各格的预估 tick 采样 smoke/heat/fire，取峰值。出口本身通常在
        室外、几乎无烟，真正有区分度的是楼梯间和走廊，所以必须沿路采样。
        """
        hazard = ctx.hazard
        eta = field.get(start, float("inf"))
        if eta >= 900.0:
            return {"smoke": 0.0, "heat": 0.0, "fire": 0.0}
        last = max(0, hazard.total_ticks - 1)
        path: List[Coord] = [start]
        cell = start
        seen = {start}
        while cell != exit_cell and len(path) < 400:
            best_cell: Optional[Coord] = None
            best_d = field.get(cell, float("inf"))
            for nb in ctx.world.edges.get(cell, ()):
                d = field.get(nb, float("inf"))
                if d < best_d - 1e-9:
                    best_d = d
                    best_cell = nb
            if best_cell is None or best_cell in seen:
                break
            cell = best_cell
            seen.add(cell)
            path.append(cell)
        n = min(samples, len(path))
        idxs = sorted({round(i * (len(path) - 1) / max(1, n - 1)) for i in range(n)})
        smoke = heat = fire = 0.0
        for idx in idxs:
            c = path[idx]
            tick = max(
                0,
                min(ctx.start_tick + int(max(0.0, eta - field.get(c, eta))), last),
            )
            smoke = max(smoke, hazard.get_smoke(c, tick))
            heat = max(heat, hazard.get_heat(c, tick))
            fire = max(fire, hazard.get_fire(c, tick))
        return {"smoke": round(smoke, 2), "heat": round(heat, 2), "fire": round(fire, 2)}

    def _queue_estimates(
        self,
        ctx: PlanContext,
        exits: List[Tuple[str, Coord, str]],
        fields: Dict[str, Dict[Coord, float]],
    ) -> Dict[str, int]:
        radius = float(self.params.get("queue_radius", 4.0))
        queues = {label: 0 for label, _cell, _name in exits}
        if not ctx.crowd_field:
            return queues
        for label, _cell, _name in exits:
            field = fields[label]
            total = 0
            samples = 0
            for dt in (1, 2, 3, 4):
                snapshot = ctx.crowd_field.get(ctx.start_tick + dt)
                if not snapshot:
                    continue
                total += sum(
                    count
                    for cell, count in snapshot.items()
                    if field.get(cell, float("inf")) <= radius
                )
                samples += 1
            if samples:
                queues[label] = int(round(total / samples))
        return queues

    def _observation(
        self,
        ctx: PlanContext,
        exits: List[Tuple[str, Coord, str]],
        fields: Dict[str, Dict[Coord, float]],
        options: List[str],
        closed: List[str],
    ) -> dict:
        distance = {
            label: float(fields[label].get(ctx.start, 999.0))
            for label, _cell, _name in exits
        }
        queues = self._queue_estimates(ctx, exits, fields)
        # 首次决策前还没有目标出口；用最近出口作为参照，而不是选项列表的第一个。
        current = self.current_exit or min(
            options, key=lambda label: distance.get(label, 999.0)
        )
        if current not in distance:
            distance[current] = 999.0
            queues[current] = 0
        # 各出口在「预计到达时刻」的烟/热/火，供大模型判断该保守还是赶时间。
        # 距离按格数≈tick 近似；不可达出口的 999 不参与推算。
        hazard = ctx.hazard
        t_now = max(0, min(ctx.start_tick, hazard.total_ticks - 1))
        hazards: Dict[str, Dict[str, float]] = {}
        for label, cell, _name in exits:
            dist = distance.get(label, 999.0)
            eta = int(dist) if dist < 900.0 else 0
            t_arr = max(0, min(t_now + eta, hazard.total_ticks - 1))
            route = self._route_hazard(ctx, fields[label], ctx.start, cell)
            hazards[label] = {
                "smoke": round(hazard.get_smoke(cell, t_arr), 2),
                "heat": round(hazard.get_heat(cell, t_arr), 2),
                "fire": round(hazard.get_fire(cell, t_arr), 2),
                "route_smoke": route["smoke"],
                "route_heat": route["heat"],
                "route_fire": route["fire"],
            }
        local_hazard = {
            "smoke": round(hazard.get_smoke(ctx.start, t_now), 2),
            "heat": round(hazard.get_heat(ctx.start, t_now), 2),
            "fire": round(hazard.get_fire(ctx.start, t_now), 2),
        }
        floor = ctx.world.floors.get(ctx.start, 0)
        scene = (
            f"一栋 4 层教学楼，室内起火并有烟雾扩散；你当前在 {floor} 层，"
            f"有 {len(options)} 个可用出口"
        )
        return {
            "agent_id": ctx.agent_id,
            "time": float(ctx.start_tick),
            "position": (float(ctx.start[0]), float(ctx.start[2])),
            "distances": distance,
            "queues": queues,
            "hazards": hazards,
            "local_hazard": local_hazard,
            "current": current,
            "initial": self.initial_exit or current,
            "switches": self.switch_count,
            "style": self.current_style,
            "tune_reward": self.tunes_reward,
            "closed": sorted(closed),
            "options": list(options),
            "scene": scene,
        }

    # -- 选出口 --------------------------------------------------------
    def _choose(
        self,
        ctx: PlanContext,
        exits: List[Tuple[str, Coord, str]],
        fields: Dict[str, Dict[Coord, float]],
        options: List[str],
        closed: List[str],
    ) -> None:
        decider = self._decider()
        obs = self._observation(ctx, exits, fields, options, closed)
        try:
            choice, gain = decider.propose(obs, options)
        except Exception as exc:  # 任何异常都不能打断仿真
            print(f"[exit-choice] 决策失败，改用最近出口: {exc}", file=sys.stderr)
            choice, gain = min(
                options, key=lambda e: fields[e].get(ctx.start, 999.0)
            ), float("inf")
        if choice not in options:
            choice = min(options, key=lambda e: fields[e].get(ctx.start, 999.0))
            gain = float("inf")

        # 首次有效选口：不算「改派」，不消耗 max_switches。
        first_choice = self.current_exit is None
        # crowd.py 在 t=0 会预规划两轮：第 1 轮没有 crowd_field，第 2 轮才带上
        # 开局排队占位。这里允许同一 tick 内用带人群信息的观测重做首次选择。
        refresh_initial = (
            not first_choice
            and self.switch_count == 0
            and self.last_decide_tick == ctx.start_tick == 0
            and not self._chosen_with_crowd
            and bool(ctx.crowd_field)
        )
        is_initial = first_choice or refresh_initial

        will_switch = (
            not is_initial
            and choice != self.current_exit
            and (self.current_exit not in options or gain > 1.0)
        )
        # 风格只在首次选口或真正换出口时更新，避免同一出口反复抖动。
        if self.tunes_reward and (is_initial or will_switch):
            style = getattr(decider, "styles", {}).get(ctx.agent_id, "balanced")
            if style not in STYLE_DELTAS:
                style = "balanced"
            if style != self.current_style:
                print(
                    f"[exit-choice] agent {ctx.agent_id} 行为风格={style}"
                    f"（t={ctx.start_tick}）",
                    file=sys.stderr,
                )
            self.current_style = style
            if is_initial:
                self.initial_style = style
                if refresh_initial:
                    # 第 1 轮无人群信息的临时风格记录，由第 2 轮的最终值取代。
                    self.style_history = [
                        item for item in self.style_history
                        if item[0] != ctx.start_tick
                    ]
            self.style_history.append(
                (
                    ctx.start_tick,
                    style,
                    choice,
                    "initial" if is_initial else "exit_change",
                )
            )

        if is_initial:
            self.current_exit = choice
            self.initial_exit = choice
        elif choice != self.current_exit:
            forced = self.current_exit not in options
            if forced or gain > 1.0:
                self.current_exit = choice
                # 出口被封/被烧导致的强制改选不算主动改派。
                if not forced:
                    self.switch_count += 1
        self.last_decide_tick = ctx.start_tick
        self._chosen_with_crowd = bool(ctx.crowd_field)

    # -- 寻路 ----------------------------------------------------------
    def _plan_with(
        self,
        ctx: PlanContext,
        targets: Set[Coord],
        potential_field: Dict[Coord, float],
    ) -> List[Coord]:
        plan_cfg = ctx.reward_cfg
        if self.tunes_reward:
            delta = STYLE_DELTAS.get(self.current_style)
            if delta:
                # 只替换给规划器用的副本；crowd.py 里的评分 cfg 保持默认。
                plan_cfg = replace(ctx.reward_cfg, **delta)
        planner = RewardDrivenPlanner(
            world=ctx.world,
            hazard=ctx.hazard,
            cfg=plan_cfg,
            horizon=int(self.params.get("horizon", 140)),
            max_expansions=int(self.params.get("max_expansions", 12000)),
        )
        return planner.plan(
            start=ctx.start,
            prev_pos=ctx.prev_pos,
            start_tick=ctx.start_tick,
            targets=set(targets),
            potential_field=potential_field,
            phase=ctx.phase,
            crowd_field=ctx.crowd_field,
            local_crowd_field=ctx.local_crowd_field,
            blocked_cells=ctx.blocked_cells,
            local_vision_radius=ctx.local_vision_radius,
        )

    # -- 主接口 --------------------------------------------------------
    def plan(self, ctx: PlanContext) -> List[Coord]:
        self._register_instance(ctx.agent_id)
        if ctx.phase != "to_exit":
            return self._plan_with(ctx, ctx.targets, ctx.potential_field)

        exits = _active_exits(ctx.world, ctx.targets)
        if not exits:
            return self._plan_with(ctx, ctx.targets, ctx.potential_field)

        fields = _GEO.fields(ctx.world, exits, ctx.blocked_cells)
        distance = {
            label: fields[label].get(ctx.start, float("inf"))
            for label, _cell, _name in exits
        }
        available = [label for label in distance if distance[label] != float("inf")]
        if not available:
            return self._plan_with(ctx, ctx.targets, ctx.potential_field)

        table = _GEO.table(ctx.world)
        exit_cells = set(ctx.targets)
        cell_by_label = {label: cell for label, cell, _name in exits}
        options = [
            label
            for label in available
            if _directly_reachable(
                ctx.world,
                fields[label],
                ctx.start,
                label,
                cell_by_label[label],
                exit_cells,
                table,
            )
        ]
        if not options:
            options = available

        all_labels = [label for label, _cell, _name in table]
        closed = [label for label in all_labels if label not in available]

        max_switches = int(self.params.get("max_switches", 1))
        if self.current_exit is None:
            need_decision = True
        else:
            need_decision = self.current_exit not in options
            if not need_decision and self.switch_count < max_switches:
                far = distance.get(self.current_exit, float("inf")) > float(
                    self.params.get("commit_radius", 5.0)
                )
                interval = int(self.params.get("decision_interval", 24))
                waited = (
                    self.last_decide_tick is None
                    or ctx.start_tick - self.last_decide_tick >= interval
                )
                refresh_initial = (
                    self.switch_count == 0
                    and self.last_decide_tick == ctx.start_tick == 0
                    and not self._chosen_with_crowd
                    and bool(ctx.crowd_field)
                )
                need_decision = far and (waited or refresh_initial)

        if need_decision:
            self._choose(ctx, exits, fields, options, closed)

        if self.current_exit not in options:
            self.current_exit = min(options, key=lambda label: distance[label])

        chosen_cell = cell_by_label[self.current_exit]
        path = self._plan_with(ctx, {chosen_cell}, fields[self.current_exit])
        if not path or (len(path) == 1 and ctx.start != chosen_cell):
            return self._plan_with(ctx, ctx.targets, ctx.potential_field)
        return path


# ---------------------------------------------------------------------------
# 注册算法
# ---------------------------------------------------------------------------


@register_algorithm
class RuleExitChoiceAlgorithm(_ExitChoiceBase):
    algo_id = "rule_exit_choice"
    display_name = "规则出口选择（最近出口）"
    description = "基线：只按步行距离选最近出口，避开明火与烟雾；出口被封/被烧时改选"
    color = "#fb923c"
    decider_kind = "rule"


@register_algorithm
class RuleQueueExitChoiceAlgorithm(_ExitChoiceBase):
    algo_id = "rule_exit_choice_queue"
    display_name = "规则出口选择（距离 + 排队惩罚）"
    description = (
        "基线：按步行距离加排队惩罚选出口，排队人数按 queue_weight 米/人折算；"
        "出口被封/被烧时改选"
    )
    color = "#f59e0b"
    decider_kind = "queue"
    default_params = {**_ExitChoiceBase.default_params, "queue_weight": 2.0}


@register_algorithm
class LLMExitChoiceAlgorithm(_ExitChoiceBase):
    algo_id = "llm_exit_choice"
    display_name = "LLM 出口选择（大模型 + 奖励风格）"
    description = (
        "复用包内 exit_choice_decider.LLMDecider：看距离、出口排队与关闭情况选出口，"
        "并输出 fastest/balanced/cautious/avoid_crowd 行为风格，"
        "调整后续规划的时间、火烟与拥堵权重；无 Key 自动退回规则"
    )
    color = "#a855f7"
    decider_kind = "llm"
    tunes_reward = True
    default_params = {**_ExitChoiceBase.default_params, "tune_reward": True}
