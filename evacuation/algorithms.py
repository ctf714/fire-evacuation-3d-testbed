"""Pluggable evacuation algorithm registry and reference reward-driven example.

Only a single reference algorithm (``reward_driven``) is registered by default
to keep this testbed clean. To plug in your own algorithm (heuristic, Social
Force, D* Lite, Q-Learning, DQN, PPO, etc.), see ``ALGORITHM_GUIDE.md`` and add
your class to ``evacuation/custom_algorithms.py``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Type

from evacuation.hazard import HazardField
from evacuation.planner import RewardDrivenPlanner
from evacuation.reward import RewardConfig
from evacuation.world import Coord, EvacuationWorld


@dataclass
class PlanContext:
    """Standardized environment observation & planning bundle passed to every algorithm."""

    agent_id: str
    start: Coord
    prev_pos: Optional[Coord]
    start_tick: int
    targets: Set[Coord]
    potential_field: Dict[Coord, float]
    phase: str
    world: EvacuationWorld
    hazard: HazardField
    reward_cfg: RewardConfig
    crowd_field: Optional[Dict[int, Dict[Coord, int]]] = None
    local_crowd_field: Optional[Dict[int, Dict[Coord, float]]] = None
    fed: float = 0.0
    blocked_cells: Set[Coord] = field(default_factory=set)
    broadcasts: List[dict] = field(default_factory=list)
    local_vision_radius: Optional[int] = None
    params: Dict[str, Any] = field(default_factory=dict)


class EvacuationAlgorithm(ABC):
    """Base interface that every custom evacuation algorithm must implement."""

    algo_id: str = ""
    display_name: str = ""
    description: str = ""
    color: str = "#38bdf8"
    uses_crowd_field: bool = True
    default_params: Dict[str, Any] = {}

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params: Dict[str, Any] = dict(self.default_params)
        if params:
            self.params.update(params)

    @abstractmethod
    def plan(self, ctx: PlanContext) -> List[Coord]:
        """Return a path starting at ``ctx.start`` toward ``ctx.targets``.

        - Must return a list of adjacent 3D walkable coordinates ``[ctx.start, p1, ...]``.
        - Returning a short path (e.g. 1–6 steps for reactive/RL policies) is valid:
          the simulator will automatically invoke ``plan()`` again when the path ends.
        """
        raise NotImplementedError

    @classmethod
    def metadata(cls) -> dict:
        return {
            "id": cls.algo_id,
            "name": cls.display_name,
            "description": cls.description,
            "color": cls.color,
            "usesCrowdField": cls.uses_crowd_field,
            "defaultParams": dict(cls.default_params),
        }


_REGISTRY: Dict[str, Type[EvacuationAlgorithm]] = {}


def register_algorithm(cls: Type[EvacuationAlgorithm]) -> Type[EvacuationAlgorithm]:
    """Decorator to register an ``EvacuationAlgorithm`` subclass for backend & UI use."""
    if not cls.algo_id:
        raise ValueError(f"{cls.__name__} must define a non-empty `algo_id`.")
    _REGISTRY[cls.algo_id] = cls
    return cls


def list_algorithms() -> List[dict]:
    """Return metadata for all registered algorithms (exposed via /api/meta)."""
    return [cls.metadata() for cls in _REGISTRY.values()]


def get_algorithm(algo_id: str, params: Optional[Dict[str, Any]] = None) -> EvacuationAlgorithm:
    """Instantiate a registered algorithm by ID."""
    if algo_id not in _REGISTRY:
        raise KeyError(f"Unknown algorithm '{algo_id}'. Available: {list(_REGISTRY.keys())}")
    return _REGISTRY[algo_id](params=params)


def has_algorithm(algo_id: str) -> bool:
    return algo_id in _REGISTRY


# ---------------------------------------------------------------------------
# Reference Example Algorithm (Reward-Driven Space-Time A*)
# ---------------------------------------------------------------------------

@register_algorithm
class RewardDrivenAlgorithm(EvacuationAlgorithm):
    algo_id = "reward_driven"
    display_name = "奖励函数驱动寻路 (示例)"
    description = "基于分解奖励函数（推进、时间、热辐射、烟雾、近火安全距、瓶颈拥堵）的前瞻时空 A* 参考示例"
    color = "#22d3ee"
    uses_crowd_field = True
    default_params = {"horizon": 140, "max_expansions": 12000}

    def plan(self, ctx: PlanContext) -> List[Coord]:
        planner = RewardDrivenPlanner(
            world=ctx.world,
            hazard=ctx.hazard,
            cfg=ctx.reward_cfg,
            horizon=int(self.params.get("horizon", 140)),
            max_expansions=int(self.params.get("max_expansions", 12000)),
        )
        return planner.plan(
            start=ctx.start,
            prev_pos=ctx.prev_pos,
            start_tick=ctx.start_tick,
            targets=ctx.targets,
            potential_field=ctx.potential_field,
            phase=ctx.phase,
            crowd_field=ctx.crowd_field,
            local_crowd_field=ctx.local_crowd_field,
            blocked_cells=ctx.blocked_cells,
            local_vision_radius=ctx.local_vision_radius,
        )


# Auto-import custom user algorithms so any class registered in:
# 1) ``evacuation/custom_algorithms.py`` (legacy single-file entry)
# 2) any module inside ``evacuation/custom/*.py`` (recommended for multi-PR collaboration)
# becomes immediately available in the CLI and Web UI without merge conflicts.
def _load_custom_plugins() -> None:
    import importlib
    import pkgutil
    import sys

    try:
        import evacuation.custom_algorithms  # noqa: F401
    except Exception as exc:
        print(f"[WARN] Failed to import evacuation.custom_algorithms: {exc}", file=sys.stderr)

    try:
        import evacuation.custom as custom_pkg

        for _finder, mod_name, is_pkg in pkgutil.iter_modules(custom_pkg.__path__):
            if mod_name.startswith("_") or is_pkg:
                continue
            try:
                importlib.import_module(f"evacuation.custom.{mod_name}")
            except Exception as exc:
                print(f"[WARN] Failed to import evacuation.custom.{mod_name}: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"[WARN] Failed to scan evacuation.custom plugins: {exc}", file=sys.stderr)


_load_custom_plugins()
