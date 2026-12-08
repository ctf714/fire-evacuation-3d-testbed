"""三组对比实验 runner：基础 / 引导员 / 引导员+消防演习。

口径（与课题一致）：
- 基础组      ：无引导员、无演习，逃生者局部盲视野（看不到远处火烟）；
- 引导员组    ：开启平台内置温度推理引导员（广播封锁危险楼梯），逃生者局部盲视野；
- 引导员+演习 ：引导员 + 消防演习预习路线（用全量火烟知识事先算好避火路线并记忆）。

三组使用相同的疏散个体算法（类脑决策核 evac_snn / evac_drill），相同的火源、
出口、起点分布与随机种子，仅在「引导员 / 演习」条件上不同，保证公平对比。

运行：python run_experiment.py
输出：控制台对比表 + artifacts/experiment_report.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

from evacuation.closures import ClosureManager
from evacuation.commander import HeuristicTemperatureCommander
from evacuation.crowd import run_concurrent_crowd_simulation, sample_distributed_starts
from evacuation.hazard import FireIgnition, HazardConfig, HazardField
from evacuation.planner import RewardDrivenPlanner, compute_safe_exits
from evacuation.reward import RewardConfig
from evacuation.sensors import SensorNetwork
from evacuation.world import Coord, load_or_build_world

import evacuation.custom_algorithms as ca

SEEDS = [42, 43, 44]
N_AGENTS = 30
LOCAL_VISION = 10  # 逃生者局部盲视野半径


def build_world_hazard(scenario: dict):
    world = load_or_build_world(Path(scenario["world"]), Path("artifacts/world_3d.json"))
    exits = [world.snap_node(tuple(e["position"]), max_floor=1) for e in scenario["exits"]]
    assemblies = [world.snap_node(tuple(a["position"]), require_indoor=False, max_floor=0)
                  for a in scenario["assemblyPoints"]]
    ignitions = [
        FireIgnition(
            name=ig["name"],
            position=world.snap_node(tuple(ig["position"]), require_indoor=True),
            start_tick=int(ig.get("startTick", 0)),
            initial_intensity=float(ig.get("intensity", 0.85)),
        )
        for ig in scenario["fireSources"]
    ]
    h = scenario.get("hazard", {})
    hcfg = HazardConfig(
        total_ticks=int(h.get("totalTicks", 210)),
        base_fire_spread=float(h.get("baseFireSpread", 0.085)),
        fuel_spread_boost=float(h.get("fuelSpreadBoost", 0.22)),
        upward_buoyancy_fire=float(h.get("upwardBuoyancyFire", 1.45)),
        smoke_emission=float(h.get("smokeEmission", 0.34)),
        smoke_diffusion=float(h.get("smokeDiffusion", 0.22)),
        smoke_upward_boost=float(h.get("smokeUpwardBoost", 2.1)),
        lethal_fire_threshold=float(h.get("lethalFireThreshold", 0.78)),
    )
    hazard = HazardField(world, ignitions, hcfg)
    return world, hazard, exits, assemblies, [ig.position for ig in ignitions]


def make_drill_routes(world, hazard, cfg, starts, exits) -> Dict[str, List[List[int]]]:
    """消防演习：用奖励驱动前瞻 A*（全量火烟知识）在 t=0 为每个起点算好避火路线。"""
    exit_set = set(compute_safe_exits(exits, hazard, 0))
    exit_dist = world.geodesic_distances(list(exit_set))
    routes: Dict[str, List[List[int]]] = {}
    planner = RewardDrivenPlanner(world, hazard, cfg)
    for st in starts:
        path = planner.plan(
            start=st,
            prev_pos=None,
            start_tick=0,
            targets=exit_set,
            potential_field=exit_dist,
            phase="to_exit",
            crowd_field=None,
            local_crowd_field=None,
            blocked_cells=set(),
            local_vision_radius=None,
        )
        routes[f"{st[0]},{st[1]},{st[2]}"] = [list(c) for c in path]
    return routes


def run_one_group(world, hazard, cfg, starts, exits, assemblies, algo, commander, lvr, max_ticks):
    closure_mgr = ClosureManager(world, max_ticks=max_ticks)
    res = run_concurrent_crowd_simulation(
        starts=starts,
        exits=exits,
        assembly_points=assemblies,
        world=world,
        hazard=hazard,
        cfg=cfg,
        algorithm=algo,
        max_ticks=max_ticks,
        replan_interval=8,
        max_workers=8,
        closure_manager=closure_mgr,
        sensor_network=SensorNetwork(world),
        commander=commander,
        local_vision_radius=lvr,
    )
    return res["summary"]


METRICS = [
    "safe_at_assembly",
    "survival_rate",
    "assembly_completion_rate",
    "mean_assembly_tick",
    "mean_exit_tick",
    "mean_final_hp",
    "mean_reward",
    "mean_cum_heat",
    "mean_cum_smoke",
    "congestion_yield_events",
    "exit_balance_entropy",
    "closures_count",
    "broadcasts_count",
    "commander_decisions",
]


def main() -> None:
    scenario = json.loads(Path("scenario.json").read_text(encoding="utf-8"))
    # 不修改共享的 scenario.json：在代码中注入"西侧走廊咽喉火源"，
    # 用于让"消防演习"补上引导员封楼梯管不到的盲区（三组对比的关键）。
    scenario["fireSources"] = list(scenario.get("fireSources", [])) + [
        {"name": "WestCorridor_1F_Chokepoint", "position": [9, 3, 50],
         "startTick": 3, "intensity": 0.90}
    ]
    world, hazard, exits, assemblies, fire_pos = build_world_hazard(scenario)
    cfg = RewardConfig()
    max_ticks = int(scenario.get("hazard", {}).get("totalTicks", 210))

    groups = [
        ("基础（无引导员·无演习）", "evac_snn", "off"),
        ("引导员", "evac_snn", "thermal"),
        ("引导员 + 消防演习", "evac_drill", "thermal"),
    ]

    acc: Dict[str, Dict[str, List[float]]] = {g[0]: {m: [] for m in METRICS} for g in groups}

    for seed in SEEDS:
        starts = sample_distributed_starts(world, fire_pos, count=N_AGENTS, seed=seed)
        routes = make_drill_routes(world, hazard, cfg, starts, exits)
        Path("artifacts").mkdir(exist_ok=True)
        Path("artifacts/drill_routes.json").write_text(json.dumps(routes, ensure_ascii=False))
        ca._DRILL_ROUTES = None  # 强制重新加载本 seed 的演习路线

        for gname, algo, commander_mode in groups:
            commander = HeuristicTemperatureCommander() if commander_mode == "thermal" else None
            t0 = time.perf_counter()
            s = run_one_group(world, hazard, cfg, starts, exits, assemblies, algo, commander, LOCAL_VISION, max_ticks)
            dt = time.perf_counter() - t0
            for m in METRICS:
                acc[gname][m].append(s.get(m))
            print(f"  seed={seed} {gname:<22} surv={s['survival_rate']*100:5.1f}% "
                  f"safe={s['safe_at_assembly']}/{s['num_agents']} HP={s['mean_final_hp']:5.1f} "
                  f"asmTick={s['mean_assembly_tick']} ({dt:.1f}s)", flush=True)

    # 汇总平均
    def avg(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 3) if xs else None

    table = []
    for gname, algo, commander in groups:
        row = {"group": gname, "algo": algo}
        for m in METRICS:
            row[m] = avg(acc[gname][m])
        table.append(row)

    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/experiment_report.json").write_text(
        json.dumps({"seeds": SEEDS, "n_agents": N_AGENTS, "local_vision": LOCAL_VISION, "groups": table},
                   ensure_ascii=False, indent=2)
    )

    print("\n" + "=" * 100)
    print(f"三组对比（{len(SEEDS)} 个种子平均，{N_AGENTS} 个体，局部视野 {LOCAL_VISION}）")
    print("=" * 100)
    print(f"{'指标':<26}{'基础':>14}{'引导员':>16}{'引导员+演习':>18}")
    print("-" * 100)
    for m in METRICS:
        vals = [acc[g[0]][m] for g in groups]
        means = [avg(v) for v in vals]
        fmt = []
        for v in means:
            if v is None:
                fmt.append("—")
            elif isinstance(v, float) and m in ("survival_rate", "assembly_completion_rate"):
                fmt.append(f"{v*100:.1f}%")
            elif isinstance(v, float) and m == "mean_final_hp":
                fmt.append(f"{v:.1f}%")
            else:
                fmt.append(f"{v}")
        print(f"{m:<26}{fmt[0]:>14}{fmt[1]:>16}{fmt[2]:>18}")
    print("=" * 100)


if __name__ == "__main__":
    main()
