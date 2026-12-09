"""50 种子全量跑到底 + 10 典型种子筛选 + DeepSeek / 最强引导员批量评测脚本。

核心口径：
1. **不允许未完（跑到底）**：
   - 将火场与仿真上限提升至 ``max_ticks=500``（此时火场已达轰燃稳态），绝大多数局在 110~300 步自然结束；
   - 启用 ``resolve_unfinished_as_incapacitated=True``：若到 ``max_ticks`` 仍有个体被火墙彻底围死或算法死锁无法脱困，
     按轰燃/失陷结算为失能死亡，严格保证每局 ``safe + incapacitated == num_agents``（``unfinished == 0``），
     同时单独记录 ``trapped_at_horizon`` 供审计。
2. **两阶段科学评测**：
   - **Stage 1（50 种子全量离线扫描，seeds=1..50）**：
     - ``S1_30a_lv10``（30 人标准三火源·局部视野 10）：全部 9 个离线个体算法（含 ``shortest_path`` 基线与 ``jupedsim_local``）× 50 种子 = 450 局；
     - ``S3_96a_lv10_sp2``（96 人高密度·局部视野 10·楼梯限流 2）：全部 8 个快速离线个体算法 × 50 种子 = 400 局；
     - 基于 50 种子多维表现（基线难度、算法区分度、规划增益、跨规模反差），分层筛选出 **10 个最具典型性的代表种子**，
       并校验这 10 个种子相对 50 种子全集的均值偏差与排序 Spearman 相关系数。
   - **Stage 2（10 个典型种子全量 DeepSeek & 最强引导员对照）**：
     - 在无引导员（``off``）下补齐 ``llm_exit_choice``（DeepSeek，30 人 & 96 人）与 ``jupedsim_local``（96 人），
       形成 **全部 10 种个体算法在 10 典型种子上的完整零未完横评**；
     - 只设 **最强引导员（``exit_window`` + DeepSeek）** vs **无引导员（``off``）** 对照，
       在 10 典型种子上覆盖 5 个核心个体算法（含 ``shortest_path`` 基线）× 2 工况（30 人 & 96 人限流）。

运行示例：
    set LLM_API_KEY=...
    .venv312\\Scripts\\python.exe run_benchmark.py --out-dir artifacts/benchmarks/full50_deepseek
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from evacuation.algorithms import has_algorithm, list_algorithms
from evacuation.closures import ClosureManager
from evacuation.commander import create_commander
from evacuation.crowd import run_concurrent_crowd_simulation, sample_distributed_starts
from evacuation.custom import exit_choice
import evacuation.custom_algorithms as custom_algos
from evacuation.hazard import FireIgnition, HazardConfig, HazardField
from evacuation.planner import RewardDrivenPlanner, compute_safe_exits
from evacuation.reward import RewardConfig
from evacuation.sensors import SensorNetwork
from evacuation.world import load_or_build_world


ALL_INDIVIDUAL_ALGOS = [
    "shortest_path",
    "reward_driven",
    "evac_rule",
    "evac_snn",
    "evac_drill",
    "fly_cx",
    "rule_exit_choice",
    "rule_exit_choice_queue",
    "llm_exit_choice",
    "jupedsim_local",
]

OFFLINE_ALGOS_30 = [
    "shortest_path",
    "reward_driven",
    "evac_rule",
    "evac_snn",
    "evac_drill",
    "fly_cx",
    "rule_exit_choice",
    "rule_exit_choice_queue",
    "jupedsim_local",
]

OFFLINE_FAST_ALGOS_96 = [
    "shortest_path",
    "reward_driven",
    "evac_rule",
    "evac_snn",
    "evac_drill",
    "fly_cx",
    "rule_exit_choice",
    "rule_exit_choice_queue",
]

COMMANDER_COMPARE_ALGOS = [
    "shortest_path",
    "reward_driven",
    "evac_snn",
    "fly_cx",
    "jupedsim_local",
]

SCENARIOS: Dict[str, dict] = {
    "S1_30a_lv10": {
        "label": "30人·标准三火源·局部视野10",
        "num_agents": 30,
        "local_vision": 10,
        "stair_period": None,
        "extra_fires": [],
    },
    "S3_96a_lv10_sp2": {
        "label": "96人高密度·标准三火源·局部视野10·楼梯限流2",
        "num_agents": 96,
        "local_vision": 10,
        "stair_period": 2,
        "extra_fires": [],
    },
}


# ---------------------------------------------------------------------------
# Process-level worker state (built once per worker process for high throughput)
# ---------------------------------------------------------------------------
_W_CACHE: Dict[str, object] = {}


def _init_worker(scenario_path: str, max_ticks: int, llm_base_url: str, llm_model: str) -> None:
    base_scenario = json.loads(Path(scenario_path).read_text(encoding="utf-8"))
    world = load_or_build_world(Path(base_scenario["world"]), Path("artifacts/world_3d.json"))
    exits = [world.snap_node(tuple(e["position"]), max_floor=1) for e in base_scenario["exits"]]
    assemblies = [
        world.snap_node(tuple(a["position"]), require_indoor=False, max_floor=0)
        for a in base_scenario["assemblyPoints"]
    ]
    ignitions = [
        FireIgnition(
            name=ig["name"],
            position=world.snap_node(tuple(ig["position"]), require_indoor=True),
            start_tick=int(ig.get("startTick", 0)),
            initial_intensity=float(ig.get("intensity", 0.85)),
        )
        for ig in base_scenario.get("fireSources", [])
    ]
    h_raw = base_scenario.get("hazard", {})
    h_cfg = HazardConfig(
        total_ticks=int(max_ticks),
        base_fire_spread=float(h_raw.get("baseFireSpread", 0.085)),
        fuel_spread_boost=float(h_raw.get("fuelSpreadBoost", 0.22)),
        upward_buoyancy_fire=float(h_raw.get("upwardBuoyancyFire", 1.45)),
        smoke_emission=float(h_raw.get("smokeEmission", 0.34)),
        smoke_diffusion=float(h_raw.get("smokeDiffusion", 0.22)),
        smoke_upward_boost=float(h_raw.get("smokeUpwardBoost", 2.1)),
        lethal_fire_threshold=float(h_raw.get("lethalFireThreshold", 0.78)),
    )
    hazard = HazardField(world, ignitions, h_cfg)

    api_key = os.environ.get("LLM_API_KEY", "")
    if api_key:
        os.environ["LLM_API_KEY"] = api_key
        os.environ["LLM_BASE_URL"] = llm_base_url
        os.environ["LLM_MODEL"] = llm_model
        exit_choice.configure_llm(api_key=api_key, base_url=llm_base_url, model=llm_model)

    _W_CACHE["world"] = world
    _W_CACHE["hazard"] = hazard
    _W_CACHE["exits"] = exits
    _W_CACHE["assemblies"] = assemblies
    _W_CACHE["fire_positions"] = [ig.position for ig in ignitions]
    _W_CACHE["max_ticks"] = int(max_ticks)
    _W_CACHE["llm_base_url"] = llm_base_url
    _W_CACHE["llm_model"] = llm_model
    _W_CACHE["cfg"] = RewardConfig()


def _generate_drill_routes(world, hazard, cfg: RewardConfig, starts, exits, out_path: Path) -> None:
    exit_set = set(compute_safe_exits(exits, hazard, 0))
    exit_dist = world.geodesic_distances(list(exit_set))
    planner = RewardDrivenPlanner(world, hazard, cfg)
    routes: Dict[str, List[List[int]]] = {}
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(routes, ensure_ascii=False), encoding="utf-8")


def _run_seed_batch(task: dict) -> List[dict]:
    """Execute a list of (scenario, algo, commander) jobs for one seed inside a warmed worker."""
    seed: int = task["seed"]
    jobs: List[dict] = task["jobs"]
    out_dir = Path(task["out_dir"])
    crowd_workers: int = int(task["crowd_workers"])

    world = _W_CACHE["world"]
    hazard = _W_CACHE["hazard"]
    exits = _W_CACHE["exits"]
    assemblies = _W_CACHE["assemblies"]
    fire_positions = _W_CACHE["fire_positions"]
    max_ticks: int = _W_CACHE["max_ticks"]
    cfg: RewardConfig = _W_CACHE["cfg"]
    llm_base_url: str = _W_CACHE["llm_base_url"]
    llm_model: str = _W_CACHE["llm_model"]
    llm_api_key: str = os.environ.get("LLM_API_KEY", "")

    starts_by_n: Dict[int, list] = {}
    drill_by_sc: Dict[str, Path] = {}
    records: List[dict] = []

    for job in jobs:
        sc_id = job["scenario"]
        algo = job["algo"]
        cmd_key = job["commander"]
        sc_cfg = SCENARIOS[sc_id]
        n_agents = sc_cfg["num_agents"]

        if n_agents not in starts_by_n:
            starts_by_n[n_agents] = sample_distributed_starts(
                world, fire_positions, count=n_agents, seed=seed
            )
        starts = starts_by_n[n_agents]

        agent_specs = None
        if algo == "evac_drill":
            if sc_id not in drill_by_sc:
                drill_path = out_dir / "_drill_cache" / f"drill_{sc_id}_seed{seed}.json"
                if not drill_path.exists():
                    _generate_drill_routes(world, hazard, cfg, starts, exits, drill_path)
                drill_by_sc[sc_id] = drill_path
            custom_algos._DRILL_ROUTES = None
            drill_file = str(drill_by_sc[sc_id])
            agent_specs = [
                {
                    "id": f"R{i + 1:02d}",
                    "start": list(st),
                    "algorithm": "evac_drill",
                    "params": {"drill_path": drill_file},
                }
                for i, st in enumerate(starts)
            ]

        exit_choice.begin_run()

        if cmd_key == "off":
            commander = None
        elif cmd_key == "exit_window":
            commander = create_commander({
                "mode": "floor_network_llm",
                "observation": "exit_window",
                "baseUrl": llm_base_url,
                "model": llm_model,
                "apiKey": llm_api_key,
                "timeout": 45,
            })
        else:
            raise ValueError(f"Unsupported commander: {cmd_key}")

        t0 = time.perf_counter()
        res = run_concurrent_crowd_simulation(
            starts=None if agent_specs is not None else starts,
            agent_specs=agent_specs,
            exits=exits,
            assembly_points=assemblies,
            world=world,
            hazard=hazard,
            cfg=cfg,
            algorithm=algo,
            max_ticks=max_ticks,
            replan_interval=8,
            max_workers=crowd_workers,
            closure_manager=ClosureManager(world, max_ticks=max_ticks),
            sensor_network=SensorNetwork(world),
            commander=commander,
            commander_interval=12,
            local_vision_radius=sc_cfg["local_vision"],
            stair_period=sc_cfg["stair_period"],
            resolve_unfinished_as_incapacitated=True,
        )
        wall_sec = round(time.perf_counter() - t0, 2)
        s = res["summary"]
        n_total = int(s["num_agents"])
        n_safe = int(s["safe_at_assembly"])
        n_incap = int(s["incapacitated"])
        n_unfin = max(0, n_total - n_safe - n_incap)
        assert n_unfin == 0, f"Unfinished != 0 ({n_unfin}) for {sc_id}/{algo}/{cmd_key}/seed={seed}"

        llm_calls = 0
        llm_errors = 0
        if algo == "llm_exit_choice" and exit_choice._LLM is not None:
            llm_calls = int(exit_choice._LLM.calls)
            llm_errors = int(exit_choice._LLM.errors)

        cmd_model_calls = 0
        cmd_fallback_calls = 0
        if cmd_key == "exit_window":
            for ev in res.get("commander_events", []):
                src = ev.get("source")
                if src == "model":
                    cmd_model_calls += 1
                elif src == "rule_fallback":
                    cmd_fallback_calls += 1

        records.append({
            "scenario": sc_id,
            "scenario_label": sc_cfg["label"],
            "num_agents": n_total,
            "local_vision": sc_cfg["local_vision"],
            "stair_period": sc_cfg["stair_period"],
            "algo": algo,
            "commander": cmd_key,
            "seed": seed,
            "total_ticks": int(s["total_ticks"]),
            "safe": n_safe,
            "incapacitated": n_incap,
            "trapped_at_horizon": int(s.get("trapped_at_horizon", 0)),
            "unfinished": n_unfin,
            "success_rate": round(n_safe / max(1, n_total), 4),
            "mean_final_hp": float(s["mean_final_hp"]),
            "mean_reward": float(s["mean_reward"]),
            "mean_exit_tick": s["mean_exit_tick"],
            "mean_assembly_tick": s["mean_assembly_tick"],
            "p95_assembly_tick": s["p95_assembly_tick"],
            "mean_cum_heat": float(s["mean_cum_heat"]),
            "mean_cum_smoke": float(s["mean_cum_smoke"]),
            "congestion_yield_events": int(s["congestion_yield_events"]),
            "exit_balance_entropy": float(s["exit_balance_entropy"]),
            "closures_count": int(s["closures_count"]),
            "commander_decisions": int(s["commander_decisions"]),
            "llm_exit_calls": llm_calls,
            "llm_exit_errors": llm_errors,
            "cmd_model_calls": cmd_model_calls,
            "cmd_fallback_calls": cmd_fallback_calls,
            "wall_sec": wall_sec,
        })

    return records


# ---------------------------------------------------------------------------
# Typicality Seed Selection (50 seeds -> 10 representative typical seeds)
# ---------------------------------------------------------------------------

def _rank_list(vals: List[float]) -> List[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and abs(vals[order[j + 1]] - vals[order[i]]) < 1e-12:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def _spearman(x: List[float], y: List[float]) -> float:
    if len(x) < 2:
        return 1.0
    rx = _rank_list(x)
    ry = _rank_list(y)
    mx = statistics.mean(rx)
    my = statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return round(num / den, 4) if den > 1e-12 else 1.0


def select_10_typical_seeds(records_50: List[dict], seeds: List[int]) -> dict:
    """Scientifically select 10 typical representative seeds from 50 seeds via stratified profiling."""
    by_seed_sc: Dict[Tuple[int, str], Dict[str, dict]] = {}
    for r in records_50:
        if r["commander"] != "off":
            continue
        by_seed_sc.setdefault((r["seed"], r["scenario"]), {})[r["algo"]] = r

    profiles: List[dict] = []
    for s in seeds:
        m30 = by_seed_sc.get((s, "S1_30a_lv10"), {})
        m96 = by_seed_sc.get((s, "S3_96a_lv10_sp2"), {})
        survs30 = [r["success_rate"] for r in m30.values()]
        survs96 = [r["success_rate"] for r in m96.values()]
        base30 = m30["shortest_path"]["success_rate"] if "shortest_path" in m30 else statistics.mean(survs30)
        base96 = m96["shortest_path"]["success_rate"] if "shortest_path" in m96 else statistics.mean(survs96)
        rew30 = m30["reward_driven"]["success_rate"] if "reward_driven" in m30 else base30
        rew96 = m96["reward_driven"]["success_rate"] if "reward_driven" in m96 else base96
        mean30 = statistics.mean(survs30)
        mean96 = statistics.mean(survs96)
        spread30 = max(survs30) - min(survs30)
        spread96 = max(survs96) - min(survs96)
        std30 = statistics.stdev(survs30) if len(survs30) > 1 else 0.0
        std96 = statistics.stdev(survs96) if len(survs96) > 1 else 0.0
        difficulty = 1.0 - 0.5 * base30 - 0.5 * base96
        algo_spread = 0.5 * spread30 + 0.5 * spread96
        planner_gain = 0.5 * (rew30 - base30) + 0.5 * (rew96 - base96)
        scale_contrast = abs((mean30 - base30) - (mean96 - base96)) + abs(base30 - base96)
        profiles.append({
            "seed": s,
            "base_surv_30": round(base30, 4),
            "base_surv_96": round(base96, 4),
            "mean_surv_30": round(mean30, 4),
            "mean_surv_96": round(mean96, 4),
            "spread_30": round(spread30, 4),
            "spread_96": round(spread96, 4),
            "std_30": round(std30, 4),
            "std_96": round(std96, 4),
            "difficulty": round(difficulty, 4),
            "algo_spread": round(algo_spread, 4),
            "planner_gain": round(planner_gain, 4),
            "scale_contrast": round(scale_contrast, 4),
            "base_dead_30": m30["shortest_path"]["incapacitated"] if "shortest_path" in m30 else 0,
            "base_dead_96": m96["shortest_path"]["incapacitated"] if "shortest_path" in m96 else 0,
        })

    # Compute z-score distance to 50-seed centroid
    feat_keys = ("base_surv_30", "base_surv_96", "mean_surv_30", "mean_surv_96", "algo_spread", "planner_gain")
    f_mean = {k: statistics.mean(p[k] for p in profiles) for k in feat_keys}
    f_std = {k: max(1e-6, statistics.stdev(p[k] for p in profiles)) for k in feat_keys}
    for p in profiles:
        p["dist_to_centroid"] = round(
            math.sqrt(sum(((p[k] - f_mean[k]) / f_std[k]) ** 2 for k in feat_keys)), 4
        )

    by_diff = sorted(profiles, key=lambda p: (p["difficulty"], p["seed"]))
    n = len(by_diff)
    diff_pct = {p["seed"]: round((i + 0.5) / n * 100.0, 1) for i, p in enumerate(by_diff)}
    for p in profiles:
        p["difficulty_percentile"] = diff_pct[p["seed"]]

    chosen: List[dict] = []
    used = set()

    def pick(cands: List[dict], count: int, category: str, reason_fn) -> None:
        picked = 0
        for p in cands:
            if p["seed"] in used:
                continue
            used.add(p["seed"])
            entry = dict(p)
            entry["category"] = category
            entry["reason"] = reason_fn(p)
            chosen.append(entry)
            picked += 1
            if picked >= count:
                break

    # 1. 中位基准型（3 个）：距离 50 种子全特征质心最近，代表总体平均水平
    pick(
        sorted(profiles, key=lambda p: (p["dist_to_centroid"], p["seed"])),
        3,
        "中位基准型",
        lambda p: f"距50种子特征质心最近(d={p['dist_to_centroid']:.2f}, 难度P{p['difficulty_percentile']:.0f})，代表平均火场格局",
    )
    # 2. 低难温和型（2 个）：难度分位在 P10~P25 区间内最贴近温和分布的种子
    mild_cands = sorted(
        profiles,
        key=lambda p: (abs(p["difficulty_percentile"] - 16.0), p["dist_to_centroid"], p["seed"]),
    )
    pick(
        mild_cands,
        2,
        "温和低难型",
        lambda p: f"难度分位P{p['difficulty_percentile']:.0f}(30人基线死{p['base_dead_30']}、96人基线死{p['base_dead_96']})，检验常规工况是否多余绕路",
    )
    # 3. 高区分度型（2 个）：不同算法存活率极差/标准差最大，最能拉开算法差距
    pick(
        sorted(profiles, key=lambda p: (-(p["algo_spread"] + p["std_30"] + p["std_96"]), p["seed"])),
        2,
        "高区分度型",
        lambda p: f"算法极差最大(30人Δ={p['spread_30']*100:.1f}%, 96人Δ={p['spread_96']*100:.1f}%)，最能区分算法优劣",
    )
    # 4. 高压极端型（2 个）：难度分位在 P85~P98，基线伤亡最重
    hard_cands = sorted(
        profiles,
        key=lambda p: (-p["difficulty"], -p["base_dead_96"], p["seed"]),
    )
    pick(
        hard_cands,
        2,
        "高压极端型",
        lambda p: f"难度分位P{p['difficulty_percentile']:.0f}(30人基线死{p['base_dead_30']}、96人基线死{p['base_dead_96']})，考验极端危局求生与引导救命能力",
    )
    # 5. 跨规模反差/边缘型（1 个）：30 人与 96 人拥堵难度反差或规划增益最显著
    pick(
        sorted(profiles, key=lambda p: (-(p["scale_contrast"] + abs(p["planner_gain"])), p["seed"])),
        1,
        "跨规模反差型",
        lambda p: f"30人与96人反差显著(30人基线{p['base_surv_30']*100:.1f}% vs 96人基线{p['base_surv_96']*100:.1f}%, 规划增益{p['planner_gain']*100:+.1f}%)",
    )

    selected_ids = sorted(c["seed"] for c in chosen)
    sel_set = set(selected_ids)

    # Validate representativeness: 10-seed subset vs 50-seed population
    validation = {}
    for sc_id, algos in (("S1_30a_lv10", OFFLINE_ALGOS_30), ("S3_96a_lv10_sp2", OFFLINE_FAST_ALGOS_96)):
        pop_means = []
        sub_means = []
        per_algo_diff = {}
        for a in algos:
            r_all = [r["success_rate"] for r in records_50 if r["scenario"] == sc_id and r["algo"] == a and r["commander"] == "off"]
            r_sub = [r["success_rate"] for r in records_50 if r["scenario"] == sc_id and r["algo"] == a and r["commander"] == "off" and r["seed"] in sel_set]
            if not r_all or not r_sub:
                continue
            ma = statistics.mean(r_all)
            ms = statistics.mean(r_sub)
            pop_means.append(ma)
            sub_means.append(ms)
            per_algo_diff[a] = {
                "mean_50": round(ma, 4),
                "mean_10": round(ms, 4),
                "diff": round(ms - ma, 4),
            }
        abs_errs = [abs(v["diff"]) for v in per_algo_diff.values()]
        validation[sc_id] = {
            "mean_abs_error_pct": round(statistics.mean(abs_errs) * 100.0, 2) if abs_errs else 0.0,
            "max_abs_error_pct": round(max(abs_errs) * 100.0, 2) if abs_errs else 0.0,
            "spearman_rank_corr": _spearman(pop_means, sub_means),
            "per_algo": per_algo_diff,
        }

    return {
        "total_seeds_scanned": len(seeds),
        "selected_seed_ids": selected_ids,
        "selected_details": chosen,
        "validation_10_vs_50": validation,
        "all_50_profiles": profiles,
    }


# ---------------------------------------------------------------------------
# Aggregation & Markdown Report
# ---------------------------------------------------------------------------

def _mean_std(vals: List[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return None, None
    if len(clean) == 1:
        return round(clean[0], 3), 0.0
    return round(statistics.mean(clean), 3), round(statistics.stdev(clean), 3)


def _aggregate(records: List[dict]) -> List[dict]:
    groups: Dict[Tuple[str, str, str], List[dict]] = {}
    for r in records:
        groups.setdefault((r["scenario"], r["algo"], r["commander"]), []).append(r)

    rows: List[dict] = []
    for (sc_id, algo, cmd), grp in sorted(groups.items()):
        row = {
            "scenario": sc_id,
            "scenario_label": grp[0]["scenario_label"],
            "num_agents": grp[0]["num_agents"],
            "algo": algo,
            "commander": cmd,
            "n_seeds": len(grp),
        }
        for col in (
            "safe",
            "incapacitated",
            "trapped_at_horizon",
            "unfinished",
            "success_rate",
            "mean_final_hp",
            "mean_reward",
            "mean_exit_tick",
            "mean_assembly_tick",
            "p95_assembly_tick",
            "total_ticks",
            "mean_cum_heat",
            "mean_cum_smoke",
            "congestion_yield_events",
            "closures_count",
            "wall_sec",
        ):
            m, sd = _mean_std([g[col] for g in grp])
            row[f"{col}_mean"] = m
            row[f"{col}_std"] = sd
        row["llm_exit_calls_sum"] = sum(g["llm_exit_calls"] for g in grp)
        row["llm_exit_errors_sum"] = sum(g["llm_exit_errors"] for g in grp)
        row["cmd_model_calls_sum"] = sum(g["cmd_model_calls"] for g in grp)
        row["cmd_fallback_calls_sum"] = sum(g["cmd_fallback_calls"] for g in grp)
        rows.append(row)
    return rows


def _fmt(val: Optional[float], digits: int = 1, pct: bool = False) -> str:
    if val is None:
        return "-"
    if pct:
        return f"{val * 100:.{digits}f}%"
    return f"{val:.{digits}f}"


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _append_individual_table(lines: List[str], agg_rows: List[dict], sc_id: str, title: str) -> None:
    sc_rows = [r for r in agg_rows if r["scenario"] == sc_id and r["commander"] == "off"]
    if not sc_rows:
        return
    base = next((r for r in sc_rows if r["algo"] == "shortest_path"), None)
    sc_rows.sort(
        key=lambda r: (
            -(r["success_rate_mean"] or 0.0),
            -(r["mean_reward_mean"] or -9999.0),
        )
    )
    lines.append(f"### {title}")
    lines.append("")
    lines.append(
        "| 排名 | 算法 | 疏散成功率 (均值±标准差) | 成功 / 死亡 (其中超时封死) | 相对基线多救 | 平均 HP | 平均 Reward | 相对基线 Reward 差 | 平均疏散步 | 结束步 | 拥堵让行 |"
    )
    lines.append("|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for rank, r in enumerate(sc_rows, 1):
        tag = " **(基线)**" if r["algo"] == "shortest_path" else ""
        sr = f"{_fmt(r['success_rate_mean'], 1, True)} ± {_fmt(r['success_rate_std'], 1, True)}"
        pair = f"{_fmt(r['safe_mean'])} / {_fmt(r['incapacitated_mean'])} ({_fmt(r['trapped_at_horizon_mean'])})"
        d_safe = f"{(r['safe_mean'] - base['safe_mean']):+.2f}" if base else "-"
        d_rew = f"{(r['mean_reward_mean'] - base['mean_reward_mean']):+.1f}" if base else "-"
        lines.append(
            f"| {rank} | `{r['algo']}`{tag} | {sr} | {pair} | {d_safe} | "
            f"{_fmt(r['mean_final_hp_mean'])} | {_fmt(r['mean_reward_mean'])} | {d_rew} | "
            f"{_fmt(r['mean_assembly_tick_mean'])} | {_fmt(r['total_ticks_mean'], 0)} | "
            f"{_fmt(r['congestion_yield_events_mean'], 0)} |"
        )
    lines.append("")


def _write_full_report(
    out_dir: Path,
    records_50: List[dict],
    agg_50: List[dict],
    sel_info: dict,
    records_10: List[dict],
    agg_10: List[dict],
    max_ticks: int,
    llm_model: str,
    total_wall_sec: float,
) -> Path:
    lines: List[str] = []
    lines.append("# 3D 火灾疏散 50 种子跑到底 + 10 典型种子全量评测报告")
    lines.append("")
    lines.append(f"- **生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **终止口径**：**零未完（跑到底）** — `max_ticks={max_ticks}`（火场达轰燃稳态），任何到末步仍被火墙封死/死锁的个体结算为失能死亡，严格满足 `成功 + 死亡 = 总人数`（`unfinished = 0`）")
    lines.append(f"- **基线算法**：`shortest_path`（纯 3D 测地最短路径，不避火/烟/拥堵）")
    lines.append(f"- **引导员对照**：仅设 **最强引导员**（`exit_window` + DeepSeek `{llm_model}`） vs **无引导员**（`off`）")
    lines.append(f"- **总耗时**：`{total_wall_sec:.1f}s` | **总运行局数**：`{len(records_50) + len([r for r in records_10 if (r['scenario'], r['algo'], r['commander'], r['seed']) not in {(x['scenario'], x['algo'], x['commander'], x['seed']) for x in records_50}])}` 局（严格零未完）")
    lines.append("")

    # Section 1: 50-seed offline scan
    lines.append("## 一、50 种子全量个体算法评测（`seeds = 1..50`，无引导员 `off`，零未完）")
    lines.append("")
    _append_individual_table(lines, agg_50, "S1_30a_lv10", "1.1 工况 `S1_30a_lv10`（30 人·标准三火源·局部视野 10，全部 9 个离线算法 × 50 种子）")
    _append_individual_table(lines, agg_50, "S3_96a_lv10_sp2", "1.2 工况 `S3_96a_lv10_sp2`（96 人高密度·局部视野 10·楼梯限流 2，8 个离线算法 × 50 种子）")

    # Section 2: 10 typical seeds selection & representativeness validation
    lines.append("## 二、10 个典型种子科学筛选与无偏代表性校验")
    lines.append("")
    lines.append(f"- **入选 10 个典型种子**：`{sel_info['selected_seed_ids']}`")
    lines.append("")
    lines.append("| 种子 | 典型类别 | 难度分位 | 30人基线成功率 (死) | 96人基线成功率 (死) | 30人算法极差 | 96人算法极差 | 质心距离 | 入选理由 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for c in sel_info["selected_details"]:
        lines.append(
            f"| `{c['seed']}` | **{c['category']}** | P{c['difficulty_percentile']:.0f} | "
            f"{c['base_surv_30']*100:.1f}% ({c['base_dead_30']}) | {c['base_surv_96']*100:.1f}% ({c['base_dead_96']}) | "
            f"{c['spread_30']*100:.1f}% | {c['spread_96']*100:.1f}% | {c['dist_to_centroid']:.2f} | {c['reason']} |"
        )
    lines.append("")
    lines.append("### 2.1 无偏代表性检验（10 典型种子均值 vs 50 种子全集均值）")
    lines.append("")
    lines.append("| 工况 | 各算法平均绝对误差 (MAE) | 最大绝对误差 (MaxAE) | 排序 Spearman 相关系数 |")
    lines.append("|---|---:|---:|---:|")
    for sc_id, v in sel_info["validation_10_vs_50"].items():
        lines.append(
            f"| `{sc_id}` | **{v['mean_abs_error_pct']:.2f}%** | {v['max_abs_error_pct']:.2f}% | **{v['spearman_rank_corr']:.4f}** |"
        )
    lines.append("")

    # Section 3: 10 typical seeds complete 10-algorithm individual comparison (with DeepSeek & JuPedSim 96a)
    lines.append("## 三、10 个典型种子：全 10 种个体算法完整横评（无引导员 `off`，含 DeepSeek 与 JuPedSim，零未完）")
    lines.append("")
    _append_individual_table(lines, agg_10, "S1_30a_lv10", "3.1 工况 `S1_30a_lv10`（30 人·局部视野 10，全部 10 种个体算法 × 10 典型种子）")
    _append_individual_table(lines, agg_10, "S3_96a_lv10_sp2", "3.2 工况 `S3_96a_lv10_sp2`（96 人高密度·楼梯限流 2，全部 10 种个体算法 × 10 典型种子）")

    # Section 4: 10 typical seeds Strongest Commander vs No Commander
    lines.append("## 四、10 个典型种子：最强引导员（`exit_window` + DeepSeek） vs 无引导员（`off`）对照（零未完）")
    lines.append("")
    idx10 = {(r["scenario"], r["algo"], r["commander"]): r for r in agg_10}
    for sc_id in ("S1_30a_lv10", "S3_96a_lv10_sp2"):
        algos_here = [a for a in COMMANDER_COMPARE_ALGOS if (sc_id, a, "exit_window") in idx10 and (sc_id, a, "off") in idx10]
        if not algos_here:
            continue
        lines.append(f"### 工况 `{sc_id}`：{SCENARIOS[sc_id]['label']}（10 典型种子均值）")
        lines.append("")
        lines.append(
            "| 个体算法 | 无引导 成功/死亡 (成功率) | 最强引导 成功/死亡 (成功率) | 多救人数 (成功率增益) | 无引导HP → 引导HP | 无引导Reward → 引导Reward | 封段数 | DeepSeek成功/兜底 |"
        )
        lines.append("|---|---|---|---:|---|---|---:|---|")
        for algo in algos_here:
            r0 = idx10[(sc_id, algo, "off")]
            r1 = idx10[(sc_id, algo, "exit_window")]
            t0 = f"{_fmt(r0['safe_mean'])} / {_fmt(r0['incapacitated_mean'])} ({_fmt(r0['success_rate_mean'], 1, True)})"
            t1 = f"{_fmt(r1['safe_mean'])} / {_fmt(r1['incapacitated_mean'])} ({_fmt(r1['success_rate_mean'], 1, True)})"
            d_safe = r1["safe_mean"] - r0["safe_mean"]
            d_sr = (r1["success_rate_mean"] - r0["success_rate_mean"]) * 100.0
            hp_cmp = f"{_fmt(r0['mean_final_hp_mean'])} → {_fmt(r1['mean_final_hp_mean'])}"
            rew_cmp = f"{_fmt(r0['mean_reward_mean'])} → {_fmt(r1['mean_reward_mean'])}"
            llm_stat = f"{r1['cmd_model_calls_sum']} / {r1['cmd_fallback_calls_sum']}"
            tag = " **(基线)**" if algo == "shortest_path" else ""
            lines.append(
                f"| `{algo}`{tag} | {t0} | {t1} | **{d_safe:+.2f} ({d_sr:+.1f}%)** | {hp_cmp} | {rew_cmp} | {_fmt(r1['closures_count_mean'])} | {llm_stat} |"
            )
        lines.append("")

    # Section 5: Audit
    all_unique = {}
    for r in records_50 + records_10:
        all_unique[(r["scenario"], r["algo"], r["commander"], r["seed"])] = r
    u_list = list(all_unique.values())
    total_unfin = sum(r["unfinished"] for r in u_list)
    total_trapped = sum(r["trapped_at_horizon"] for r in u_list)
    total_agents = sum(r["num_agents"] for r in u_list)
    llm_exit_calls = sum(r["llm_exit_calls"] for r in u_list)
    llm_exit_errs = sum(r["llm_exit_errors"] for r in u_list)
    cmd_model = sum(r["cmd_model_calls"] for r in u_list)
    cmd_fb = sum(r["cmd_fallback_calls"] for r in u_list)

    lines.append("## 五、运行与零未完审计")
    lines.append("")
    lines.append(f"- **总去重局数**：`{len(u_list)}` 局（累计仿真 `{total_agents}` 人次）")
    lines.append(f"- **未完人次（`unfinished`）**：**`{total_unfin}`**（严格 0 未完！）")
    lines.append(f"- **自然终结 vs 轰燃末步封死判定**：末步封死判定 `{total_trapped}` 人次（占总人次 `{total_trapped / max(1, total_agents) * 100:.2f}%`），其余 `{100.0 - total_trapped / max(1, total_agents) * 100:.2f}%` 均在 `t < {max_ticks}` 前自然到达集合点或因热烟火失能")
    lines.append(f"- **`llm_exit_choice` DeepSeek 调用**：成功 `{llm_exit_calls}` 次，错误 `{llm_exit_errs}` 次")
    lines.append(f"- **`exit_window` DeepSeek 调用**：模型决策 `{cmd_model}` 次，规则兜底 `{cmd_fb}` 次")
    lines.append(f"- **运行环境**：Python `{sys.version.split()[0]}`")
    lines.append("")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _execute_stage(
    stage_name: str,
    seeds: List[int],
    jobs_per_seed: List[dict],
    out_dir: Path,
    scenario_path: str,
    max_ticks: int,
    llm_base_url: str,
    llm_model: str,
    n_procs: int,
    crowd_workers: int,
) -> List[dict]:
    total_runs = len(seeds) * len(jobs_per_seed)
    print(
        f"\n--- [{stage_name}] 开始：{len(seeds)} 种子 × {len(jobs_per_seed)} 任务 = {total_runs} 局 "
        f"(进程={min(n_procs, len(seeds))}, max_ticks={max_ticks}) ---",
        flush=True,
    )
    t0 = time.perf_counter()
    results: List[dict] = []
    done_seeds = 0
    with ProcessPoolExecutor(
        max_workers=max(1, min(n_procs, len(seeds))),
        initializer=_init_worker,
        initargs=(scenario_path, max_ticks, llm_base_url, llm_model),
    ) as pool:
        futs = {
            pool.submit(
                _run_seed_batch,
                {
                    "seed": s,
                    "jobs": jobs_per_seed,
                    "out_dir": str(out_dir),
                    "crowd_workers": crowd_workers,
                },
            ): s
            for s in seeds
        }
        for fut in as_completed(futs):
            s = futs[fut]
            batch = fut.result()
            results.extend(batch)
            done_seeds += 1
            if done_seeds % 5 == 0 or done_seeds == len(seeds) or len(seeds) <= 10:
                elapsed = time.perf_counter() - t0
                print(
                    f"[{stage_name}] 完成进度 {done_seeds:2d}/{len(seeds):2d} 种子 (最新 seed={s}, "
                    f"累计 {len(results)}/{total_runs} 局, 已耗时 {elapsed:.1f}s)",
                    flush=True,
                )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="50-seed scan + 10-typical-seed run-to-completion benchmark")
    parser.add_argument("--scenario", default="scenario.json")
    parser.add_argument("--num-seeds", type=int, default=50, help="Number of seeds for Stage 1 scan (1..N)")
    parser.add_argument("--max-ticks", type=int, default=500, help="Flashover horizon for run-to-completion")
    parser.add_argument("--llm-base-url", default=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"))
    parser.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "deepseek-chat"))
    parser.add_argument("--stage1-procs", type=int, default=8, help="Worker processes for Stage 1 offline scan")
    parser.add_argument("--stage2-procs", type=int, default=5, help="Worker processes for Stage 2 DeepSeek/JuPedSim")
    parser.add_argument("--crowd-workers", type=int, default=2, help="Planner threads per simulation")
    parser.add_argument("--out-dir", default="", help="Output directory")
    args = parser.parse_args()

    for a in ALL_INDIVIDUAL_ALGOS:
        if not has_algorithm(a):
            raise SystemExit(f"Missing algorithm '{a}'. Registered: {[x['id'] for x in list_algorithms()]}")

    seeds_50 = list(range(1, args.num_seeds + 1))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path("artifacts") / "benchmarks" / f"full50_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(
        f"=== 50 种子跑到底 + 10 典型种子深度评测 ===\n"
        f"输出目录: {out_dir} | max_ticks={args.max_ticks} | LLM={args.llm_model} "
        f"(Key={'已配置' if os.environ.get('LLM_API_KEY') else '未配置'})",
        flush=True,
    )

    # Stage 1: 50 seeds offline scan (S1: 9 algos, S3: 8 fast algos)
    s1_jobs: List[dict] = []
    for algo in OFFLINE_ALGOS_30:
        s1_jobs.append({"scenario": "S1_30a_lv10", "algo": algo, "commander": "off"})
    for algo in OFFLINE_FAST_ALGOS_96:
        s1_jobs.append({"scenario": "S3_96a_lv10_sp2", "algo": algo, "commander": "off"})

    records_50 = _execute_stage(
        stage_name="Stage1-50Seeds",
        seeds=seeds_50,
        jobs_per_seed=s1_jobs,
        out_dir=out_dir,
        scenario_path=args.scenario,
        max_ticks=args.max_ticks,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        n_procs=args.stage1_procs,
        crowd_workers=args.crowd_workers,
    )
    records_50.sort(key=lambda r: (r["scenario"], r["commander"], r["algo"], r["seed"]))
    agg_50 = _aggregate(records_50)
    (out_dir / "stage1_50seeds_raw.json").write_text(
        json.dumps(records_50, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_csv(out_dir / "stage1_50seeds_summary.csv", agg_50)

    # Select 10 typical seeds from 50 seeds
    sel_info = select_10_typical_seeds(records_50, seeds_50)
    selected_10 = sel_info["selected_seed_ids"]
    (out_dir / "selected_10_seeds.json").write_text(
        json.dumps(sel_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n=== 已从 {len(seeds_50)} 个种子筛选出 10 个典型种子: {selected_10} ===", flush=True)
    for sc_id, v in sel_info["validation_10_vs_50"].items():
        print(
            f"  [代表性校验 {sc_id}] MAE={v['mean_abs_error_pct']:.2f}% MaxAE={v['max_abs_error_pct']:.2f}% "
            f"Spearman={v['spearman_rank_corr']:.4f}",
            flush=True,
        )

    # Stage 2: On the 10 typical seeds, run remaining algos + strongest commander vs off
    s2_jobs: List[dict] = [
        # Complete the 10-algo individual matrix on 10 typical seeds
        {"scenario": "S1_30a_lv10", "algo": "llm_exit_choice", "commander": "off"},
        {"scenario": "S3_96a_lv10_sp2", "algo": "llm_exit_choice", "commander": "off"},
        {"scenario": "S3_96a_lv10_sp2", "algo": "jupedsim_local", "commander": "off"},
    ]
    # Strongest commander (exit_window + DeepSeek) on 5 representative algos × 2 scenarios
    for sc_id in ("S1_30a_lv10", "S3_96a_lv10_sp2"):
        for algo in COMMANDER_COMPARE_ALGOS:
            s2_jobs.append({"scenario": sc_id, "algo": algo, "commander": "exit_window"})

    records_s2_new = _execute_stage(
        stage_name="Stage2-10TypicalSeeds",
        seeds=selected_10,
        jobs_per_seed=s2_jobs,
        out_dir=out_dir,
        scenario_path=args.scenario,
        max_ticks=args.max_ticks,
        llm_base_url=args.llm_base_url,
        llm_model=args.llm_model,
        n_procs=args.stage2_procs,
        crowd_workers=max(2, args.crowd_workers),
    )

    # Merge Stage 1 data for the 10 selected seeds + Stage 2 new runs
    sel_set = set(selected_10)
    records_10 = [r for r in records_50 if r["seed"] in sel_set] + records_s2_new
    records_10.sort(key=lambda r: (r["scenario"], r["commander"], r["algo"], r["seed"]))
    agg_10 = _aggregate(records_10)

    (out_dir / "stage2_10seeds_raw.json").write_text(
        json.dumps(records_10, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_csv(out_dir / "stage2_10seeds_summary.csv", agg_10)

    total_wall = time.perf_counter() - t_all
    report_path = _write_full_report(
        out_dir=out_dir,
        records_50=records_50,
        agg_50=agg_50,
        sel_info=sel_info,
        records_10=records_10,
        agg_10=agg_10,
        max_ticks=args.max_ticks,
        llm_model=args.llm_model,
        total_wall_sec=total_wall,
    )
    print(
        f"\n=== 全部 50 种子 + 10 典型种子跑到底评测完成（总耗时 {total_wall:.1f}s）===\n"
        f"- 50 种子明细/汇总: {out_dir / 'stage1_50seeds_summary.csv'}\n"
        f"- 10 典型种子筛选: {out_dir / 'selected_10_seeds.json'}\n"
        f"- 10 典型种子汇总: {out_dir / 'stage2_10seeds_summary.csv'}\n"
        f"- 完整中文报告:    {report_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
