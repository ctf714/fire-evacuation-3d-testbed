"""Clean CLI runner for the 3D Fire Evacuation Algorithm Testbed.

Runs both a single-agent episode and a concurrent multi-agent crowd episode
using any registered algorithm (defaults to the reference ``reward_driven``
example) and exports ``artifacts/simulation_bundle.json`` and
``artifacts/benchmark_report.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from evacuation.algorithms import has_algorithm, list_algorithms
from evacuation.closures import ClosureManager
from evacuation.commander import create_commander
from evacuation.crowd import run_concurrent_crowd_simulation, sample_distributed_starts
from evacuation.hazard import FireIgnition, HazardConfig, HazardField
from evacuation.planner import run_single_agent_episode
from evacuation.reward import RewardConfig
from evacuation.sensors import SensorNetwork
from evacuation.world import load_or_build_world


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3D Fire Evacuation Algorithm Testbed")
    parser.add_argument("--scenario", default="scenario.json")
    parser.add_argument("--algo", default="reward_driven", help="Registered algorithm ID to evaluate")
    parser.add_argument("--rebuild-world", action="store_true", help="Force re-parsing assets/a1 chunks")
    parser.add_argument("--agents", type=int, default=None, help="Override number of crowd agents")
    parser.add_argument("--workers", type=int, default=None, help="Override concurrent worker thread count")
    parser.add_argument("--commander", default="builtin_thermal",
                        choices=["off", "builtin_thermal", "llm_api", "floor_static_nearest", "floor_network_llm"],
                        help="Commander mode")
    parser.add_argument("--observation", default="eta", choices=["local", "snapshot", "eta", "oracle", "exit_window"],
                        help="Observation arm for floor_network_llm")
    parser.add_argument("--stair-period", type=int, default=None, help="Minimum ticks between two crossings of the same interfloor flight (0 = measure only)")
    parser.add_argument("--close-stair", action="append", default=[], help="Manually close stairwell ID (e.g. STAIR_NC)")
    parser.add_argument("--local-vision", type=int, default=0, help="Enable local vision radius (0 = global)")
    args = parser.parse_args()

    if not has_algorithm(args.algo):
        avail = [a["id"] for a in list_algorithms()]
        raise SystemExit(f"Unknown algorithm '{args.algo}'. Registered algorithms: {avail}")

    t_all = time.perf_counter()
    scenario = json.loads(Path(args.scenario).read_text(encoding="utf-8"))

    # 1. Load or build 3D navigable world from assets/a1
    print("[1/4] Loading 3D building navigation graph...", flush=True)
    world = load_or_build_world(
        Path(scenario["world"]),
        Path("artifacts/world_3d.json"),
        rebuild=args.rebuild_world,
    )
    print(
        f"      Walkable nodes={len(world.nodes)} (indoor={len(world.indoor)}, outdoor={len(world.outdoor)}), "
        f"stairs={len(world.is_stair)}, doors={len(world.is_door)}",
        flush=True,
    )

    exits_resolved = []
    for ex in scenario["exits"]:
        snapped = world.snap_node(tuple(ex["position"]), max_floor=1)
        ex["position"] = list(snapped)
        exits_resolved.append(snapped)

    assemblies_resolved = []
    for asm in scenario["assemblyPoints"]:
        snapped = world.snap_node(tuple(asm["position"]), require_indoor=False, max_floor=0)
        asm["position"] = list(snapped)
        assemblies_resolved.append(snapped)

    ignitions = []
    for ig in scenario["fireSources"]:
        snapped = world.snap_node(tuple(ig["position"]), require_indoor=True)
        ig["position"] = list(snapped)
        ignitions.append(
            FireIgnition(
                name=ig["name"],
                position=snapped,
                start_tick=int(ig.get("startTick", 0)),
                initial_intensity=float(ig.get("intensity", 0.85)),
            )
        )

    # 2. Simulate 3D fire, thermal radiation & buoyant smoke fields
    print("[2/4] Simulating 3D fuel-aware fire & buoyant smoke propagation...", flush=True)
    h_cfg_raw = scenario.get("hazard", {})
    h_cfg = HazardConfig(
        total_ticks=int(h_cfg_raw.get("totalTicks", 210)),
        base_fire_spread=float(h_cfg_raw.get("baseFireSpread", 0.085)),
        fuel_spread_boost=float(h_cfg_raw.get("fuelSpreadBoost", 0.22)),
        upward_buoyancy_fire=float(h_cfg_raw.get("upwardBuoyancyFire", 1.45)),
        smoke_emission=float(h_cfg_raw.get("smokeEmission", 0.34)),
        smoke_diffusion=float(h_cfg_raw.get("smokeDiffusion", 0.22)),
        smoke_upward_boost=float(h_cfg_raw.get("smokeUpwardBoost", 2.1)),
        lethal_fire_threshold=float(h_cfg_raw.get("lethalFireThreshold", 0.78)),
    )
    hazard = HazardField(world, ignitions, h_cfg)
    print(
        f"      Simulated {h_cfg.total_ticks} ticks: final fire cells={len(hazard.fire[-1])}, "
        f"smoke cells={len(hazard.smoke[-1])}",
        flush=True,
    )

    reward_cfg = RewardConfig()

    # 3. Single-Agent & Concurrent Crowd Evaluation
    print(f"[3/4] Evaluating algorithm '{args.algo}' (single-agent + concurrent crowd)...", flush=True)
    solo_start = world.snap_node(tuple(scenario["singleAgentDemo"]["start"]), require_indoor=True)
    scenario["singleAgentDemo"]["start"] = list(solo_start)

    solo_res = run_single_agent_episode(
        agent_id=f"R01_{args.algo}",
        start=solo_start,
        exits=exits_resolved,
        assembly_points=assemblies_resolved,
        world=world,
        hazard=hazard,
        cfg=reward_cfg,
        algorithm=args.algo,
        max_ticks=h_cfg.total_ticks,
    )
    print(
        f"      Single-Agent : phase={solo_res.final_phase:10s} ticks={solo_res.total_ticks:3d} "
        f"HP={solo_res.final_hp:5.1f}% reward={solo_res.total_reward:7.1f} "
        f"cumHeat={solo_res.cumulative_heat:5.2f} cumSmoke={solo_res.cumulative_smoke:5.2f} "
        f"exit={solo_res.exit_used}",
        flush=True,
    )

    crowd_cfg = scenario.get("crowdDemo", {})
    n_agents = args.agents if args.agents is not None else int(crowd_cfg.get("numAgents", 30))
    n_workers = args.workers if args.workers is not None else int(crowd_cfg.get("maxWorkers", 8))
    seed = int(crowd_cfg.get("seed", 42))
    max_ticks = int(crowd_cfg.get("maxTicks", h_cfg.total_ticks))
    replan_interval = int(crowd_cfg.get("replanInterval", 8))

    starts = sample_distributed_starts(world, [ig.position for ig in ignitions], count=n_agents, seed=seed)
    closure_mgr = ClosureManager(world, max_ticks=max_ticks)
    for sid in args.close_stair:
        closure_mgr.add_preset_closure(sid, start_tick=0, source="manual", reason="命令行手动封锁")
    if args.commander == "floor_network_llm" and args.stair_period is None:
        # Keep physics explicit: the queue meter is only enabled when the CLI asks for it,
        # but the network modes need one to model release intervals.
        args.stair_period = 2
    commander = create_commander({"mode": args.commander, "observation": args.observation,
                                  "baseUrl": os.getenv("GUIDE_BASE_URL", ""),
                                  "apiKey": os.getenv("GUIDE_API_KEY", ""), "model": os.getenv("GUIDE_MODEL", "")})
    lvr = args.local_vision if args.local_vision > 0 else None

    crowd_res = run_concurrent_crowd_simulation(
        starts=starts,
        exits=exits_resolved,
        assembly_points=assemblies_resolved,
        world=world,
        hazard=hazard,
        cfg=reward_cfg,
        algorithm=args.algo,
        max_ticks=max_ticks,
        replan_interval=replan_interval,
        max_workers=n_workers,
        closure_manager=closure_mgr,
        sensor_network=SensorNetwork(world),
        commander=commander,
        local_vision_radius=lvr,
        stair_period=args.stair_period,
    )
    sr = crowd_res["summary"]
    print(
        f"      Crowd ({n_agents:2d}x)  : safe={sr['safe_at_assembly']}/{sr['num_agents']} "
        f"surv={sr['survival_rate']*100:.1f}% meanHP={sr['mean_final_hp']:.1f}% "
        f"meanAsmTick={sr['mean_assembly_tick']} meanReward={sr['mean_reward']:.1f} "
        f"closures={sr['closures_count']} broadcasts={sr['broadcasts_count']} wallMs={sr['total_sim_wall_ms']}",
        flush=True,
    )

    # 4. Export Visualization Bundle & Benchmark Report
    print("[4/4] Exporting 3D visualization bundle & benchmark report...", flush=True)
    max_frame_t = max(solo_res.total_ticks, sr["total_ticks"], 1)
    hazard_frames = hazard.export_compact_frames(max_frame_t, step=1)

    bundle = {
        "meta": {
            "title": "教学楼 3D 火灾疏散算法测试台",
            "bounds": list(world.bounds),
            "maxTick": max_frame_t,
            "algorithms": list_algorithms(),
            "rewardConfig": reward_cfg.__dict__,
        },
        "scenario": scenario,
        "geometry": {
            "floors": world.floor_geometry,
            "walls": world.wall_geometry,
            "stairs": world.stair_geometry,
            "doors": world.door_geometry,
            "outdoorGrass": world.outdoor_grass,
        },
        "hazardFrames": hazard_frames,
        "singleAgent": solo_res.to_dict(),
        "crowd": {
            "custom": crowd_res,
        },
    }

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    bundle_path = artifacts_dir / "simulation_bundle.json"
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")

    report = {
        "algorithm": args.algo,
        "singleAgent": {k: v for k, v in solo_res.to_dict().items() if k != "trajectory"},
        "crowd": sr,
    }
    (artifacts_dir / "benchmark_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Done in {time.perf_counter() - t_all:.2f}s! Bundle -> {bundle_path}")
    print("Launch interactive 3D testbed via: python run_viewer.py")


if __name__ == "__main__":
    main()
