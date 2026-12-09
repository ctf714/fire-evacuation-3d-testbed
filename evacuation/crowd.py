"""Concurrent multi-agent crowd evacuation simulation engine.

Supports:
- Heterogeneous per-agent algorithm assignment via the pluggable
  ``evacuation.algorithms`` registry (each robot can run a different algorithm!)
- Concurrent multi-threaded planning waves via ``ThreadPoolExecutor``
- Physical cell capacity & edge-swap conflict resolution
- Dynamic exit self-balancing and non-overlapping outdoor assembly formation
- Per-algorithm summary breakdown when multiple algorithms run together
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from evacuation.algorithms import PlanContext, get_algorithm, has_algorithm
from evacuation.closures import BroadcastAlert, ClosureManager
from evacuation.guides.sensor_guides import SensorGuides
from evacuation.guides.stair_meter import StairMeter
from evacuation.guides.floor_guides import FloorGuides
from evacuation.commander import EvacuationCommander
from evacuation.hazard import HazardField
from evacuation.planner import compute_safe_exits
from evacuation.reward import (
    PHASE_INCAPACITATED,
    PHASE_SAFE,
    PHASE_TO_ASSEMBLY,
    PHASE_TO_EXIT,
    RewardConfig,
    build_observation,
    compute_fed_increment,
    evaluate_transition,
)
from evacuation.sensors import SensorNetwork
from evacuation.world import Coord, EvacuationWorld


@dataclass
class AgentState:
    agent_id: str
    algorithm: str
    color: str
    start: Coord
    start_floor: int
    pos: Coord
    prev_pos: Optional[Coord]
    phase: str
    fed: float
    assembly_slot: Coord
    plan: List[Coord]
    plan_idx: int
    stall_ticks: int = 0
    total_reward: float = 0.0
    reward_breakdown: Dict[str, float] = None
    exit_tick: Optional[int] = None
    assembly_tick: Optional[int] = None
    exit_used: Optional[Coord] = None
    peak_heat: float = 0.0
    peak_smoke: float = 0.0
    cum_heat: float = 0.0
    cum_smoke: float = 0.0
    replan_count: int = 0
    history: List[dict] = None

    def __post_init__(self):
        if self.reward_breakdown is None:
            self.reward_breakdown = {
                "progress": 0.0,
                "time": 0.0,
                "heat": 0.0,
                "smoke": 0.0,
                "fire_margin": 0.0,
                "crowd": 0.0,
                "turnback": 0.0,
                "milestone": 0.0,
                "lethal": 0.0,
            }
        if self.history is None:
            self.history = []


FLOOR_COLORS = {
    0: "#38bdf8",
    1: "#22c55e",
    2: "#f59e0b",
    3: "#a855f7",
    4: "#ec4899",
}


def sample_distributed_starts(
    world: EvacuationWorld,
    fire_positions: List[Coord],
    count: int = 30,
    seed: int = 42,
) -> List[Coord]:
    """Deterministically sample ``count`` well-spaced indoor starting positions across 1F–4F."""
    import random

    rng = random.Random(seed)
    count = max(1, min(count, 120))
    if count <= 4:
        floor_quotas = {f: (1 if f <= count else 0) for f in (1, 2, 3, 4)}
    else:
        q1 = max(1, round(count * 0.27))
        q2 = max(1, round(count * 0.27))
        q3 = max(1, round(count * 0.26))
        q4 = max(1, count - q1 - q2 - q3)
        floor_quotas = {1: q1, 2: q2, 3: q3, 4: q4}

    selected: List[Coord] = []
    min_sep = 5 if count <= 35 else 3
    for f, quota in floor_quotas.items():
        if quota <= 0:
            continue
        pool = [
            n
            for n in world.indoor
            if world.floors[n] == f
            and n not in world.is_stair
            and all(abs(n[0] - fp[0]) + abs(n[1] - fp[1]) + abs(n[2] - fp[2]) >= 5 for fp in fire_positions)
        ]
        rng.shuffle(pool)
        picked_floor: List[Coord] = []
        for cand in pool:
            if all(abs(cand[0] - p[0]) + abs(cand[2] - p[2]) >= min_sep for p in picked_floor):
                picked_floor.append(cand)
            if len(picked_floor) >= quota:
                break
        # Fallback if strict spacing didn't fill quota
        if len(picked_floor) < quota:
            used = set(picked_floor)
            for cand in pool:
                if cand not in used:
                    picked_floor.append(cand)
                    used.add(cand)
                if len(picked_floor) >= quota:
                    break
        selected.extend(picked_floor)
    return selected[:count]


def build_crowd_reservation_fields(
    agents: List[AgentState],
    world: EvacuationWorld,
    current_tick: int,
    horizon: int = 45,
) -> Tuple[Dict[int, Dict[Coord, int]], Dict[int, Dict[Coord, float]]]:
    """Project all active agents' current plans into space-time crowd density maps."""
    cell_occ: Dict[int, Dict[Coord, int]] = defaultdict(lambda: defaultdict(int))
    local_occ: Dict[int, Dict[Coord, float]] = defaultdict(lambda: defaultdict(float))
    edges = world.edges

    for ag in agents:
        if ag.phase in (PHASE_SAFE, PHASE_INCAPACITATED):
            continue
        rem = ag.plan[ag.plan_idx :]
        if not rem:
            rem = [ag.pos]
        for dt in range(1, min(horizon + 1, len(rem))):
            t_abs = current_tick + dt
            c = rem[dt]
            cell_occ[t_abs][c] += 1
            for nb in edges[c]:
                local_occ[t_abs][nb] += 0.5
    return cell_occ, local_occ


def run_concurrent_crowd_simulation(
    starts: Optional[List[Coord]] = None,
    exits: List[Coord] = None,
    assembly_points: List[Coord] = None,
    world: EvacuationWorld = None,
    hazard: HazardField = None,
    cfg: RewardConfig = RewardConfig(),
    algorithm: str = "reward_driven",
    agent_specs: Optional[List[dict]] = None,
    max_ticks: int = 210,
    replan_interval: int = 8,
    max_workers: int = 8,
    closure_manager: Optional[ClosureManager] = None,
    sensor_network: Optional[SensorNetwork] = None,
    commander: Optional[EvacuationCommander] = None,
    commander_interval: int = 12,
    local_vision_radius: Optional[int] = None,
    stair_period: Optional[int] = None,
    stair_periods: Optional[Dict[str, int]] = None,
    resolve_unfinished_as_incapacitated: bool = False,
) -> dict:
    """Execute concurrent multi-agent crowd evacuation with roadblocks,
    temperature sensors, and optional LLM Commander broadcast integration.
    """
    from evacuation.guides.oracle_guides import OracleGuides
    oracle = commander if isinstance(commander, OracleGuides) else None
    effective_stair_period = stair_period
    if effective_stair_period is None and (
        oracle is not None or getattr(commander, "needs_queue_meter", False)
    ):
        # Measure-only meter (period=0: no stair throttling) when guides need crossing/queue geometry
        effective_stair_period = 0
    meter = StairMeter(world, effective_stair_period, stair_periods) if effective_stair_period is not None else None
    if meter and hasattr(commander, "set_meter_period"):
        commander.set_meter_period(effective_stair_period)
    if meter and commander is not None and hasattr(commander, "set_period_lookup"):
        commander.set_period_lookup(meter.period_of)
    t_wall_start = time.perf_counter()

    # Initialize closure manager & sensor network if not explicitly supplied
    if closure_manager is None:
        closure_manager = ClosureManager(world, max_ticks=max_ticks)
    if sensor_network is None:
        sensor_network = SensorNetwork(world)
    sensor_network.reset()
    closure_policy = None
    if (meter and getattr(commander, 'arm', None) in ('snapshot', 'eta')
            and commander.config.get('segmentClosures', True)
            and not commander.config.get('replay_only')):
        from evacuation.guides.network_closure import NetworkClosure
        closure_policy = NetworkClosure(commander, meter)

    sensor_frames: List[dict] = []
    commander_events: List[dict] = []
    topo_manifest = sensor_network.topology_manifest()
    stair_manifest = ClosureManager.preset_manifest()

    # Normalize agent specifications
    resolved_specs: List[dict] = []
    if agent_specs is not None:
        for idx, spec in enumerate(agent_specs):
            aid = str(spec.get("id") or f"R{idx + 1:02d}")
            raw_pos = tuple(int(v) for v in spec["start"])
            pos = world.snap_node(raw_pos)
            algo_id = str(spec.get("algorithm") or algorithm)
            if not has_algorithm(algo_id):
                algo_id = "reward_driven"
            resolved_specs.append({"id": aid, "start": pos, "algorithm": algo_id, "params": spec.get("params")})
    else:
        for idx, st in enumerate(starts or []):
            resolved_specs.append({"id": f"R{idx + 1:02d}", "start": st, "algorithm": algorithm, "params": None})

    # Precompute geodesic potential fields respecting initial active roadblocks
    current_blocked: Set[Coord] = closure_manager.active_blocked_cells(0)
    active_exits = compute_safe_exits(exits, hazard, 0)
    exit_set = set(active_exits)
    unblocked_exit_dist = world.geodesic_distances(active_exits)
    exit_dist = world.geodesic_distances(active_exits, blocked=current_blocked) if current_blocked else dict(unblocked_exit_dist)

    # Precompute outdoor assembly safe zones (radius <= 8 outdoor)
    asm_zones: Dict[Coord, Set[Coord]] = {}
    for center in assembly_points:
        asm_zones[center] = {
            n
            for n in world.outdoor
            if n[1] <= 4 and abs(n[0] - center[0]) + abs(n[2] - center[2]) <= 8
        }
    all_asm_zone_cells: Set[Coord] = set().union(*asm_zones.values())
    unblocked_asm_dist = world.geodesic_distances(list(all_asm_zone_cells))
    asm_joint_dist = world.geodesic_distances(list(all_asm_zone_cells), blocked=current_blocked) if current_blocked else dict(unblocked_asm_dist)

    # Sample initial sensor snapshot t=0
    snap0 = sensor_network.sample(hazard, 0)
    sensor_frames.append({"t": 0, "readings": snap0["readings"]})

    # Instantiate algorithm objects per agent
    algo_instances = {}
    agents: List[AgentState] = []
    for spec in resolved_specs:
        st = spec["start"]
        fl = world.floors[st]
        aid = spec["id"]
        algo_id = spec["algorithm"]
        algo_obj = get_algorithm(algo_id, spec.get("params"))
        algo_instances[aid] = algo_obj
        ag = AgentState(
            agent_id=aid,
            algorithm=algo_id,
            color=FLOOR_COLORS.get(fl, "#38bdf8"),
            start=st,
            start_floor=fl,
            pos=st,
            prev_pos=None,
            phase=PHASE_TO_ASSEMBLY if st in world.outdoor else PHASE_TO_EXIT,
            fed=0.0,
            assembly_slot=assembly_points[0],
            plan=[st],
            plan_idx=0,
        )
        obs0 = build_observation(
            aid, st, None, 0, ag.phase, 0.0, world, hazard, exit_dist, asm_joint_dist, len(active_exits)
        )
        ag.history.append({
            "t": 0,
            "pos": list(st),
            "floor": fl,
            "phase": ag.phase,
            "hp": 100.0,
            "obs": obs0.to_summary_dict(),
        })
        agents.append(ag)

    total_parallel_plan_calls = 0
    total_parallel_wall_ms = 0.0
    total_thread_cpu_ms = 0.0
    congestion_events = 0
    peak_cell_congestion = 1
    capacity_violations = 0
    tick_metrics: List[dict] = []

    def plan_single_worker(
        ag: AgentState,
        tick: int,
        cur_exit_set: Set[Coord],
        cur_exit_dist: Dict[Coord, float],
        cur_asm_dist: Dict[Coord, float],
        crowd_snap: Optional[Dict[int, Dict[Coord, int]]],
        local_crowd_snap: Optional[Dict[int, Dict[Coord, float]]],
        occupied_asm_cells: Set[Coord],
        blocked_snap: Set[Coord],
        broadcasts_snap: List[dict],
    ) -> Tuple[str, List[Coord], float]:
        t_s = time.perf_counter()
        if ag.phase == PHASE_TO_EXIT:
            targets = cur_exit_set
            # If blocked closures cut off an agent's isolated pocket, gracefully fall back to unblocked potential
            pfield = cur_exit_dist if ag.pos in cur_exit_dist else unblocked_exit_dist
        else:
            targets = all_asm_zone_cells - occupied_asm_cells
            if not targets:
                targets = all_asm_zone_cells
            pfield = cur_asm_dist if ag.pos in cur_asm_dist else unblocked_asm_dist

        order = commander.orders.get(ag.agent_id) if isinstance(commander, FloorGuides) else None
        if order and ag.phase == PHASE_TO_EXIT:
            _, targets, pfield, _ = order
        algo_obj = algo_instances[ag.agent_id]
        ctx = PlanContext(
            agent_id=ag.agent_id,
            start=ag.pos,
            prev_pos=ag.prev_pos,
            start_tick=tick,
            targets=targets,
            potential_field=pfield,
            phase=ag.phase,
            world=world,
            hazard=hazard,
            reward_cfg=cfg,
            crowd_field=crowd_snap if algo_obj.uses_crowd_field else None,
            local_crowd_field=local_crowd_snap if algo_obj.uses_crowd_field else None,
            fed=ag.fed,
            blocked_cells=blocked_snap,
            broadcasts=broadcasts_snap,
            local_vision_radius=local_vision_radius,
        )
        path = algo_obj.plan(ctx)
        if not path:
            path = [ag.pos]
        dt_ms = (time.perf_counter() - t_s) * 1000.0
        return ag.agent_id, path, dt_ms

    agent_by_id = {ag.agent_id: ag for ag in agents}
    occupied_asm: Set[Coord] = set()
    asm_occ_version: int = 0
    any_crowd_aware = any(algo_instances[ag.agent_id].uses_crowd_field for ag in agents)
    cur_broadcasts = closure_manager.active_broadcasts_up_to(0)

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(agents)))) as pool:
        rounds = 2 if (any_crowd_aware and len(agents) > 1) else 1
        for r_idx in range(rounds):
            crowd_snap, local_snap = (
                build_crowd_reservation_fields(agents, world, 0) if (r_idx > 0 and any_crowd_aware) else (None, None)
            )
            t_wave = time.perf_counter()
            futures = [
                pool.submit(
                    plan_single_worker,
                    ag, 0, exit_set, exit_dist, asm_joint_dist,
                    crowd_snap, local_snap, occupied_asm, current_blocked, cur_broadcasts,
                )
                for ag in agents
            ]
            for fut in futures:
                aid, path, cpu_ms = fut.result()
                ag = agent_by_id[aid]
                ag.plan = path
                ag.plan_idx = 0
                ag.replan_count += 1
                total_parallel_plan_calls += 1
                total_thread_cpu_ms += cpu_ms
            total_parallel_wall_ms += (time.perf_counter() - t_wave) * 1000.0

        final_tick = 0
        for t in range(max_ticks):
            active = [ag for ag in agents if ag.phase not in (PHASE_SAFE, PHASE_INCAPACITATED)]
            if not active:
                final_tick = t
                break
            final_tick = t + 1

            # 1. Sample building temperature sensors & invoke LLM Commander on schedule
            commander_broadcasted = False
            if t > 0:
                ssnap = sensor_network.sample(hazard, t)
                sensor_frames.append({"t": t, "readings": ssnap["readings"]})
                if commander is not None and not isinstance(commander, FloorGuides) and (t == 4 or (t % max(4, commander_interval) == 0)):
                    llm_payload = sensor_network.to_llm_payload(ssnap)
                    decision = commander.decide(
                        tick=t,
                        sensor_payload=llm_payload,
                        topology_manifest=topo_manifest,
                        stairwell_manifest=stair_manifest,
                        already_closed_ids=closure_manager.closed_preset_ids(),
                    )
                    if decision is not None:
                        # Compute localization error against actual ignition sources for research telemetry
                        actual_fires = [ig.position for ig in hazard.ignitions if ig.start_tick <= t]
                        for inf in decision.inferred_fires:
                            ep = inf.get("estimated_pos")
                            if ep and actual_fires:
                                err = min(abs(ep[0] - af[0]) + abs(ep[1] - af[1]) + abs(ep[2] - af[2]) for af in actual_fires)
                                inf["error_blocks"] = round(err, 1)

                        issued_ids = []
                        for cl in decision.closures:
                            z = closure_manager.add_preset_closure(
                                preset_id=cl["target_id"],
                                start_tick=t,
                                source="llm_commander",
                                reason=cl.get("reason", "引导员温度监测封锁"),
                                emit_broadcast=False,
                            )
                            if z is not None:
                                issued_ids.append(z.id)
                        if decision.broadcast_message:
                            closure_manager.add_broadcast_only(
                                BroadcastAlert(
                                    tick=t,
                                    source="llm_commander",
                                    message=decision.broadcast_message,
                                    closure_ids=issued_ids,
                                    inferred_fires=decision.inferred_fires,
                                    reasoning=decision.reasoning,
                                )
                            )
                        commander_events.append(decision.to_dict())
                        if issued_ids:
                            commander_broadcasted = True

            # 2. Check dynamic roadblock & safe-exit changes -> recompute blocked geodesic potentials!
            if closure_policy:
                closure_policy.route_observations.exits = tuple(exits)
                decision = closure_policy.review(t, max(1, commander_interval),
                    (ssnap if t else snap0)['readings'], meter.timeline, closure_manager)
                if decision:
                    commander_events.append(decision)
            oracle_event = None
            if oracle:
                oracle_event = oracle.review(world, hazard, meter, exits, active, t,
                                            closure_manager, max(1, commander_interval))
            new_blocked = closure_manager.active_blocked_cells(t)
            blocked_changed = new_blocked != current_blocked
            if blocked_changed:
                current_blocked = new_blocked

            new_safe = compute_safe_exits(exits, hazard, t)
            exits_changed = set(new_safe) != exit_set
            if exits_changed:
                active_exits = new_safe
                exit_set = set(active_exits)
                unblocked_exit_dist = world.geodesic_distances(active_exits)

            asm_changed = len(occupied_asm) != asm_occ_version
            if blocked_changed or exits_changed:
                exit_dist = world.geodesic_distances(active_exits, blocked=current_blocked) if current_blocked else dict(unblocked_exit_dist)
            if blocked_changed or exits_changed or asm_changed:
                free_asm = list(all_asm_zone_cells - occupied_asm) or list(all_asm_zone_cells)
                unblocked_asm_dist = world.geodesic_distances(free_asm)
                asm_joint_dist = world.geodesic_distances(free_asm, blocked=current_blocked) if current_blocked else dict(unblocked_asm_dist)
                asm_occ_version = len(occupied_asm)

            cur_broadcasts = closure_manager.active_broadcasts_up_to(t)

            guided_changes = set()
            if oracle:
                guided_changes, delivery = oracle.dispatch_orders(world, active, current_blocked, active_exits)
                if oracle_event is not None or delivery:
                    if oracle_event is None:
                        oracle_event = dict(tick=t, commander_mode='oracle')
                    oracle_event['orders'] = delivery
                    commander_events.append(oracle_event)
            elif isinstance(commander, SensorGuides):
                snapshot = ssnap if t else snap0
                recent = meter.timeline[-max(1,commander_interval):] if meter else []
                if closure_policy and closure_policy.selected:
                    from evacuation.guides.closure_zones import dispatch_closed
                    guided_changes, event = dispatch_closed(
                        closure_policy, world, exits, active_exits, t, active,
                        current_blocked, max(1, commander_interval))
                else:
                    guided_changes, event = commander.dispatch(world, exits, t, active, snapshot["readings"],
                                                              recent, max(1,commander_interval))
                if event:
                    commander_events.append(event)
            elif isinstance(commander, FloorGuides):
                if meter:
                    commander.queue = meter.queue
                    commander.period = meter.period
                guided_changes, event = commander.refresh(world, hazard, t, active, active_exits,
                                                         current_blocked, max(1, commander_interval))
                if event:
                    commander_events.append(event)

            # 3. Trigger concurrent replanning when closures/broadcasts/hazards change
            to_replan: List[AgentState] = []
            for ag in active:
                algo_obj = algo_instances[ag.agent_id]
                reason = False
                if blocked_changed or commander_broadcasted or ag.agent_id in guided_changes:
                    reason = True
                elif ag.plan_idx + 1 >= len(ag.plan):
                    reason = True
                elif exits_changed and ag.phase == PHASE_TO_EXIT:
                    reason = True
                elif ag.stall_ticks >= 2:
                    reason = True
                elif t > 0 and t % replan_interval == 0:
                    reason = True
                else:
                    look = ag.plan[ag.plan_idx + 1 : min(len(ag.plan), ag.plan_idx + 8)]
                    for k, cell in enumerate(look, start=1):
                        if cell in current_blocked:
                            reason = True
                            break
                        if local_vision_radius is not None:
                            if abs(cell[0] - ag.pos[0]) + abs(cell[1] - ag.pos[1]) + abs(cell[2] - ag.pos[2]) > local_vision_radius:
                                continue
                        if hazard.is_lethal(cell, t + k):
                            reason = True
                            break
                        if algo_obj.uses_crowd_field and (
                            hazard.get_heat(cell, t + k) > 0.45 or hazard.get_smoke(cell, t + k) > 0.55
                        ):
                            reason = True
                            break
                if reason:
                    to_replan.append(ag)

            if to_replan:
                crowd_snap, local_snap = (
                    build_crowd_reservation_fields(agents, world, t) if any_crowd_aware else (None, None)
                )
                occ_copy = set(occupied_asm)
                blk_copy = set(current_blocked)
                t_wave = time.perf_counter()
                futures = [
                    pool.submit(
                        plan_single_worker,
                        ag, t, exit_set, exit_dist, asm_joint_dist,
                        crowd_snap, local_snap, occ_copy, blk_copy, cur_broadcasts,
                    )
                    for ag in to_replan
                ]
                for fut in futures:
                    aid, path, cpu_ms = fut.result()
                    ag = agent_by_id[aid]
                    ag.plan = path
                    ag.plan_idx = 0
                    ag.replan_count += 1
                    total_parallel_plan_calls += 1
                    total_thread_cpu_ms += cpu_ms
                total_parallel_wall_ms += (time.perf_counter() - t_wave) * 1000.0

            def priority_key(ag: AgentState):
                imm_risk = hazard.get_heat(ag.pos, t) * 2.0 + hazard.get_smoke(ag.pos, t) + ag.fed
                rem = exit_dist.get(ag.pos, 999.0) if ag.phase == PHASE_TO_EXIT else asm_joint_dist.get(ag.pos, 999.0)
                return (-imm_risk, rem, ag.agent_id)

            ordered = sorted(active, key=priority_key)
            t_next = t + 1
            next_occ: Dict[Coord, int] = defaultdict(int)
            # Count every non-incapacitated agent so occupancy is identical with or without a meter.
            for ag in agents:
                if ag.phase != PHASE_INCAPACITATED:
                    next_occ[ag.pos] += 1

            used_edges: Set[Tuple[Coord, Coord]] = set()
            chosen_next: Dict[str, Coord] = {}

            if meter:
                meter.begin(t, active)
            for ag in ordered:
                next_occ[ag.pos] -= 1
                desired = ag.plan[ag.plan_idx + 1] if ag.plan_idx + 1 < len(ag.plan) else ag.pos
                order = commander.orders.get(ag.agent_id) if isinstance(commander, FloorGuides) else None
                guide_field = order[2] if order and not commander.goal_only and ag.phase == PHASE_TO_EXIT else None
                if guide_field is not None and (desired not in world.edges[ag.pos] or
                        guide_field.get(desired, float("inf")) >= guide_field.get(ag.pos, 0)):
                    candidates = [p for p in world.edges[ag.pos]
                                  if guide_field.get(p, float("inf")) < guide_field.get(ag.pos, 0)
                                  and not hazard.is_lethal(p, t_next) and p not in current_blocked]
                    desired = min(candidates, key=lambda p: (guide_field[p], hazard.get_heat(p, t_next), p),
                                  default=ag.pos)
                    ag.plan, ag.plan_idx = [ag.pos, desired], 0
                # Enforce strict graph adjacency so stale plans or custom policies can never teleport
                if desired != ag.pos and desired not in world.edges[ag.pos]:
                    desired = ag.pos
                    ag.plan = [ag.pos]
                    ag.plan_idx = 0
                cap = 2 if (world.clearance[desired] >= 3 and desired not in world.is_stair and desired not in world.is_door) else 1
                if desired in all_asm_zone_cells:
                    cap = 3

                if oracle and any(desired in zone.cells and ag.pos not in zone.cells for zone in oracle.closed.values()):
                    desired = ag.pos
                    ag.plan, ag.plan_idx = [ag.pos], 0
                swap_conflict = (desired, ag.pos) in used_edges and desired != ag.pos
                blocked_move = desired in current_blocked and ag.pos not in current_blocked
                if closure_policy and desired in closure_policy.entry_cells and ag.pos not in closure_policy.entry_cells:
                    blocked_move = True
                gate = meter.crossing.get((ag.pos, desired)) if meter else None
                if gate and meter.next[gate] > t and not blocked_move and not hazard.is_lethal(desired,t_next):
                    chosen = ag.pos
                    meter.wait[ag.agent_id] += 1
                    meter.row[gate]["denied"] += 1
                    ag.stall_ticks += 1
                elif next_occ[desired] < cap and not swap_conflict and not blocked_move and not hazard.is_lethal(desired, t_next):
                    chosen = desired
                    ag.plan_idx += 1
                    ag.stall_ticks = 0
                else:
                    chosen = ag.pos
                    congestion_events += 1
                    ag.stall_ticks += 1
                    if ag.stall_ticks >= 1:
                        pfield = exit_dist if ag.phase == PHASE_TO_EXIT else asm_joint_dist
                        if guide_field is not None:
                            pfield = guide_field
                        best_alt = None
                        best_alt_score = float("inf")
                        risk_aware = algo_instances[ag.agent_id].uses_crowd_field
                        for nb in world.edges[ag.pos]:
                            nb_cap = 3 if nb in all_asm_zone_cells else (2 if world.clearance[nb] >= 3 else 1)
                            if meter and (nb in world.is_stair or nb in world.is_door) and nb not in all_asm_zone_cells:
                                nb_cap = 1
                            if (
                                (guide_field is not None and (pfield.get(nb,float("inf")) > pfield.get(ag.pos,0)
                                     or ((nb in world.is_stair or nb in world.is_door) and next_occ[nb] >= 1)))
                                or (meter and meter.next[meter.crossing.get((ag.pos,nb))] > t)
                                or (closure_policy and nb in closure_policy.entry_cells and ag.pos not in closure_policy.entry_cells)
                                or (oracle and any(nb in zone.cells and ag.pos not in zone.cells for zone in oracle.closed.values()))
                                or next_occ[nb] >= nb_cap
                                or (nb, ag.pos) in used_edges
                                or (nb in current_blocked and ag.pos not in current_blocked)
                                or hazard.is_lethal(nb, t_next)
                            ):
                                continue
                            sc = pfield.get(nb, 999.0)
                            if risk_aware:
                                sc += 15.0 * hazard.get_heat(nb, t_next) + 6.0 * hazard.get_smoke(nb, t_next)
                            if sc < best_alt_score:
                                best_alt_score = sc
                                best_alt = nb
                        if best_alt is not None and best_alt_score <= pfield.get(ag.pos, 999.0) + 2.5:
                            chosen = best_alt
                            ag.plan = [chosen]  # Invalidate stale plan so next tick replans from best_alt
                            ag.plan_idx = 0
                            ag.stall_ticks = 0
                            if closure_policy and closure_policy.selected and best_alt != desired:
                                ag.plan, ag.plan_idx = [best_alt], 0

                if meter:
                    passed = meter.crossing.get((ag.pos, chosen))
                    if passed:
                        meter.next[passed] = max(meter.next[passed], t) + meter.period_of(passed)
                        meter.row[passed]["entries"] += 1
                if meter and getattr(commander, 'needs_queue_meter', False):
                    meter.observe_wait(ag.pos, desired, chosen)
                chosen_next[ag.agent_id] = chosen
                next_occ[chosen] += 1
                if chosen != ag.pos:
                    used_edges.add((ag.pos, chosen))

            if meter:
                for cell,count in next_occ.items():
                    capacity = (3 if cell in all_asm_zone_cells else
                                2 if world.clearance[cell]>=3 and cell not in world.is_stair and cell not in world.is_door else 1)
                    if count > capacity:
                        capacity_violations += 1
                meter.finish(t)
            peak_cell_congestion = max(peak_cell_congestion, max(next_occ.values()) if next_occ else 1)

            for ag in agents:
                if ag.phase in (PHASE_SAFE, PHASE_INCAPACITATED):
                    ag.history.append({
                        "t": t_next,
                        "pos": list(ag.pos),
                        "floor": world.floors[ag.pos],
                        "phase": ag.phase,
                        "hp": round(max(0.0, (1.0 - ag.fed) * 100.0), 1),
                    })
                    continue

                nxt = chosen_next[ag.agent_id]
                reached_exit_now = ag.phase == PHASE_TO_EXIT and (nxt in exit_set or nxt in world.outdoor)
                reached_asm_now = (
                    (ag.phase == PHASE_TO_ASSEMBLY or reached_exit_now)
                    and nxt in all_asm_zone_cells
                    and nxt not in occupied_asm
                )
                if reached_exit_now and ag.exit_tick is None:
                    ag.exit_tick = t_next
                    ag.exit_used = nxt
                if reached_asm_now and ag.assembly_tick is None:
                    ag.assembly_tick = t_next
                    ag.assembly_slot = nxt
                    occupied_asm.add(nxt)

                pfield = exit_dist if ag.phase == PHASE_TO_EXIT else asm_joint_dist
                crowd_others = max(0, next_occ[nxt] - 1)
                local_crowd = sum(next_occ.get(nb, 0) for nb in world.edges[nxt]) * 0.5

                step_r, terms = evaluate_transition(
                    cur=ag.pos,
                    nxt=nxt,
                    prev=ag.prev_pos,
                    t_next=t_next,
                    phase=ag.phase,
                    reached_exit_now=reached_exit_now,
                    reached_assembly_now=reached_asm_now,
                    world=world,
                    hazard=hazard,
                    potential_field=pfield,
                    cfg=cfg,
                    crowd_at_nxt=crowd_others,
                    local_crowd_at_nxt=local_crowd,
                )

                h_val = hazard.get_heat(nxt, t_next)
                s_val = hazard.get_smoke(nxt, t_next)
                ag.peak_heat = max(ag.peak_heat, h_val)
                ag.peak_smoke = max(ag.peak_smoke, s_val)
                ag.cum_heat += h_val
                ag.cum_smoke += s_val

                if hazard.is_lethal(nxt, t_next):
                    ag.fed = 1.0
                    ag.phase = PHASE_INCAPACITATED
                else:
                    ag.fed = min(1.0, ag.fed + compute_fed_increment(h_val, s_val, cfg))
                    if ag.fed >= 1.0:
                        ag.phase = PHASE_INCAPACITATED
                        step_r += cfg.lethal_penalty
                        terms["lethal"] = cfg.lethal_penalty
                    elif reached_asm_now:
                        ag.phase = PHASE_SAFE
                    elif reached_exit_now:
                        ag.phase = PHASE_TO_ASSEMBLY
                        ag.plan = []

                ag.total_reward += step_r
                for k, v in terms.items():
                    ag.reward_breakdown[k] = ag.reward_breakdown.get(k, 0.0) + v

                ag.prev_pos, ag.pos = ag.pos, nxt
                obs = build_observation(
                    ag.agent_id,
                    ag.pos,
                    ag.prev_pos,
                    t_next,
                    ag.phase,
                    ag.fed,
                    world,
                    hazard,
                    exit_dist,
                    asm_joint_dist,
                    len(active_exits),
                    crowd_others,
                    local_crowd,
                )
                ag.history.append({
                    "t": t_next,
                    "pos": list(ag.pos),
                    "floor": world.floors[ag.pos],
                    "phase": ag.phase,
                    "hp": round(max(0.0, (1.0 - ag.fed) * 100.0), 1),
                    "obs": obs.to_summary_dict(),
                })

            n_safe = sum(1 for a in agents if a.phase == PHASE_SAFE)
            n_out = sum(1 for a in agents if a.phase in (PHASE_TO_ASSEMBLY, PHASE_SAFE))
            n_incap = sum(1 for a in agents if a.phase == PHASE_INCAPACITATED)
            tick_metrics.append({
                "t": t_next,
                "indoor": len(agents) - n_out - n_incap,
                "outdoor_enroute": n_out - n_safe,
                "safe_at_assembly": n_safe,
                "incapacitated": n_incap,
                "active_fire_cells": len(hazard.fire[hazard.clamp_t(t_next)]),
                "active_smoke_cells": len(hazard.smoke[hazard.clamp_t(t_next)]),
            })

    total_wall_ms = (time.perf_counter() - t_wall_start) * 1000.0

    # Optional run-to-terminal enforcement: anyone still not safe after full flashover
    # horizon (permanently fire-trapped or algorithm-deadlocked) is finalized as incapacitated.
    trapped_at_horizon = 0
    if resolve_unfinished_as_incapacitated:
        for ag in agents:
            if ag.phase not in (PHASE_SAFE, PHASE_INCAPACITATED):
                ag.phase = PHASE_INCAPACITATED
                ag.fed = 1.0
                ag.total_reward += cfg.lethal_penalty
                ag.reward_breakdown["lethal"] = ag.reward_breakdown.get("lethal", 0.0) + cfg.lethal_penalty
                trapped_at_horizon += 1

    # Aggregate statistics (global + per-algorithm breakdown)
    n_agents = max(1, len(agents))
    safe_agents = [a for a in agents if a.phase == PHASE_SAFE]
    out_agents = [a for a in agents if a.exit_tick is not None and a.phase != PHASE_INCAPACITATED]
    incap_agents = [a for a in agents if a.phase == PHASE_INCAPACITATED]

    exit_usage = Counter()
    for a in agents:
        if a.exit_used is not None:
            nearest_e = min(exits, key=lambda e: abs(e[0] - a.exit_used[0]) + abs(e[2] - a.exit_used[2]))
            exit_usage[f"{nearest_e[0]},{nearest_e[1]},{nearest_e[2]}"] += 1

    used_tot = sum(exit_usage.values())
    exit_entropy = 0.0
    if used_tot > 0:
        for cnt in exit_usage.values():
            p = cnt / used_tot
            exit_entropy -= p * math.log2(p)

    asm_ticks = sorted(a.assembly_tick for a in safe_agents if a.assembly_tick is not None)
    exit_ticks = sorted(a.exit_tick for a in out_agents if a.exit_tick is not None)

    by_algo: Dict[str, dict] = {}
    algo_groups: Dict[str, List[AgentState]] = defaultdict(list)
    for a in agents:
        algo_groups[a.algorithm].append(a)
    for algo_id, grp in algo_groups.items():
        g_safe = [x for x in grp if x.phase == PHASE_SAFE]
        g_incap = [x for x in grp if x.phase == PHASE_INCAPACITATED]
        g_asm_t = [x.assembly_tick for x in g_safe if x.assembly_tick is not None]
        by_algo[algo_id] = {
            "count": len(grp),
            "safe": len(g_safe),
            "survival_rate": round((len(grp) - len(g_incap)) / len(grp), 4),
            "mean_hp": round(sum(max(0.0, (1.0 - x.fed) * 100.0) for x in grp) / len(grp), 2),
            "mean_reward": round(sum(x.total_reward for x in grp) / len(grp), 2),
            "mean_cum_heat": round(sum(x.cum_heat for x in grp) / len(grp), 3),
            "mean_cum_smoke": round(sum(x.cum_smoke for x in grp) / len(grp), 3),
            "mean_asm_tick": round(sum(g_asm_t) / len(g_asm_t), 1) if g_asm_t else None,
        }

    summary = {
        "algorithm": "mixed" if len(algo_groups) > 1 else (next(iter(algo_groups.keys())) if algo_groups else algorithm),
        "num_agents": len(agents),
        "max_workers": max_workers,
        "total_ticks": final_tick,
        "safe_at_assembly": len(safe_agents),
        "evacuated_building": len(out_agents),
        "incapacitated": len(incap_agents),
        "trapped_at_horizon": trapped_at_horizon,
        "survival_rate": round((len(agents) - len(incap_agents)) / n_agents, 4),
        "assembly_completion_rate": round(len(safe_agents) / n_agents, 4),
        "mean_exit_tick": round(sum(exit_ticks) / len(exit_ticks), 2) if exit_ticks else None,
        "mean_assembly_tick": round(sum(asm_ticks) / len(asm_ticks), 2) if asm_ticks else None,
        "p95_assembly_tick": asm_ticks[min(len(asm_ticks) - 1, int(0.95 * len(asm_ticks)))] if asm_ticks else None,
        "mean_final_hp": round(sum(max(0.0, (1.0 - a.fed) * 100.0) for a in agents) / n_agents, 2),
        "mean_reward": round(sum(a.total_reward for a in agents) / n_agents, 2),
        "mean_cum_heat": round(sum(a.cum_heat for a in agents) / n_agents, 3),
        "mean_cum_smoke": round(sum(a.cum_smoke for a in agents) / n_agents, 3),
        "congestion_yield_events": congestion_events,
        "peak_cell_occupancy": peak_cell_congestion,
        "exit_usage": dict(exit_usage),
        "exit_balance_entropy": round(exit_entropy, 3),
        "parallel_plan_calls": total_parallel_plan_calls,
        "parallel_planning_wall_ms": round(total_parallel_wall_ms, 1),
        "thread_cpu_sum_ms": round(total_thread_cpu_ms, 1),
        "concurrency_speedup": round(total_thread_cpu_ms / max(1.0, total_parallel_wall_ms), 2),
        "total_sim_wall_ms": round(total_wall_ms, 1),
        "by_algorithm": by_algo,
        "closures_count": len(closure_manager.zones),
        "broadcasts_count": len(closure_manager.broadcasts),
        "commander_decisions": len(commander_events),
        "local_vision_radius": local_vision_radius,
    }

    agents_out = []
    for a in agents:
        agents_out.append({
            "id": a.agent_id,
            "algorithm": a.algorithm,
            "color": a.color,
            "start": list(a.start),
            "start_floor": a.start_floor,
            "assembly_slot": list(a.assembly_slot),
            "final_phase": a.phase,
            "exit_tick": a.exit_tick,
            "assembly_tick": a.assembly_tick,
            "exit_used": list(a.exit_used) if a.exit_used else None,
            "final_hp": round(max(0.0, (1.0 - a.fed) * 100.0), 1),
            "total_reward": round(a.total_reward, 2),
            "reward_breakdown": {k: round(v, 2) for k, v in a.reward_breakdown.items()},
            "peak_heat": round(a.peak_heat, 3),
            "peak_smoke": round(a.peak_smoke, 3),
            "replan_count": a.replan_count,
            "history": a.history,
        })

    return {
        "summary": summary,
        "tick_metrics": tick_metrics,
        "agents": agents_out,
        "closures": closure_manager.export_zones(),
        "broadcasts": closure_manager.export_broadcasts(),
        "commander_events": commander_events,
        "stair_meter": {"timeline":meter.timeline, "wait":dict(meter.wait)} if meter else None,
        "capacity_violations": capacity_violations,
        "sensor_manifest": topo_manifest,
        "sensor_frames": sensor_frames,
    }
