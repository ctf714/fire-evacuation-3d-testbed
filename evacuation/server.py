"""Interactive local backend server for live simulation editing, 3D playback,
and pluggable algorithm selection.

Endpoints:
- GET  /api/meta          : Building geometry, registered algorithms, defaults
- POST /api/sample-agents : Resample N well-spaced valid indoor agent starts
- POST /api/snap          : Snap a clicked (x, z, floor) to a valid walkable cell
- POST /api/simulate      : Run live custom simulation & return 3D replay bundle
"""
from __future__ import annotations

import functools
import http.server
import json
import socket
import socketserver
import threading
import time
from pathlib import Path
from typing import List, Optional

from evacuation.algorithms import has_algorithm, list_algorithms
from evacuation.closures import ClosureManager
from evacuation.commander import create_commander
from evacuation.crowd import run_concurrent_crowd_simulation, sample_distributed_starts
from evacuation.hazard import FireIgnition, HazardConfig, HazardField
from evacuation.reward import RewardConfig
from evacuation.sensors import SensorNetwork
from evacuation.world import Coord, EvacuationWorld, load_or_build_world

BOOT_TIME = time.strftime('%Y-%m-%d %H:%M:%S')

try:  # 出口选择插件属于可选接入层；导入失败不影响服务器启动
    from evacuation.custom import exit_choice as _exit_choice
except Exception:  # pragma: no cover
    _exit_choice = None


class SimulationService:
    """Thread-safe stateful backend holding the cached 3D building world."""

    def __init__(self, root: Path):
        self.root = root
        self.scenario_path = root / "scenario.json"
        self.cache_path = root / "artifacts" / "world_3d.json"
        self.bundle_path = root / "artifacts" / "simulation_bundle.json"
        self.lock = threading.Lock()

        self.default_scenario = json.loads(self.scenario_path.read_text(encoding="utf-8"))
        self.world: EvacuationWorld = load_or_build_world(
            root / self.default_scenario["world"],
            self.cache_path,
            rebuild=False,
        )
        self.sensor_network = SensorNetwork(self.world)
        # Snap default landmarks once
        for ex in self.default_scenario["exits"]:
            ex["position"] = list(self.world.snap_node(tuple(ex["position"]), max_floor=1))
        for asm in self.default_scenario["assemblyPoints"]:
            asm["position"] = list(self.world.snap_node(tuple(asm["position"]), require_indoor=False, max_floor=0))
        for ig in self.default_scenario["fireSources"]:
            ig["position"] = list(self.world.snap_node(tuple(ig["position"]), require_indoor=True))

    def snap_click(
        self,
        x: float,
        z: float,
        floor: Optional[int] = None,
        y: Optional[float] = None,
        require_indoor: Optional[bool] = True,
    ) -> dict:
        """Snap a user click on the 2D/3D map to the nearest valid walkable cell."""
        pool = self.world.nodes
        if require_indoor is True:
            pool = [n for n in pool if n in self.world.indoor]
        elif require_indoor is False:
            pool = [n for n in pool if n in self.world.outdoor]

        if floor is not None and floor in (0, 1, 2, 3, 4):
            floor_pool = [n for n in pool if self.world.floors[n] == floor]
            if floor_pool:
                pool = floor_pool

        if y is None:
            floor_y = {0: 2, 1: 3, 2: 8, 3: 13, 4: 18}
            ty = floor_y.get(floor, 3) if floor is not None else 3
        else:
            ty = y

        best = min(pool, key=lambda n: abs(n[0] - x) + abs(n[2] - z) + 0.5 * abs(n[1] - ty))
        return {
            "position": list(best),
            "floor": self.world.floors[best],
            "indoor": best in self.world.indoor,
            "clearance": self.world.clearance[best],
        }

    def sample_agents(
        self,
        num_agents: int,
        default_algorithm: str = "reward_driven",
        seed: int = 42,
        fire_positions: Optional[List[Coord]] = None,
    ) -> List[dict]:
        if not has_algorithm(default_algorithm):
            default_algorithm = "reward_driven"
        fpos = fire_positions or [tuple(ig["position"]) for ig in self.default_scenario["fireSources"]]
        starts = sample_distributed_starts(self.world, fpos, count=max(1, min(120, num_agents)), seed=seed)
        return [
            {
                "id": f"R{i + 1:02d}",
                "start": list(st),
                "floor": self.world.floors[st],
                "algorithm": default_algorithm,
            }
            for i, st in enumerate(starts)
        ]

    def get_meta(self) -> dict:
        crowd_cfg = self.default_scenario.get("crowdDemo", {})
        default_agents = self.sample_agents(
            num_agents=int(crowd_cfg.get("numAgents", 30)),
            default_algorithm="reward_driven",
            seed=int(crowd_cfg.get("seed", 42)),
        )
        return {
            "bounds": list(self.world.bounds),
            "algorithms": list_algorithms(),
            "presetStairwells": ClosureManager.preset_manifest(),
            "sensors": self.sensor_network.topology_manifest(),
            "defaultScenario": self.default_scenario,
            "defaultAgents": default_agents,
            "geometry": {
                "floors": self.world.floor_geometry,
                "walls": self.world.wall_geometry,
                "stairs": self.world.stair_geometry,
                "doors": self.world.door_geometry,
                "outdoorGrass": self.world.outdoor_grass,
            },
        }

    def run_custom_simulation(self, payload: dict) -> dict:
        """Run a full custom simulation from frontend parameters and update artifacts."""
        t0 = time.perf_counter()

        # 0. 网页端输入的出口决策 LLM 凭据（仅驻留进程内存，不写盘、不进 bundle）。
        #    每次仿真都重建决策器，LLM 调用预算按次重置。
        exit_llm = payload.get("exitChoiceLlm") or {}
        if _exit_choice is not None:
            _exit_choice.configure_llm(
                api_key=str(exit_llm.get("apiKey") or ""),
                base_url=str(exit_llm.get("baseUrl") or ""),
                model=str(exit_llm.get("model") or ""),
            )
            _exit_choice.begin_run()

        # 1. Resolve exits & assembly points
        exits_raw = payload.get("exits") or self.default_scenario["exits"]
        assemblies_raw = payload.get("assemblyPoints") or self.default_scenario["assemblyPoints"]
        exits_resolved: List[Coord] = []
        exits_clean = []
        for idx, ex in enumerate(exits_raw):
            pos = self.world.snap_node(tuple(int(v) for v in ex["position"]), max_floor=1)
            exits_resolved.append(pos)
            exits_clean.append({
                "id": ex.get("id", f"E{idx + 1}"),
                "name": ex.get("name", f"Exit_{idx + 1}"),
                "position": list(pos),
            })

        assemblies_resolved: List[Coord] = []
        assemblies_clean = []
        for idx, asm in enumerate(assemblies_raw):
            pos = self.world.snap_node(tuple(int(v) for v in asm["position"]), require_indoor=False, max_floor=0)
            assemblies_resolved.append(pos)
            assemblies_clean.append({
                "id": asm.get("id", f"A{idx + 1}"),
                "name": asm.get("name", f"Assembly_{idx + 1}"),
                "position": list(pos),
            })

        # 2. Resolve custom fire ignition sources
        fires_raw = payload.get("fireSources") or self.default_scenario["fireSources"]
        ignitions: List[FireIgnition] = []
        fires_clean = []
        for idx, ig in enumerate(fires_raw):
            pos = self.world.snap_node(tuple(int(v) for v in ig["position"]), require_indoor=True)
            st = max(0, int(ig.get("startTick", 0)))
            inten = max(0.2, min(1.0, float(ig.get("intensity", 0.85))))
            name = str(ig.get("name") or f"Fire_{idx + 1}")
            ignitions.append(FireIgnition(name=name, position=pos, start_tick=st, initial_intensity=inten))
            fires_clean.append({"name": name, "position": list(pos), "startTick": st, "intensity": inten})

        # 3. Resolve fire propagation speed & hazard parameters
        h_default = self.default_scenario.get("hazard", {})
        h_in = payload.get("hazard", {})
        speed_mult = max(0.15, min(3.5, float(payload.get("fireSpeedMultiplier", 1.0))))
        total_ticks = max(40, min(300, int(h_in.get("totalTicks", h_default.get("totalTicks", 210)))))

        h_cfg = HazardConfig(
            total_ticks=total_ticks,
            base_fire_spread=float(h_in.get("baseFireSpread", h_default.get("baseFireSpread", 0.085))) * speed_mult,
            fuel_spread_boost=float(h_in.get("fuelSpreadBoost", h_default.get("fuelSpreadBoost", 0.22))) * speed_mult,
            upward_buoyancy_fire=float(h_in.get("upwardBuoyancyFire", h_default.get("upwardBuoyancyFire", 1.45))),
            fire_growth_rate=0.14 * max(0.4, min(2.2, speed_mult)),
            smoke_emission=float(h_in.get("smokeEmission", h_default.get("smokeEmission", 0.34))) * max(0.5, min(2.0, speed_mult)),
            smoke_diffusion=float(h_in.get("smokeDiffusion", h_default.get("smokeDiffusion", 0.22))),
            smoke_upward_boost=float(h_in.get("smokeUpwardBoost", h_default.get("smokeUpwardBoost", 2.1))),
            lethal_fire_threshold=float(h_in.get("lethalFireThreshold", h_default.get("lethalFireThreshold", 0.78))),
        )
        hazard = HazardField(self.world, ignitions, h_cfg)

        # 4. Resolve custom agent list (individual count, positions, per-agent algorithms!)
        default_algo = str(payload.get("defaultAlgorithm") or "reward_driven")
        if not has_algorithm(default_algo):
            default_algo = "reward_driven"

        agents_raw = payload.get("agents")
        if agents_raw and isinstance(agents_raw, list):
            agent_specs = []
            for idx, a in enumerate(agents_raw[:120]):
                aid = str(a.get("id") or f"R{idx + 1:02d}")
                pos = self.world.snap_node(tuple(int(v) for v in a["start"]))
                algo = str(a.get("algorithm") or default_algo)
                if not has_algorithm(algo):
                    algo = default_algo
                agent_specs.append({"id": aid, "start": pos, "algorithm": algo, "params": a.get("params")})
        else:
            num_agents = max(1, min(120, int(payload.get("numAgents", 30))))
            seed = int(payload.get("seed", 42))
            sampled = self.sample_agents(num_agents, default_algo, seed, [ig.position for ig in ignitions])
            agent_specs = [{"id": a["id"], "start": tuple(a["start"]), "algorithm": a["algorithm"]} for a in sampled]

        max_workers = max(1, min(16, int(payload.get("maxWorkers", 8))))
        replan_interval = max(2, min(30, int(payload.get("replanInterval", 8))))
        reward_cfg = RewardConfig()

        # 5. Setup manual closures, temperature sensor network, LLM commander, & local-vision switch
        closure_mgr = ClosureManager(self.world, max_ticks=total_ticks)
        closure_mgr.load_manual_closures(payload.get("closures"))

        commander_cfg = payload.get("commander")
        commander = create_commander(commander_cfg)
        commander_interval = max(4, min(50, int((commander_cfg or {}).get("interval", 12))))

        lvr_raw = payload.get("localVisionRadius")
        local_vision_radius = int(lvr_raw) if (lvr_raw is not None and int(lvr_raw) > 0) else None

        # Run the user-configured simulation (supporting closures, sensors, & LLM commander broadcasts)
        custom_crowd = run_concurrent_crowd_simulation(
            agent_specs=agent_specs,
            exits=exits_resolved,
            assembly_points=assemblies_resolved,
            world=self.world,
            hazard=hazard,
            cfg=reward_cfg,
            algorithm=default_algo,
            max_ticks=total_ticks,
            replan_interval=replan_interval,
            max_workers=max_workers,
            closure_manager=closure_mgr,
            sensor_network=SensorNetwork(self.world),
            commander=commander,
            stair_period=payload.get("stairPeriod"),
            stair_periods=payload.get("stairPeriods"),
            commander_interval=commander_interval,
            local_vision_radius=local_vision_radius,
        )
        if _exit_choice is not None:
            _exit_choice.attach_run_metadata(custom_crowd)

        max_frame_t = max(custom_crowd["summary"]["total_ticks"], 1)
        hazard_frames = hazard.export_compact_frames(max_frame_t, step=1)

        scenario_out = {
            "world": self.default_scenario["world"],
            "minecraftVersion": self.default_scenario.get("minecraftVersion", "1.21"),
            "bounds": list(self.world.bounds),
            "exits": exits_clean,
            "assemblyPoints": assemblies_clean,
            "fireSources": fires_clean,
            "fireSpeedMultiplier": speed_mult,
            "hazard": {
                "totalTicks": total_ticks,
                "baseFireSpread": round(h_cfg.base_fire_spread, 4),
                "fuelSpreadBoost": round(h_cfg.fuel_spread_boost, 4),
                "smokeEmission": round(h_cfg.smoke_emission, 4),
            },
        }

        bundle = {
            "meta": {
                "title": "教学楼 3D 火灾疏散算法测试台",
                "runConfig": {
                    "commanderMode": str((commander_cfg or {}).get("mode", "off")),
                    "observation": (commander_cfg or {}).get("observation"),
                    "model": (commander_cfg or {}).get("model"),
                    "endpointHost": str((commander_cfg or {}).get("baseUrl", "")).split("/")[2] if "//" in str((commander_cfg or {}).get("baseUrl", "")) else None,
                    "localVisionRadius": local_vision_radius,
                    "stairPeriod": payload.get("stairPeriod"),
                    "maxWorkers": max_workers,
                    "replanInterval": replan_interval,
                    "totalTicks": total_ticks,
                },
                "bounds": list(self.world.bounds),
                "maxTick": max_frame_t,
                "fireSpeedMultiplier": speed_mult,
                "serverComputeMs": round((time.perf_counter() - t0) * 1000.0, 1),
                "algorithms": list_algorithms(),
            },
            "scenario": scenario_out,
            "geometry": {
                "floors": self.world.floor_geometry,
                "walls": self.world.wall_geometry,
                "stairs": self.world.stair_geometry,
                "doors": self.world.door_geometry,
                "outdoorGrass": self.world.outdoor_grass,
            },
            "hazardFrames": hazard_frames,
            "crowd": {
                "custom": custom_crowd,
            },
        }

        with self.lock:
            self.bundle_path.parent.mkdir(parents=True, exist_ok=True)
            self.bundle_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")

        return bundle


class EvacuationHTTPHandler(http.server.SimpleHTTPRequestHandler):
    service: SimulationService = None  # injected via partial/class attribute

    def log_message(self, format: str, *args) -> None:
        # Clean concise access log
        if args and str(args[0]).startswith(("POST", "GET /api/")):
            print(f"[API] {args[0]} -> {args[1]}", flush=True)

    def _send_json(self, obj: dict, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        body = self.rfile.read(length)
        return json.loads(body.decode("utf-8"))

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/api/version":
            import importlib, hashlib, os
            info = {"pid": os.getpid(), "started": BOOT_TIME,
                    "commander_sha": hashlib.sha256(
                        Path(__file__).with_name("commander.py").read_bytes()).hexdigest()[:12],
                    "modes": {}}
            for name in ("oracle_guides", "exit_window_guides", "closure_zones",
                         "route_observations", "network_closure"):
                try:
                    info["modes"][name] = bool(importlib.import_module(f"evacuation.{name}"))
                except Exception as err:
                    info["modes"][name] = type(err).__name__
            return self._send_json(info)
        if path == "/api/meta":
            self._send_json(self.service.get_meta())
            return
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/visualizer/index.html")
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        try:
            payload = self._read_json()
            if path == "/api/snap":
                res = self.service.snap_click(
                    x=float(payload.get("x", 40)),
                    z=float(payload.get("z", 35)),
                    floor=int(payload["floor"]) if payload.get("floor") is not None else None,
                    y=float(payload["y"]) if payload.get("y") is not None else None,
                    require_indoor=payload.get("requireIndoor", True),
                )
                self._send_json(res)
                return
            if path == "/api/sample-agents":
                fires = None
                if payload.get("fireSources"):
                    fires = [tuple(int(v) for v in ig["position"]) for ig in payload["fireSources"]]
                agents = self.service.sample_agents(
                    num_agents=int(payload.get("numAgents", 30)),
                    default_algorithm=str(payload.get("defaultAlgorithm", "reward_driven")),
                    seed=int(payload.get("seed", 42)),
                    fire_positions=fires,
                )
                self._send_json({"agents": agents})
                return
            if path == "/api/simulate":
                bundle = self.service.run_custom_simulation(payload)
                self._send_json(bundle)
                return
            self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


class ReusableThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    # Windows otherwise lets several processes share 8765, and the browser may
    # reach a stale build. Refuse the second bind instead.
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def start_server(root: Path, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    print(f"Loading 3D Minecraft school world from {root / 'assets' / 'a1'}...", flush=True)
    service = SimulationService(root)
    print(
        f"World ready ({len(service.world.nodes)} nodes). Registered algorithms: "
        f"{[a['id'] for a in list_algorithms()]}",
        flush=True,
    )

    class BoundHandler(EvacuationHTTPHandler):
        pass

    BoundHandler.service = service
    handler_factory = functools.partial(BoundHandler, directory=str(root))

    httpd = None
    for attempt in range(30):
        try:
            httpd = ReusableThreadingHTTPServer((host, port), handler_factory)
            break
        except OSError as err:
            # A live server answers; a socket still in TIME_WAIT does not.
            live = False
            try:
                with socket.create_connection((host, port), timeout=0.5):
                    live = True
            except OSError:
                live = False
            if live:
                print(f"端口 {port} 正在被另一个服务占用（{err}）。请先结束旧进程，否则页面会连到旧版本。", flush=True)
                raise SystemExit(1)
            if attempt == 0:
                print(f"端口 {port} 刚释放、仍在 TIME_WAIT，等待其冷却后自动重试…", flush=True)
            time.sleep(2)
    if httpd is None:
        print(f"端口 {port} 在两分钟内仍无法绑定，请换一个端口或重启终端。", flush=True)
        raise SystemExit(1)
    with httpd:
        url = f"http://{host}:{port}/visualizer/index.html"
        print(f"Interactive Fire Evacuation Studio running at: {url}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        if open_browser:
            import webbrowser

            threading.Timer(0.6, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")
