"""Offline acceptance for the exit-window guide.

Two modes:
  python tests/check_windows.py                       # run on the repo's default scenario.json
  python tests/check_windows.py --bundle replay.zip   # replay the starts/fires stored in a bundle
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evacuation.commander import create_commander
from evacuation.crowd import run_concurrent_crowd_simulation, sample_distributed_starts
from evacuation.hazard import FireIgnition, HazardConfig, HazardField
from evacuation.world import load_or_build_world

parser = argparse.ArgumentParser()
parser.add_argument("--bundle", type=Path, help="replay bundle (.zip/.json); omit to use scenario.json")
parser.add_argument("--scenario", type=Path, default=Path("scenario.json"))
parser.add_argument("--out", type=Path, default=Path("tests/check_windows_result.json"))
args = parser.parse_args()

if args.bundle:
    if args.bundle.suffix.lower() == ".zip":
        with zipfile.ZipFile(args.bundle) as z:
            name = next(n for n in z.namelist() if n.endswith(".json"))
            data = json.loads(z.read(name))
    else:
        data = json.loads(args.bundle.read_text(encoding="utf-8"))
    scenario = data["scenario"]
    specs = [dict(id=a["id"], start=a["start"], algorithm=a["algorithm"])
             for a in data["crowd"]["custom"]["agents"]]
else:
    scenario = json.loads(args.scenario.read_text(encoding="utf-8"))
    specs = None

world = load_or_build_world(Path(scenario["world"]), Path("artifacts/world_3d.json"))
exits = [world.snap_node(tuple(e["position"]), max_floor=1) for e in scenario["exits"]]
assembly = [world.snap_node(tuple(e["position"]), max_floor=0) for e in scenario["assemblyPoints"]]
fires = [FireIgnition(r["name"], world.snap_node(tuple(r["position"]), require_indoor=True),
                      r["startTick"], r["intensity"]) for r in scenario["fireSources"]]

if specs is None:
    demo = scenario.get("crowdDemo", {})
    count = int(demo.get("numAgents", 96))
    seed = int(demo.get("seed", 42))
    starts = sample_distributed_starts(world, [f.position for f in fires], count=count, seed=seed)
    specs = [dict(id=f"R{i+1:02d}", start=list(p), algorithm="reward_driven")
             for i, p in enumerate(starts)]

hazard = HazardField(world, fires, HazardConfig(total_ticks=210))
guide = create_commander(dict(mode="floor_network_llm", observation="exit_window", strict_model=True))


def reply(packet):
    return dict(primary=max(packet["latest"], key=lambda k: packet["routes"][k]["can_finish_from_upstairs"]),
                near_steps=12)


with patch.object(guide, "model_choices", side_effect=reply):
    result = run_concurrent_crowd_simulation(
        world=world, hazard=hazard, exits=exits, assembly_points=assembly, agent_specs=specs,
        commander=guide, stair_period=2, max_ticks=210, commander_interval=12, local_vision_radius=10)

summary = result["summary"]
reviews = [e for e in result["commander_events"] if "input" in e]
for event in reviews:
    packet, choice = event["input"], event["choice"]
    assert choice["primary"] in packet["latest"] or not packet["latest"]
    assert all(packet["routes"][k]["can_finish_from_upstairs"] == 0 for k in choice["closed"])
assert reviews and reviews[0]["orders"]

out = dict(arrived=summary["safe_at_assembly"], incapacitated=summary["incapacitated"],
           unfinished=len(specs) - summary["safe_at_assembly"] - summary["incapacitated"],
           capacity_violations=summary.get("capacity_violations"),
           first=reviews[0], reviews=[dict(tick=e["tick"], **e["choice"]) for e in reviews])
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(out["arrived"], out["incapacitated"], out["unfinished"], reviews[0]["choice"], len(reviews[0]["orders"]))
