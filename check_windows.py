import json,zipfile,sys,argparse
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()))
from evacuation.world import load_or_build_world
from evacuation.hazard import HazardField,HazardConfig,FireIgnition
from evacuation.crowd import run_concurrent_crowd_simulation
from evacuation.commander import create_commander
parser=argparse.ArgumentParser()
parser.add_argument('--bundle',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
with zipfile.ZipFile(args.bundle) as z:b=json.loads(z.read(next(n for n in z.namelist() if n.endswith('.json'))))
sc=b['scenario']
w=load_or_build_world(Path('assets/a1'),Path('artifacts/world_3d.json'))
ex=[w.snap_node(tuple(e['position']),max_floor=1) for e in sc['exits']]
asm=[w.snap_node(tuple(e['position']),max_floor=0) for e in sc['assemblyPoints']]
specs=[dict(id=a['id'],start=a['start'],algorithm=a['algorithm']) for a in b['crowd']['custom']['agents']]
h=HazardField(w,[FireIgnition(r['name'],w.snap_node(tuple(r['position']),require_indoor=True),r['startTick'],r['intensity']) for r in sc['fireSources']],HazardConfig(total_ticks=210))
g=create_commander(dict(mode='floor_network_llm',observation='exit_window',strict_model=True))
def reply(p):
    return dict(primary=max(p['latest'],key=lambda k:p['routes'][k]['can_finish_from_upstairs']),near_steps=12)
with patch.object(g,'model_choices',side_effect=reply):
    result=run_concurrent_crowd_simulation(world=w,hazard=h,exits=ex,assembly_points=asm,agent_specs=specs,commander=g,stair_period=2,max_ticks=210,commander_interval=12,local_vision_radius=10)
s=result['summary']; reviews=[e for e in result['commander_events'] if 'input' in e]
for e in reviews:
    packet=e['input']; choice=e['choice']
    assert choice['primary'] in packet['latest'] or not packet['latest']
    assert all(packet['routes'][k]['can_finish_from_upstairs']==0 for k in choice['closed'])
assert reviews and reviews[0]['orders']
out=dict(arrived=s['safe_at_assembly'],incapacitated=s['incapacitated'],unfinished=len(specs)-s['safe_at_assembly']-s['incapacitated'],
    first=reviews[0],reviews=[dict(tick=e['tick'],**e['choice']) for e in reviews])
args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(out['arrived'],out['incapacitated'],out['unfinished'],reviews[0]['choice'],len(reviews[0]['orders']))
