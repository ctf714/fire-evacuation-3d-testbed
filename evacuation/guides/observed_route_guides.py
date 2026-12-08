"""Sensor-only guide. Qwen interprets alarm trends, static graph ranks goals."""
from evacuation.guides.floor_guides import distances
from evacuation.guides.sensor_guides import SensorGuides


class ObservedRouteGuides(SensorGuides):
    instruction = (
        "你只看到本楼层同一楼梯监测区的报警等级及上一轮等级。"
        "预测下一轮该区域报警等级是否继续上升。"
        "缺测保持未知。只返回JSON，为每个区域选择UP或STABLE。"
    )

    def __init__(self, config):
        super().__init__(config)
        self.last_levels = {}
        self.cache = {}
        self.calls = 0

    def prepare_map(self, world, exits):
        super().prepare_map(world, exits)
        remaining = distances(world, exits, set(world.edges))
        self.remaining = {
            name: min((remaining[p] for p in ends if p in remaining), default=None)
            for name, (_, ends, _, _) in self.fields.items()
        }

    def predict(self, payload):
        levels = {}
        for dev in payload['devices']:
            for shaft in dev['monitors']:
                levels[shaft] = max(levels.get(shaft, 0), dev['alert_level'])
        floor = payload['floor']
        old = self.last_levels.get(floor, {})
        trends = {}
        source = 'no_change'
        changed = {s: [old[s], n] for s, n in levels.items() if s in old and old[s] != n}
        if changed and self.config.get('forecast_model', True):
            key = (floor, tuple(sorted((s, *v) for s,v in changed.items())))
            if key not in self.cache:
                self.calls += 1
                candidates = {s: [{'target': t} for t in ('UP','STABLE')] for s in changed}
                try:
                    reply = self.model_choices(dict(floor=floor, observations=changed, candidates=candidates))
                    if any(reply.get(s) not in ('UP','STABLE') for s in changed):
                        raise ValueError('Incomplete alarm forecast')
                    self.cache[key] = reply
                except (OSError, ValueError, TypeError, KeyError, IndexError):
                    source = 'forecast_unavailable'
            if key in self.cache:
                trends = self.cache[key]
                source = 'qwen'
        self.last_levels[floor] = levels
        return source, trends

    def advise(self, payload):
        source, trends = self.predict(payload)
        floor = payload['floor']
        output = {'forecast': None}
        for zone, rows in payload['candidates'].items():
            if zone == 'forecast':
                continue
            ranked = []
            for row in rows:
                name = row['target']
                if name == 'AUTO' or self.remaining.get(name) is None:
                    continue
                score = self.score(row, floor, payload, trends)
                ranked.append((score, name))
            output[zone] = min(ranked)[1] if ranked else 'AUTO'
        return dict(floor=floor, source=source, input=payload, trends=trends, output=output)


    def score(self, row, floor, payload, trends):
        name = row['target']
        shaft = name.rsplit('_F', 1)[0]
        risk = self.last_levels[floor].get(shaft, 1)
        return row['distance'] + self.remaining[name] + 10*risk + 10*(trends.get(shaft) == 'UP')


class RelayRouteGuides(ObservedRouteGuides):
    """One-hop delayed alarm relay. Missing shaft reports stay unknown."""

    def floor_packet(self, tick, floor, readings, counters, previous, interval):
        summary, payload = super().floor_packet(tick, floor, readings, counters, previous, interval)
        alarms = {}
        for dev in payload['devices']:
            for shaft in dev['monitors']:
                alarms[shaft] = max(alarms.get(shaft, 0), dev['alert_level'])
        summary['shafts'] = alarms
        return summary, payload

    def score(self, row, floor, payload, trends):
        name = row['target']
        shaft = name.rsplit('_F', 1)[0]
        downstream = payload['neighbor_reports'].get(floor - 1, {}).get('shafts', {})
        level = max(self.last_levels[floor].get(shaft, 1), downstream.get(shaft, 1))
        penalty = (0, 4, 42, 90)[level]
        return row['distance'] + self.remaining[name] + penalty + 10*(trends.get(shaft) == 'UP')


class NearbyGuides(ObservedRouteGuides):
    """Keep nearest stairs unless local evidence supports a modest detour."""

    def score(self, row, floor, payload, trends):
        shaft = row['target'].rsplit('_F', 1)[0]
        level = self.last_levels[floor].get(shaft, 1)
        return row['distance'] + (0, 2, 6, 20)[level] + 4*(trends.get(shaft) == 'UP')


class StaticNearbyGuides(NearbyGuides):
    """Ablation with the same delivery schedule and no alarm cost."""
    def score(self, row, floor, payload, trends):
        return row['distance']
