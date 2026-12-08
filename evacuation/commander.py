"""LLM Evacuation Commander (Guide Agent) interface and implementations.

Reads structured temperature sensor vectors from ``SensorNetwork``, infers fire
ignition locations, decides which stairwells/zones to close, and broadcasts
emergency evacuation orders to all agents.

Includes:
1. ``EvacuationCommander``: Clean abstract base class for plugging in custom
   commanders / foundation models / multi-agent dispatchers.
2. ``HeuristicTemperatureCommander``: Built-in zero-dependency offline commander
   performing thermal-gradient 3D triangulation and stairwell closure decisions
   (works immediately without an API key).
3. ``OpenAICompatibleLLMCommander``: Real LLM API integration via stdlib
   ``urllib.request`` (compatible with OpenAI, DeepSeek, Qwen/DashScope,
   Gemini OpenAI-compatible endpoints, local Ollama/vLLM, etc.).
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from evacuation.closures import PRESET_BY_ID, PRESET_STAIRWELLS


@dataclass
class CommanderDecision:
    tick: int
    commander_mode: str
    inferred_fires: List[dict] = field(default_factory=list)
    closures: List[dict] = field(default_factory=list)  # [{"target_id": "STAIR_NC", "reason": "..."}]
    broadcast_message: str = ""
    reasoning: str = ""
    vector_payload: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "tick": self.tick,
            "commander_mode": self.commander_mode,
            "inferred_fires": self.inferred_fires,
            "closures": self.closures,
            "broadcast_message": self.broadcast_message,
            "reasoning": self.reasoning,
            "vector_payload": self.vector_payload,
            "latency_ms": round(self.latency_ms, 1),
            "error": self.error,
        }


class EvacuationCommander(ABC):
    """Abstract base interface for an Evacuation Commander / LLM Guide Agent."""

    mode_name: str = "custom"

    @abstractmethod
    def decide(
        self,
        tick: int,
        sensor_payload: dict,
        topology_manifest: List[dict],
        stairwell_manifest: List[dict],
        already_closed_ids: Set[str],
    ) -> Optional[CommanderDecision]:
        """Inspect temperature sensor vector and return fire inference + closure broadcast."""
        raise NotImplementedError


class HeuristicTemperatureCommander(EvacuationCommander):
    """Offline zero-Key reference commander using thermal-gradient triangulation.

    Demonstrates the full Sensor Vector -> Fire Inference -> Stairwell Closure ->
    All-Agent Broadcast loop without requiring external API keys.
    Enforces wing-level egress redundancy (always keeping safe alternate stairs
    open in both North and South wings).
    """

    mode_name = "builtin_thermal"
    NORTH_STAIRS = {"STAIR_NW", "STAIR_NC", "STAIR_NE"}
    SOUTH_STAIRS = {"STAIR_SW", "STAIR_SC", "STAIR_SE"}

    def __init__(self, temp_closure_threshold: float = 110.0, delta_t_threshold: float = 8.0):
        self.temp_closure_threshold = temp_closure_threshold
        self.delta_t_threshold = delta_t_threshold
        self._reported_zones: Set[str] = set()

    def decide(
        self,
        tick: int,
        sensor_payload: dict,
        topology_manifest: List[dict],
        stairwell_manifest: List[dict],
        already_closed_ids: Set[str],
    ) -> Optional[CommanderDecision]:
        t0 = time.perf_counter()
        anomalies = sensor_payload.get("anomalous_sensors_ranked", [])
        if not anomalies:
            return None

        # 1. Cluster hot sensors spatially (within 22 blocks XZ) and triangulate estimated fire centroids
        clusters: List[List[dict]] = []
        for s in anomalies:
            if s["temp_c"] < 40.0 and s["delta_t"] < 2.5:
                continue
            placed = False
            for cl in clusters:
                if any(
                    abs(s["pos"][0] - q["pos"][0]) + abs(s["pos"][2] - q["pos"][2]) <= 22
                    and abs(s["floor"] - q["floor"]) <= 1
                    for q in cl
                ):
                    cl.append(s)
                    placed = True
                    break
            if not placed:
                clusters.append([s])

        inferred_fires: List[dict] = []
        for cl in clusters[:4]:
            wsum = 0.0
            wx = wy = wz = 0.0
            min_fl = min(c["floor"] for c in cl)
            peak_s = max(cl, key=lambda x: (x["temp_c"] - 24.0) * (1.25 if x["floor"] == min_fl else 0.75))
            for s in cl:
                excess = max(1.0, s["temp_c"] - 24.0) + 4.0 * max(0.0, s["delta_t"])
                floor_bias = 1.4 if s["floor"] == min_fl else 0.65
                w = excess * floor_bias
                wsum += w
                wx += s["pos"][0] * w
                wy += s["pos"][1] * w
                wz += s["pos"][2] * w
            est = [round(wx / wsum), round(wy / wsum), round(wz / wsum)]
            conf = min(0.98, round(0.45 + 0.50 * min(1.0, (peak_s["temp_c"] - 24.0) / 180.0), 2))
            inferred_fires.append({
                "floor": peak_s["floor"],
                "zone": peak_s["zone"],
                "estimated_pos": est,
                "confidence": conf,
                "peak_sensor": peak_s["id"],
                "peak_temp_c": peak_s["temp_c"],
                "reason": (
                    f"{peak_s['id']}({peak_s['zone']}) 实测 {peak_s['temp_c']}°C "
                    f"(ΔT={peak_s['delta_t']:+.1f}°C/step, 烟雾={peak_s['smoke']})"
                ),
            })

        # 2. Decide which stairwells should be closed while preserving >= 2 open stairs per wing if possible (>= 1 strict)
        new_closures: List[dict] = []
        sensor_by_id = {s["id"]: s for s in anomalies}

        stair_risks = []
        for st in stairwell_manifest:
            sid = st["id"]
            if sid in already_closed_ids:
                continue
            adj = [sensor_by_id[aid] for aid in st["adjacent_sensors"] if aid in sensor_by_id]
            if not adj:
                continue
            hottest = max(adj, key=lambda x: x["temp_c"] + 8.0 * max(0.0, x["delta_t"]) + 120.0 * x["smoke"])
            if (
                hottest["temp_c"] >= self.temp_closure_threshold
                or hottest["delta_t"] >= self.delta_t_threshold
                or hottest["smoke"] >= 0.42
            ):
                stair_risks.append((hottest["temp_c"] + 120.0 * hottest["smoke"], st, hottest))

        stair_risks.sort(key=lambda x: -x[0])
        planned_closed = set(already_closed_ids)
        for _, st, hottest in stair_risks:
            sid = st["id"]
            # Wing redundancy guard: keep at least 2 open stairs in North Wing and 2 in South Wing
            if sid in self.NORTH_STAIRS and len(self.NORTH_STAIRS - planned_closed) <= 2:
                continue
            if sid in self.SOUTH_STAIRS and len(self.SOUTH_STAIRS - planned_closed) <= 2:
                continue
            planned_closed.add(sid)
            new_closures.append({
                "target_id": sid,
                "reason": f"邻近传感器 {hottest['id']} 温度达 {hottest['temp_c']}°C / 烟雾 {hottest['smoke']}，存在高温浓烟风险",
            })

        # Avoid repetitive spam broadcasts when no new closures AND no newly discovered fire zones
        new_fire_zones = {f["zone"] for f in inferred_fires} - self._reported_zones
        if not new_closures and not new_fire_zones:
            return None
        self._reported_zones.update(f["zone"] for f in inferred_fires)

        if new_closures:
            closed_names = "、".join(PRESET_BY_ID[c["target_id"]]["name"] for c in new_closures if c["target_id"] in PRESET_BY_ID)
            fire_zones = "、".join(f"{f['zone']}({f['estimated_pos'][0]},{f['estimated_pos'][1]},{f['estimated_pos'][2]})" for f in inferred_fires[:2])
            open_stairs = [
                p["name"] for p in PRESET_STAIRWELLS
                if p["id"] not in already_closed_ids and p["id"] not in {c["target_id"] for c in new_closures}
            ]
            alt_text = "、".join(open_stairs[:3])
            msg = (
                f"【引导员紧急广播】温度传感器推测 {fire_zones} 发生大火！"
                f"现立即封闭 {closed_names}（不可通行），请全楼人员改走 {alt_text} 迅速撤离至室外集合点！"
            )
            reasoning = (
                f"基于 {len(anomalies)} 个异常升温传感器进行温度梯度加权质心定位，"
                f"推测 {len(inferred_fires)} 处着火区域，并封锁受高温烟雾威胁的 {len(new_closures)} 处楼梯间。"
            )
        else:
            fire_zones = "、".join(f"{f['zone']}({f['peak_temp_c']}°C)" for f in inferred_fires[:2])
            msg = f"【引导员火情预警】传感器检测到 {fire_zones} 持续升温，请保持警戒并远离高温通道。"
            reasoning = f"监测到 {len(inferred_fires)} 处升温区，当前已封锁高危楼梯，持续跟踪温度趋势。"

        return CommanderDecision(
            tick=tick,
            commander_mode=self.mode_name,
            inferred_fires=inferred_fires,
            closures=new_closures,
            broadcast_message=msg,
            reasoning=reasoning,
            vector_payload=sensor_payload,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


def _extract_json_block(text: str) -> dict:
    """Robustly parse JSON object from an LLM response (handles ```json fences)."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{[\s\S]*\})", cleaned)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned)


class OpenAICompatibleLLMCommander(EvacuationCommander):
    """Real LLM Evacuation Commander via OpenAI-compatible Chat Completions API.

    Works with OpenAI, DeepSeek, Qwen (DashScope), Gemini OpenAI-compatible
    endpoints, vLLM, and local Ollama using Python stdlib ``urllib`` only.
    Falls back cleanly to ``HeuristicTemperatureCommander`` on network/parse error
    so simulations never crash mid-run.
    """

    mode_name = "llm_api"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_sec: float = 25.0,
        fallback_on_error: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_sec = timeout_sec
        self.fallback = HeuristicTemperatureCommander() if fallback_on_error else None

    def _build_system_prompt(self, topology_manifest: List[dict], stairwell_manifest: List[dict]) -> str:
        return (
            "你是一栋4层教学楼的火灾应急疏散大语言模型引导员（Commander）。\n"
            "你的任务是根据楼内温度传感器传来的实时特征向量，判断着火点位置、决定需要封闭哪些危险楼梯间，并向全楼所有疏散个体发送简明清晰的中文紧急广播。\n\n"
            "【传感器静态拓扑清单】\n"
            f"{json.dumps(topology_manifest, ensure_ascii=False)}\n\n"
            "【可封锁楼梯间清单（只能从这些 target_id 中选择封锁，且至少保留 2 条楼梯间可供逃生）】\n"
            f"{json.dumps(stairwell_manifest, ensure_ascii=False)}\n\n"
            "【推理要点】\n"
            "1. 基准室温约 24°C；高温与热烟会沿楼梯间向上浮升，因此若多层传感器同时升温，真实着火点通常位于升温最剧烈的较低楼层。\n"
            "2. 结合 feature_matrix 中每行 [temp_c, delta_t, smoke, alert_level] 与对应传感器坐标，推测着火点坐标 estimated_pos。\n"
            "3. 当某楼梯间邻近传感器温度 >= 52°C 或温升 >= 3.5°C/step 或烟雾 >= 0.25 时，应立即封锁该楼梯间并引导人群改走其他安全楼梯。\n\n"
            "【严格输出要求】仅返回一个合法 JSON 对象，不要包含额外解释文本：\n"
            '{\n'
            '  "inferred_fires": [{"floor": 1, "zone": "区域名", "estimated_pos": [x, y, z], "confidence": 0.9, "reason": "依据"}],\n'
            '  "closures": [{"target_id": "STAIR_NC", "reason": "封路原因"}],\n'
            '  "broadcast_message": "【引导员紧急广播】...",\n'
            '  "reasoning": "简要分析温度梯度与封路依据"\n'
            '}'
        )

    def decide(
        self,
        tick: int,
        sensor_payload: dict,
        topology_manifest: List[dict],
        stairwell_manifest: List[dict],
        already_closed_ids: Set[str],
    ) -> Optional[CommanderDecision]:
        # Skip calling external LLM if every single sensor is still completely normal ambient
        if not sensor_payload.get("anomalous_sensors_ranked"):
            return None

        t0 = time.perf_counter()
        endpoint = self.base_url
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"

        user_content = json.dumps(
            {
                "tick": tick,
                "already_closed_stairwells": sorted(already_closed_ids),
                "sensor_vector_observation": sensor_payload,
            },
            ensure_ascii=False,
        )

        req_body = {
            "model": self.model,
            "temperature": 0.15,
            "messages": [
                {"role": "system", "content": self._build_system_prompt(topology_manifest, stairwell_manifest)},
                {"role": "user", "content": user_content},
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key or 'ollama'}",
        }

        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(req_body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
            content = raw_resp["choices"][0]["message"]["content"]
            parsed = _extract_json_block(content)

            # Validate closures against known preset IDs and keep >= 2 stairwells open
            max_closable = max(0, len(PRESET_STAIRWELLS) - 2)
            valid_closures = []
            for cl in parsed.get("closures", []):
                tid = str(cl.get("target_id", "")).strip()
                if tid in PRESET_BY_ID and tid not in already_closed_ids:
                    if len(already_closed_ids) + len(valid_closures) < max_closable:
                        valid_closures.append({"target_id": tid, "reason": str(cl.get("reason", "LLM引导员判定高危封锁"))})

            return CommanderDecision(
                tick=tick,
                commander_mode=f"llm_api ({self.model})",
                inferred_fires=parsed.get("inferred_fires", []),
                closures=valid_closures,
                broadcast_message=str(parsed.get("broadcast_message", "")),
                reasoning=str(parsed.get("reasoning", "")),
                vector_payload=sensor_payload,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:
            err_msg = f"LLM API 调用失败 ({exc})，已自动降级至离线温度推理引导员"
            if self.fallback is not None:
                fb = self.fallback.decide(tick, sensor_payload, topology_manifest, stairwell_manifest, already_closed_ids)
                if fb is not None:
                    fb.commander_mode = f"llm_fallback ({self.model})"
                    fb.error = err_msg
                    fb.latency_ms = (time.perf_counter() - t0) * 1000.0
                    return fb
            return CommanderDecision(
                tick=tick,
                commander_mode=f"llm_error ({self.model})",
                vector_payload=sensor_payload,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=err_msg,
            )


def create_commander(config: Optional[dict]) -> Optional[EvacuationCommander]:
    """Factory creating the requested commander from frontend/CLI config."""
    if not config:
        return None
    mode = str(config.get("mode", "off")).lower()
    if mode in ("off", "none", "disabled", ""):
        return None
    if mode == "floor_static_nearest":
        from evacuation.guides.observed_route_guides import StaticNearbyGuides
        return StaticNearbyGuides(dict(config, forecast_model=False))
    if mode == "floor_network_llm":
        if config.get('observation') == 'exit_window':
            from evacuation.guides.exit_window_guides import ExitWindowGuides
            return ExitWindowGuides(config)
        if config.get('observation') == 'oracle':
            from evacuation.guides.oracle_guides import OracleGuides
            return OracleGuides(config)
        from evacuation.guides.network_guides import NetworkGuides
        return NetworkGuides(config)
    if mode == "llm_api":
        base_url = str(config.get("baseUrl") or "").strip()
        model = str(config.get("model") or "").strip()
        api_key = str(config.get("apiKey") or "").strip()
        if not base_url or not model:
            # Gracefully use offline thermal commander if credentials are incomplete
            return HeuristicTemperatureCommander()
        return OpenAICompatibleLLMCommander(base_url=base_url, api_key=api_key, model=model)
    return HeuristicTemperatureCommander(
        temp_closure_threshold=float(config.get("tempThreshold", 110.0)),
        delta_t_threshold=float(config.get("deltaTThreshold", 8.0)),
    )
