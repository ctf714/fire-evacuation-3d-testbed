"""出口决策器（3D 测试台内置副本）：规则和大模型共用同一个协议。

本文件是 ped 项目 ``decision.py`` 的包内副本，避免 3D 测试台运行时从仓库
上级目录动态加载外部代码；两份文件如需同步，请手动更新。

仿真主循环只依赖两件事：
    decider.propose(obs, options) -> (出口名, 收益)
    decider.propose_batch(list[obs], options) -> list[(出口名, 收益)]

obs 是一个纯字典，不依赖 JuPedSim 的任何对象：
    {
      "agent_id": 7,
      "time": 8.0,
      "position": (12.3, 4.5),
      "distances": {"A": 8.2, "B": 5.1},
      "queues": {"A": 2, "B": 9},
      "current": "B",
      "initial": "B",
      "switches": 0,
      "closed": ["A"],
      "options": ["B"],
      "scene": "20 米 × 12 米的单层房间，右墙有两个出口"
    }

收益是“换到这个出口能省多少代价”，规则用它和阈值比较；大模型直接给出选择，
收益记为无穷大，表示只要不违反行为约束就照办。
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class Decider:
    name = "base"
    margin = 1.0

    def propose(self, obs: dict, options: list[str]) -> tuple[str, float]:
        raise NotImplementedError

    def propose_batch(self, observations: list[dict], options: list[str]):
        return [self.propose(obs, options) for obs in observations]


class RuleDecider(Decider):
    """把原来的 COST 字典包成决策器。"""

    def __init__(self, name: str, cost, margin: float):
        self.name = name
        self.cost = cost
        self.margin = margin

    def propose(self, obs, options):
        d, q = obs["distances"], obs["queues"]
        best = min(options, key=lambda e: self.cost(e, d, q))
        current = obs["current"]
        if current not in options:
            return best, float("inf")
        return best, self.cost(current, d, q) - self.cost(best, d, q)


SYSTEM_PROMPT = (
    "你在参与一个行人疏散仿真，扮演其中一个行人。"
    "根据到出口的距离、出口前的排队人数、已经关闭的出口，选择一个出口。"
    "如果当前出口仍然可用、且没有明显更好，就保持当前出口，不要无谓地换。"
)


def _short_reason(obs: dict, choice: str) -> str:
    """模型没给理由时，用观测拼一句一样的短话。"""
    d, q = obs["distances"], obs["queues"]
    if choice == obs["current"]:
        return f"{choice} 口 {d[choice]:.0f} 米、{q[choice]} 人，不换"
    if not obs["options"] or choice not in obs["options"]:
        return f"只能走 {choice}"
    return f"{obs['current']} 口排 {q[obs['current']]} 人，{choice} 只 {d[choice]:.0f} 米"


class LLMDecider(Decider):
    """OpenAI 兼容的 chat/completions 接口，任何厂商都能接。"""

    name = "llm"
    margin = 0.0

    def __init__(self, api_key: str, base_url: str, model: str, *,
                 timeout: float = 15.0, budget: int = 500, workers: int = 8,
                 explain: bool = False, instruction: str = "",
                 fallback: Decider | None = None):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.budget = budget
        self.workers = workers
        self.explain = explain
        self.instruction = instruction.strip()
        self.notes: dict[int, str] = {}
        self.fallback = fallback or RuleDecider(
            "nearest", lambda e, d, q: d[e], 1.0)
        self.cache: dict[tuple, tuple[str, float, str]] = {}
        self.calls = 0
        self.errors = 0
        self.log: list[dict] = []
        self._lock = threading.Lock()

    def propose_batch(self, observations, options):
        if not observations:
            return []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(lambda o: self.propose(o, options), observations))

    def propose(self, obs, options):
        key = self._key(obs, options)
        with self._lock:
            if key in self.cache:
                choice, gain, why = self.cache[key]
                self.notes[obs["agent_id"]] = why
                self.log.append({"agent_id": obs["agent_id"], "choice": choice,
                                 "latency_s": 0.0, "cached": 1, "error": ""})
                return choice, gain
            if self.calls >= self.budget:
                choice, gain = self.fallback.propose(obs, options)
                self.notes[obs["agent_id"]] = _short_reason(obs, choice)
                self.log.append({"agent_id": obs["agent_id"], "choice": choice,
                                 "latency_s": 0.0, "cached": 0, "error": "budget"})
                return choice, gain
            self.calls += 1

        started = time.time()
        error = ""
        choice, why = "", ""
        try:
            choice, why = self._ask(obs, options)
        except Exception as exc:  # 网络、配额、解析失败都退回规则
            error = f"{type(exc).__name__}: {exc}"[:200]
        latency = time.time() - started

        if choice not in options:
            choice, gain = self.fallback.propose(obs, options)
            if not error:
                error = "invalid_choice"
        else:
            gain = float("inf")
        if not why:
            why = _short_reason(obs, choice)

        with self._lock:
            if not error:
                self.cache[key] = (choice, gain, why)
            if error:
                self.errors += 1
            self.notes[obs["agent_id"]] = why
            self.log.append({"agent_id": obs["agent_id"], "choice": choice,
                             "latency_s": round(latency, 3), "cached": 0, "error": error})
        return choice, gain

    def _key(self, obs, options):
        return (
            tuple(options),
            tuple(round(obs["distances"][e], 0) for e in options),
            tuple(obs["queues"][e] for e in options),
            obs["current"],
            tuple(obs["closed"]),
            obs["switches"],
        )

    def _ask(self, obs, options) -> str:
        system = SYSTEM_PROMPT
        if self.instruction:
            system += f"\n另外：{self.instruction}"
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 80 if self.explain else 20,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": self._user_prompt(obs, options)},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
        return self._parse(text, options)

    def _user_prompt(self, obs, options):
        d, q = obs["distances"], obs["queues"]
        lines = [
            f"场景：{obs['scene']}。",
            f"你的位置：({obs['position'][0]:.1f}, {obs['position'][1]:.1f}) 米。",
            f"当前时间：{obs['time']:.1f} 秒。",
            "可选出口：" + "、".join(options) + "。",
            "到各出口的步行测地距离："
            + "，".join(f"{e} {d[e]:.1f} 米" for e in options) + "。",
            "各出口 4 米内的排队人数："
            + "，".join(f"{e} {q[e]} 人" for e in options) + "。",
            f"你当前的目标出口：{obs['current']}；已经改派过 {obs['switches']} 次。",
        ]
        if obs["closed"]:
            lines.append("已关闭、不能走的出口：" + "、".join(obs["closed"]) + "。")
        if self.explain:
            lines.append('请只回答一行 JSON：{"exit": "出口名", "why": "不超过20字的理由"}')
        else:
            lines.append('只输出一行 JSON：{"exit": "出口名"}')
        return "\n".join(lines)

    @staticmethod
    def _parse(text: str, options) -> tuple[str, str]:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                data = json.loads(match.group(0))
                value = data.get("exit")
                why = str(data.get("why", "")).strip()[:40]
                if isinstance(value, str):
                    return value.strip().upper(), why
            except json.JSONDecodeError:
                pass
        for name in options:
            if name in text.upper():
                return name, ""
        return "", ""

    def dump_log(self, path) -> None:
        import csv

        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["agent_id", "choice", "latency_s",
                                                    "cached", "error"])
            writer.writeheader()
            writer.writerows(self.log)


def from_env(rule: str, cost, margin: float, api_key: str, base_url: str,
             model: str, **kwargs):
    if not api_key:
        raise SystemExit(
            "没有找到 API key。请先设置环境变量，例如：\n"
            "  export LLM_API_KEY=sk-xxxx\n"
            "  export LLM_BASE_URL=https://api.deepseek.com/v1\n"
            "  export LLM_MODEL=deepseek-chat\n"
            "然后重跑，或者用 --decider rule 继续用规则。"
        )
    fallback = kwargs.pop("fallback", None) or RuleDecider(rule, cost, margin)
    return LLMDecider(api_key, base_url, model, fallback=fallback, **kwargs)
