# LLM 出口选择算法（规则 / 规则+排队 / LLM）

本插件把疏散决策分成两层：

- **出口级决策**：选哪个出口（规则或大模型）；
- **步级走位**：选定出口后，仍由本仓库的 `RewardDrivenPlanner` 在测地势场上避火、避烟、避拥堵。

大模型不控制每一步，只在「去出口」阶段输出一个出口名，因此调用成本可控，硬约束（墙、火、封路）也仍然由规划器保证。

插件位置（`evacuation/custom/` 下的独立文件，启动时自动发现，不需要改 `custom_algorithms.py`）：

- `evacuation/custom/exit_choice.py`：三个算法本体；
- `evacuation/custom/exit_choice_decider.py`：包内决策器（`RuleDecider` / `LLMDecider` 的副本），不再从仓库上级目录动态加载外部 `decision.py`。

| 算法 ID | 显示名 | 行为 |
| --- | --- | --- |
| `rule_exit_choice` | 规则出口选择（最近出口） | 只按测地距离选最近出口，作为基线 |
| `rule_exit_choice_queue` | 规则出口选择（距离 + 排队惩罚） | 距离 + `queue_weight × 排队人数`（默认 2 米/人） |
| `llm_exit_choice` | LLM 出口选择（大模型 + 奖励风格） | 调 OpenAI 兼容接口，综合距离、出口排队、已关闭出口选出口，并可附带行为风格调整后续寻路权重；无 Key 或调用失败自动退回最近出口 |

## 快速开始

1. 安装依赖并启动（在仓库根目录）：

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   python run_viewer.py
   ```

   浏览器打开终端里打印的地址（默认 `http://127.0.0.1:8765/visualizer/index.html`）。

2. 配置大模型（任选一种）：

   - 在网页左侧「出口决策 LLM」输入框填 Base URL / API Key / Model，点运行时随请求发送，只驻留进程内存；
   - 或者在启动前 export 环境变量（也可以写进你自己的 `llm_env.sh` 后手动 `source`）：

     ```bash
     export LLM_API_KEY=sk-...
     export LLM_BASE_URL=https://api.deepseek.com/v1
     export LLM_MODEL=deepseek-chat
     ```

   没有 Key 也能跑：`llm_exit_choice` 会打印一次提示并退回最近出口规则，仿真不会中断。

3. 在网页左侧算法下拉框里选择 `llm_exit_choice`（可以全局选，也可以逐个体混选）。命令行：

   ```bash
   python run_simulation.py --algo llm_exit_choice --agents 6 --commander off
   ```

## LLM 的观测与输出

每个智能体第一次决策、出口失效、以及每隔 `decision_interval` 个 tick（还没改派过时）会拿到一份纯字典观测：当前位置与楼层、到各候选出口的步行测地距离、出口前 4 米内的排队估计（未来 4 个 tick 平均）、各出口路线上的烟/热/火峰值、当前目标出口、已改派次数、已关闭出口、候选出口列表。

模型需要返回一行 JSON：

```json
{"exit": "E2", "style": "cautious", "why": "北侧烟大"}
```

`style` 可以省略，省略时按 `balanced` 处理。解析失败、返回了不在候选里的出口、网络超时或预算用完，都会退回最近出口规则。

相同观测（出口集合、距离、排队、当前出口、关闭列表、改派次数、风格、火烟）会命中缓存，不会重复请求。

### t=0 的两次预规划

`crowd.py` 在 t=0 会对人群感知算法预规划两轮：第 1 轮没有 `crowd_field`，第 2 轮才带上开局人群占位。本插件把「首次有效选口」与「主动改派次数」分开记录：

- t=0 第 1 轮只做临时选口，不消耗 `max_switches`；
- 第 2 轮如果拿到 `crowd_field`，允许用带排队信息的观测重做首次选择，仍不计为改派；
- 同一次仿真里，LLM 选了一个非最近出口也不会再被误扣改派次数。

### LLM 调用预算

共享 `LLMDecider` 在每次 `/api/simulate` 开始时重建，缓存与 `EVAC_LLM_BUDGET`（默认 600 次）按次仿真重置，不需要重启网页后端。

## 行为风格

`style` 是离散值，映射成传给 `RewardDrivenPlanner` 的 `RewardConfig` 权重增量：

| 风格 | 含义 | 调整的权重 |
| --- | --- | --- |
| `balanced` | 默认均衡 | 无 |
| `fastest` | 赶时间、少绕路 | `step_time_cost: -1.6`（默认 -1.0） |
| `cautious` | 远离火烟 | `heat_weight: -40`、`smoke_weight: -16`、`fire_margin_weight: -24`、`low_clearance_smoke_weight: -4.5` |
| `avoid_crowd` | 避开拥堵 | `crowd_cell_weight: -11`、`crowd_local_weight: -4`（默认 -5.5 / -1.8） |

几个约束：

- 风格只在**第一次决策**或**真正换出口**时更新，平时保持，避免来回抖动；
- 调整只作用于规划器；`crowd.py` 里用于评分和审计的 `RewardConfig` 不变，不会出现「自己给自己打分」；
- 风格变化会打印到终端，例如 `[exit-choice] agent R01 行为风格=cautious（t=0）`；
- 每次风格决策由接入层在仿真结束后写入 bundle 的 `crowd.custom.agents[].style_history`，格式为 `[tick, style, exit, "initial"|"exit_change"]`；同时附 `exit_choice = {initial_exit, current_exit, switches, initial_style, current_style}`。核心 `crowd.py` 不包含任何出口选择专用字段。

## 参数与消融

三个算法共用的 `default_params`：

```python
{
    "decision_interval": 24,   # 每隔多少 tick 允许重新考虑出口
    "max_switches": 1,         # 每个体最多主动改派几次
    "commit_radius": 5.0,      # 离当前出口 5 米内不再改派
    "queue_radius": 4.0,       # 统计出口排队的人数半径（米）
    "horizon": 140,            # 平台寻路的前瞻步数
    "max_expansions": 12000,   # 平台寻路的最大扩展节点
}
```

`rule_exit_choice_queue` 额外有 `queue_weight`（默认 2.0）。`llm_exit_choice` 额外支持 `tune_reward`（默认 `true`）。做「只让 LLM 选出口、不让它调权重」的消融时：

- 启动前设 `EVAC_LLM_TUNE_REWARD=0`；或
- 传个体参数 `{"tune_reward": false}`。

关闭后提示词里不会出现风格选项，`style` 字段也会被忽略。

其他环境变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` / `EVAC_LLM_API_KEY` | 无 | API Key；没有则退回规则 |
| `LLM_BASE_URL` / `EVAC_LLM_BASE_URL` | `https://api.deepseek.com/v1` | OpenAI 兼容接口地址 |
| `LLM_MODEL` / `EVAC_LLM_MODEL` | `deepseek-chat` | 模型名 |
| `EVAC_LLM_BUDGET` | `600` | 每次仿真最多调用次数 |
| `EVAC_LLM_TIMEOUT` | `12` | 单次请求超时（秒） |
| `EVAC_LLM_TUNE_REWARD` | `1` | 设为 `0` 关闭风格调参 |

## 设计细节

- 决策器已收拢为 `evacuation/custom/exit_choice_decider.py`，通过正常包导入使用；不再搜索仓库上级目录，避免误加载同名外部文件。该文件是 `ped/decision.py` 的包内副本，两份如需同步请手动更新。
- 测试台在「踩到任意出口格或任意室外格」时就判定疏散完成。如果 LLM 选了远处出口、但最短路先经过近处出口或庭院，实际会从近处出去。适配器用 `_directly_reachable()` 过滤候选，保证「选的出口 = 实际走的出口」。
- 当前出口被火吞没或被封路切断时强制改选，强制改选不计入 `max_switches`；平时每个体最多主动改派 `max_switches` 次，离出口 `commit_radius` 米内不再改派。
- 所有个体共用一个 `LLMDecider`，线程安全；预算、缓存、失败回退都在决策层内部完成。

## 验证记录

以下只验证接入链路与机制，不是真实模型的效果结论：

- 不配置 Key 时，4 个 `llm_exit_choice` 智能体全部安全到达集合点，实际走最近出口规则；
- 用本地假 OpenAI 接口固定返回四种风格，四种风格都能改变规划器权重并跑完仿真，4/4 安全；
- 20 个智能体、假接口固定 `cautious`，20/20 安全到达集合点；
- `EVAC_LLM_TUNE_REWARD=0` 时提示词不含风格选项，结果与 `balanced` 一致；
- `rule_exit_choice`、`rule_exit_choice_queue` 与 `llm_exit_choice` 混跑时，`by_algorithm` 分组统计正常。

真实效果需要用你自己的 API Key 跑；建议同时看 `survival_rate`、`mean_exit_tick`、`mean_assembly_tick`、`mean_cum_heat` / `mean_cum_smoke`、`exit_usage`，不要只看 `mean_reward`。
