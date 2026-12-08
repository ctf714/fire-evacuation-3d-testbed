# 算法接入指南（Algorithm Integration Guide）

本测试台将**3D 建筑环境、火烟物理扩散、人群冲突消解、生理伤亡模型（FED）与分解奖励评测**与**寻路决策算法**完全解耦。仓库默认只提供一个参考示例算法 `reward_driven`（奖励函数驱动时空 A*），任何其他算法（启发式搜索、D* Lite、社会力模型、Q-Learning、DQN、PPO、多智能体强化学习等）都可以通过统一口径无侵入接入，并在同一套火场和评测标准下公平对比。

---

## 一、3 步接入你的算法

1. **推荐（避免多人 PR 冲突）**：在 `evacuation/custom/` 目录下新建独立文件（例如 `evacuation/custom/my_algo.py`），系统启动时会自动扫描并导入该目录下所有非下划线开头的 `.py` 文件（旧单文件 [`evacuation/custom_algorithms.py`](evacuation/custom_algorithms.py) 仍保持兼容）。
2. 继承 `EvacuationAlgorithm` 基类，使用 `@register_algorithm` 装饰器注册，并实现 `plan(self, ctx: PlanContext) -> List[Coord]`。
3. 直接重启网页控制台或运行命令行：
   - 网页控制台：`python run_viewer.py` —— 新算法会**自动出现在前端的全局与个体算法下拉菜单中**，支持与 `reward_driven` 在同一火场混跑对比。
   - 命令行评测：`python run_simulation.py --algo <你的algo_id>`

> **提交 PR 规范**：请不要修改 `evacuation/crowd.py`、`evacuation/reward.py`、`scenario.json` 等公共评测物理规则与场景配置，以保证所有接入算法在同一公平口径下对比。

---

## 二、标准接口与传入的环境数据（`PlanContext`）

所有算法必须继承 `evacuation.algorithms.EvacuationAlgorithm`：

```python
class EvacuationAlgorithm(ABC):
    algo_id: str = ""              # 唯一英文标识（如 "dqn_policy"）
    display_name: str = ""         # 前端下拉框显示名称
    description: str = ""          # 简短算法说明
    color: str = "#a855f7"         # 3D 视图中该算法机器人的颜色
    uses_crowd_field: bool = True  # 是否订阅群体时空拥堵预测场
    default_params: dict = {}      # 可选默认超参数

    def plan(self, ctx: PlanContext) -> List[Coord]:
        ...
```

### `ctx: PlanContext` 提供的全部环境数据

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `ctx.agent_id` | `str` | 当前机器人编号（如 `"R01"`） |
| `ctx.start` | `(x, y, z)` | 机器人当前所在的 3D 网格坐标 |
| `ctx.prev_pos` | `Optional[(x, y, z)]` | 上一步坐标（可用于避免原地折返） |
| `ctx.start_tick` | `int` | 当前仿真时间步 `t` |
| `ctx.phase` | `str` | 当前疏散阶段：`"to_exit"`（室内逃往出口）或 `"to_assembly"`（室外前往集合点） |
| `ctx.targets` | `Set[(x, y, z)]` | 当前阶段的目标集合（安全出口集合 / 室外集合区空闲格集合） |
| `ctx.potential_field` | `Dict[Coord, float]` | 到目标集合的**精确测地距离场**（已考虑真实墙体与楼梯） |
| `ctx.fed` | `float` | 个体累计伤亡剂量 `FED ∈ [0, 1]`（`>= 1.0` 即倒地受困；`HP = (1 - fed) * 100%`） |
| `ctx.world` | `EvacuationWorld` | 3D 建筑图：`edges[cell]`（相邻可通行格）、`indoor`/`outdoor`、`floors[cell]`（0=室外, 1–4=楼层）、`is_stair`、`is_door`、`clearance[cell]`（走廊净宽 1–5）、`fuel_load[cell]` |
| `ctx.hazard` | `HazardField` | 3D 动态灾害场：`get_fire(cell, t)`、`get_heat(cell, t)`、`get_smoke(cell, t)`、`get_visibility(cell, t)`、`is_lethal(cell, t)`、`neighborhood_fire_pressure(cell, t)` |
| `ctx.crowd_field` | `Optional[Dict[int, Dict[Coord, int]]]` | 未来各时刻 `t` 每个格子的预测占用人数（单人模式或 `uses_crowd_field=False` 时为 `None`） |
| `ctx.local_crowd_field` | `Optional[Dict[int, Dict[Coord, float]]]` | 未来各时刻 `t` 每个格子 1-hop 邻域的预测人流密度 |
| `ctx.blocked_cells` | `Set[Coord]` | 当前生效的**人工封路 + LLM 引导员广播封锁**不可通行格集合（测地势场 `ctx.potential_field` 已自动绕开这些区域重算） |
| `ctx.broadcasts` | `List[dict]` | 当前已广播的应急指令列表（含 `tick`、`source`、`message`、`closure_ids`、`inferred_fires`） |
| `ctx.local_vision_radius` | `Optional[int]` | 当开启「个体局部盲视野」时为感知半径（如 `10`），`None` 表示全局可见 |
| `ctx.reward_cfg` | `RewardConfig` | 测试台统一奖励权重（详见 [`evacuation/reward.py`](evacuation/reward.py)） |
| `ctx.params` | `dict` | 额外自定义参数 |

> **接入自定义 LLM / 引导员角色**：除个体寻路算法外，还可在 [`evacuation/commander.py`](evacuation/commander.py) 中继承 `EvacuationCommander` 实现自定义引导员，接收 `SensorNetwork` 输出的对齐温度特征向量 `feature_matrix` (`[temp_c, delta_t, smoke, alert_level]`) 与静态拓扑清单，输出推测火点、封锁楼梯列表与全员广播文本。

### 返回值约定
- 返回一个坐标列表 `List[(x, y, z)]`，首元素为 `ctx.start`，相邻两项必须是 `ctx.world.edges[u]` 中的相邻格（或与自身相同表示原地等待 1 步）。
- **既支持全局路径算法，也支持单步/短视界策略**：
  - 全局规划器（如 A* / Dijkstra / D* Lite）可直接返回完整路径 `[start, p1, p2, ..., goal]`；
  - 反应式 / 强化学习策略（如 DQN / PPO / Social Force）只需返回 `[start, next_step]`（长度 2）或未来几步的短轨迹，仿真引擎走完后会在下一拍自动再次调用 `plan(ctx)`。

---

## 三、统一评测标准（公平对比保证）

无论接入何种算法，测试台都会在**同一物理执行层**上执行并打分（见 [`evacuation/reward.py`](evacuation/reward.py) 与 [`evacuation/crowd.py`](evacuation/crowd.py)）：
- **物理约束**：明火 `fire >= 0.78` 致死；窄走廊/门/楼梯单格容量为 1，宽走廊为 2，禁止对向穿模。
- **生理模型（FED）**：每步根据所在格的 `heat` 与 `smoke` 累加伤亡剂量，最终输出剩余血量 `HP%` 与存活率。
- **统一分解奖励**：包含势场推进（`+2.8`）、时间/楼梯代价、非线性热辐射惩罚（`-26·heat^1.5`）、烟雾与窄道烟雾惩罚、近火安全距惩罚、室内拥堵惩罚、折返惩罚，以及到达出口（`+120`）与到达集合点（`+250`）里程碑奖励。

---

## 四、接入代码示例

将任意示例直接复制到 [`evacuation/custom_algorithms.py`](evacuation/custom_algorithms.py) 即可运行。

### 示例 A：静态最短路算法（A* 忽略火烟前瞻，适合作为基线对照）

```python
import heapq
from typing import List
from evacuation.algorithms import EvacuationAlgorithm, PlanContext, register_algorithm
from evacuation.world import Coord


@register_algorithm
class ShortestPathBaseline(EvacuationAlgorithm):
    algo_id = "shortest_path"
    display_name = "最短路基线 (无前瞻)"
    description = "仅避开当前瞬间的明火，忽略未来火烟扩散与拥堵"
    color = "#fb923c"
    uses_crowd_field = False

    def plan(self, ctx: PlanContext) -> List[Coord]:
        if ctx.start in ctx.targets:
            return [ctx.start]
        pq = [(ctx.potential_field.get(ctx.start, 0.0), 0.0, ctx.start)]
        best_g = {ctx.start: 0.0}
        parent = {}
        goal = None
        while pq:
            _, g, u = heapq.heappop(pq)
            if g > best_g.get(u, float("inf")) + 1e-9:
                continue
            if u in ctx.targets:
                goal = u
                break
            for v in ctx.world.edges[u]:
                if ctx.hazard.is_lethal(v, ctx.start_tick):
                    continue
                ng = g + (1.25 if v[1] != u[1] else 1.0)
                if ng < best_g.get(v, float("inf")):
                    best_g[v] = ng
                    parent[v] = u
                    heapq.heappush(pq, (ng + ctx.potential_field.get(v, 999.0), ng, v))
        if goal is None:
            return [ctx.start]
        path, cur = [], goal
        while cur in parent:
            path.append(cur)
            cur = parent[cur]
        path.append(ctx.start)
        path.reverse()
        return path
```

### 示例 B：单步反应式 / 势场梯度策略（无全局搜索）

```python
from typing import List
from evacuation.algorithms import EvacuationAlgorithm, PlanContext, register_algorithm
from evacuation.world import Coord


@register_algorithm
class LocalPotentialAgent(EvacuationAlgorithm):
    algo_id = "local_potential"
    display_name = "局部势场反应式策略"
    description = "仅依赖当前邻域梯度与局部热烟传感器做单步决策"
    color = "#f43f5e"
    uses_crowd_field = True

    def plan(self, ctx: PlanContext) -> List[Coord]:
        cur = ctx.start
        t_next = ctx.start_tick + 1
        c_map = ctx.crowd_field.get(t_next) if ctx.crowd_field else None

        def score(nb: Coord) -> float:
            if ctx.hazard.is_lethal(nb, t_next):
                return 1e9
            d = ctx.potential_field.get(nb, 999.0)
            h = ctx.hazard.get_heat(nb, t_next)
            s = ctx.hazard.get_smoke(nb, t_next)
            c = c_map.get(nb, 0) if (c_map and nb in ctx.world.indoor) else 0
            turn = 3.0 if (ctx.prev_pos is not None and nb == ctx.prev_pos) else 0.0
            return d + 22.0 * h + 9.0 * s + 3.5 * c + turn

        nbs = ctx.world.edges[cur]
        if not nbs:
            return [cur]
        return [cur, min(nbs, key=score)]
```

### 示例 C：强化学习 / 神经网络策略接入模板（DQN / PPO / Q-Table）

```python
from typing import List
from evacuation.algorithms import EvacuationAlgorithm, PlanContext, register_algorithm
from evacuation.world import Coord


@register_algorithm
class RLPolicyAdapter(EvacuationAlgorithm):
    algo_id = "rl_policy"
    display_name = "强化学习策略 (RL 接入模板)"
    description = "将当前局部观测编码为特征向量，调用已训练好的策略网络选择下一步动作"
    color = "#a855f7"
    uses_crowd_field = True

    def __init__(self, params=None):
        super().__init__(params)
        # 在此处加载你的模型权重（仅加载一次，线程安全只读推理）
        # self.model = torch.load("weights/ppo_evac.pt", map_location="cpu").eval()
        self.model = None

    def _featurize_candidate(self, ctx: PlanContext, nb: Coord) -> List[float]:
        t1 = ctx.start_tick + 1
        d_cur = ctx.potential_field.get(ctx.start, 999.0)
        d_nb = ctx.potential_field.get(nb, 999.0)
        crowd = ctx.crowd_field.get(t1, {}).get(nb, 0) if ctx.crowd_field else 0
        return [
            d_cur - d_nb,                          # 朝目标推进量
            ctx.hazard.get_fire(nb, t1),           # 火焰强度
            ctx.hazard.get_heat(nb, t1),           # 热辐射
            ctx.hazard.get_smoke(nb, t1),          # 烟雾浓度
            ctx.hazard.get_visibility(nb, t1),     # 能见度
            float(ctx.world.clearance[nb]) / 5.0,  # 归一化走廊净宽
            float(crowd) / 4.0,                    # 归一化拥堵度
            ctx.fed,                               # 个体累计伤亡剂量
        ]

    def plan(self, ctx: PlanContext) -> List[Coord]:
        t1 = ctx.start_tick + 1
        valid = [nb for nb in ctx.world.edges[ctx.start] if not ctx.hazard.is_lethal(nb, t1)]
        if not valid:
            return [ctx.start]

        # 对每个合法动作打分（替换为你的 self.model(feats) 推理即可）
        best_nb = max(
            valid,
            key=lambda nb: (
                lambda f: 3.0 * f[0] - 25.0 * f[2] - 10.0 * f[3] - 4.0 * f[6]
            )(self._featurize_candidate(ctx, nb)),
        )
        return [ctx.start, best_nb]
```

---

## 五、批量与混跑测试方法

- **同场混跑（网页端）**：在 `run_viewer.py` 页面左侧为不同机器人分别选择不同算法，点击 **🚀 运行仿真并生成 3D 回放**，右侧「各接入算法实测对比」表会自动按算法分组统计安全率、血量 HP、热烟暴露与总回报。
- **命令行评测**：
  ```powershell
  python run_simulation.py --algo my_custom_algo --agents 30
  ```
  结果输出至 `artifacts/benchmark_report.json`。
