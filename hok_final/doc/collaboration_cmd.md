# 协作指令介绍

用户模型通过四维列表向官方模型发送协作指令：

```python
[action_type, runtime_id, pos_x, pos_z]
```

官方模型不会主动参战：无有效指令时会向己方泉水移动；收到有效指令后根据当前局势判断是否响应；指令结束或被中断后重新向己方泉水移动。

## 动作格式

| 索引 | 字段 | 说明 |
| - | - | - |
| `0` | `action_type` | 动作类型，取值为 `0`、`1`、`2`、`3` |
| `1` | `runtime_id` | `SetTarget` 的目标单位 `runtime_id`，其他动作不使用 |
| `2` | `pos_x` | `SetTargetPos` 的地图 X 坐标，其他动作不使用 |
| `3` | `pos_z` | `SetTargetPos` 的地图 Z 坐标，其他动作不使用 |

| `action_type` | 动作 | 说明 | 有效参数 |
| - | - | - | - |
| `0` | `None` | 不发送协作指令 | 无 |
| `1` | `SetTarget` | 攻击或移动到指定目标 | `runtime_id` |
| `2` | `SetTargetPos` | 移动到指定地图位置 | `pos_x`、`pos_z` |
| `3` | `Interrupt` | 立即取消当前协作指令 | 无 |

未被当前动作使用的参数填 `0`：

```python
[0, 0, 0, 0]                  # None
[1, target_runtime_id, 0, 0]  # SetTarget
[2, 0, pos_x, pos_z]          # SetTargetPos
[3, 0, 0, 0]                  # Interrupt
```

`SetTarget` 的 `runtime_id` 必须对应有效敌方单位，包括敌方英雄、野怪、小兵和防御塔。环境协议支持 `Interrupt`，但当前训练策略永久屏蔽该动作。

## 网络动作空间

模型不直接输出环境使用的四维指令，而是输出三个分类动作：

```python
[command_type, target_index, position_index]
```

| 分支 | 维度 | 取值 |
| - | ---: | - |
| `command_type` | `4` | `None / SetTarget / SetTargetPos / Interrupt`，当前禁用 Interrupt |
| `target_index` | `35` | 动态目标槽位索引 |
| `position_index` | `28` | 动态英雄、塔、野怪出生点和兵线前排位置 |
| 合计 logits | `67` | `4 + 35 + 28` |

目标槽位中最多有 `25` 个实际可攻击目标；位置槽位中最多有 `27` 个合法位置，因为三个我方英雄槽位中的 AI 自身位置固定屏蔽。决策帧最多对应 `1` 个 None、`25` 个 SetTarget 和 `27` 个 SetTargetPos，共 `53` 个语义动作。

三个分支采用条件动作结构，不是 `4 * 35 * 28` 的笛卡尔积：

- `None` 和 `Interrupt` 只使用 `command_type`。
- `SetTarget` 使用 `command_type + target_index`。
- `SetTargetPos` 使用 `command_type + position_index`。

样本中的分支训练权重为：

```python
sub_action = [
    int(decision_frame),
    int(decision_frame and command_type == 1),
    int(decision_frame and command_type == 2),
]
```

未被当前命令使用的分支仍会产生动作和概率，用于保持固定样本结构，但其 PPO policy loss 和 entropy loss 会被 `sub_action` 屏蔽。

### 协作上下文

协作头额外接收 5 维状态：

```python
[
    ai_is_132,
    ai_is_141,
    ai_is_193,
    can_issue_command,
    has_active_command,
]
```

前三维是官方 AI 英雄槽位 one-hot。后两维分别表示当前是否可以发送新指令、是否存在尚未结束的指令。

## Legal Action

协作动作的 `legal_action` 由三个 mask 组成：

```python
legal_action = [
    type_legal_action,      # shape=(4,)
    target_legal_action,    # shape=(35,)
    position_legal_action,  # shape=(28,)
]
```

写入训练样本时按以上顺序展平为 `67` 维。每个 mask 中 `1` 表示合法，`0` 表示非法。非法动作在 softmax 前被屏蔽，不会被训练采样或验证 argmax 选中。

推理阶段每个分支独立执行 masked softmax：

```python
masked_logits = logits - 1e20 * (1 - legal_action)
probability = (exp(masked_logits - max(masked_logits)) + 1e-5) * legal_action
probability = probability / probability.sum()
```

训练使用采样时保存的相同 legal mask 和旧策略概率计算 PPO ratio；entropy 也只统计 legal mask 为 `1` 的动作。

### Command Type Mask

```python
type_legal_action = [
    1,
    decision_frame and has_target,
    decision_frame,
    0,
]
```

对应关系：

| 索引 | 动作 | 合法条件 |
| ---: | - | - |
| `0` | `None` | 始终合法 |
| `1` | `SetTarget` | 当前是宏动作决策帧且至少存在一个合法目标 |
| `2` | `SetTargetPos` | 当前是宏动作决策帧 |
| `3` | `Interrupt` | 当前版本永久为非法 |

当前实现使用本地状态记录指令时间（默认 `COLLABORATION_COMMAND_COOLDOWN = 150`，`COLLABORATION_COMMAND_DURATION = 450`）：

```python
can_issue = frame_no >= collaboration_last_frame + Config.COLLABORATION_COMMAND_COOLDOWN
has_active_command = frame_no < collaboration_active_until
decision_frame = ai_alive and can_issue and not has_active_command
```

每次宏动作决策帧更新 `collaboration_last_frame`，实际发出 `SetTarget` 或 `SetTargetPos` 后记录活动窗口：

```python
if decision_frame:
    collaboration_last_frame = frame_no
if coll_action[0] in [1, 2]:
    collaboration_active_until = frame_no + Config.COLLABORATION_COMMAND_DURATION
```

每次宏动作决策都会更新 `collaboration_last_frame`，包括选择 `None`。活动指令和等待间隔期间只允许输出 `None`，并将三个 policy `sub_action` 权重全部设为 `0`；collaboration value 仍然继续训练。

### Target Mask

目标头固定为 35 个槽位，顺序必须与模型中的目标 embedding 完全一致：

| `target_index` | 数量 | 目标 |
| - | ---: | - |
| `0` | `1` | `None` 占位目标 |
| `1-3` | `3` | 三名敌方英雄，按 `132 / 141 / 193` 固定顺序 |
| `4-23` | `20` | 野怪目标 embedding |
| `24-33` | `10` | 敌方小兵，按 `runtime_id` 升序，缺少部分补零 |
| `34` | `1` | 距离官方 AI 最近的存活敌方防御塔或水晶 |

野怪槽位沿用模型的 20 槽顺序：

| 野怪局部槽位 | 全局 `target_index` | 内容 |
| ---: | ---: | - |
| `0 / 1` | `4 / 5` | 我方/敌方猩红石像 `49` |
| `2 / 3` | `6 / 7` | 我方/敌方大魔种先锋 `30` |
| `4 / 5` | `8 / 9` | 我方/敌方小魔种先锋 `31` |
| `6 / 7` | `10 / 11` | 我方/敌方大魔种弓手 `32`，同侧两个实体合并 |
| `8 / 9` | `12 / 13` | 我方/敌方小魔种弓手 `33`，同侧两个实体合并 |
| `10 / 11` | `14 / 15` | 我方/敌方大白尾鹿 `42` |
| `12 / 13` | `16 / 17` | 我方/敌方小白尾鹿 `43` |
| `14 / 15` | `18 / 19` | 我方/敌方大暗夜狼 `44` |
| `16 / 17` | `20 / 21` | 我方/敌方小暗夜狼 `45` |
| `18` | `22` | 中立宝物盗贼 `59` |
| `19` | `23` | 中立暴君 `122` |

我方野怪槽位保留是为了与现有实体 embedding 对齐，但其 `runtime_id` 固定为 `0`，不会成为合法协作目标。多个实体合并到一个野怪槽位时，动作解码选择距离官方 AI 最近的存活实体。

目标 mask 的构造规则：

```python
target_legal_action[i] = int(target_runtime_ids[i] != 0)
```

- 存活且可攻击的动态目标为 `1`。
- 死亡、未生成、缺失、我方野怪和补齐槽位为 `0`。
- 存在有效目标时，`target_index=0` 的 `None` 槽位为 `0`。
- 不存在任何有效目标时，仅 `target_index=0` 为 `1`，同时 `SetTarget` 在 type mask 中为非法。

`target_index` 最终通过同一帧保存的 `target_runtime_ids` 映射为环境需要的 `runtime_id`：

```python
[1, target_runtime_ids[target_index], 0, 0]
```

解码后还会使用当前 `hero_states` 和 `npc_states` 再检查一次目标阵营与单位类型。目标失效时，整条协作指令退化为 `[0, 0, 0, 0]`。

### Position Mask

位置头使用 28 个具有明确语义的候选槽位：

| `position_index` | 数量 | 位置 | 合法条件 |
| - | ---: | - | - |
| `0-2` | `3` | 三名我方英雄的当前位置 | 英雄存活且不是官方 AI 自身 |
| `3-5` | `3` | 三名敌方英雄的当前位置 | 英雄存活且当前可见 |
| `6-8` | `3` | 我方一塔、二塔和水晶 | 建筑存活 |
| `9-11` | `3` | 敌方一塔、二塔和水晶 | 建筑存活 |
| `12-25` | `14` | 固定野怪出生点 | 始终合法，可在野怪未刷新时用于移动 |
| `26` | `1` | 我方兵线最前方存活小兵 | 当前存在我方小兵 |
| `27` | `1` | 敌方兵线最前方存活小兵 | 当前存在敌方小兵 |

固定野怪位置来自实际帧状态中的 `monster_spawn_infos`，并与地图标注核对：

```text
(-23470, -11250), ( 23160, -10960),
(-29860, -24480), (-19840, -26940),
( 20060, -26790), ( 30070, -24610),
(-25530,  23990), ( 25330,  23830),
(-14010,  27670), ( 13980,  26850),
(-20860, -17570), ( 20710, -17420),
(   -10,  21900), (    20, -20990)
```

英雄、建筑和小兵位置均从当前帧动态读取。这样既避免联合网格中的大量无意义位置，也能让策略直接选择跟随英雄、推进建筑、野区移动和兵线推进等目标。

模型观察会将红方 X 坐标翻转到统一视角，因此红方输出环境指令前会再次执行 `pos_x = -pos_x`，恢复为环境坐标。

最终位置指令为：

```python
[2, 0, pos_x, pos_z]
```

## 采样与训练

训练时对三个分支分别进行 masked softmax 和随机采样；验证时分别选择合法动作中的最大概率项。

协作 PPO 使用一份团队级样本，不会在两名可控英雄上重复计算。训练字段为：

| 字段 | 维度 | 说明 |
| - | ---: | - |
| collaboration context | `5` | AI槽位、冷却和活动指令状态 |
| legal action | `67` | `4 + 35 + 28` |
| reward sum | `1` | 协作 value target |
| advantage | `1` | 协作 policy advantage |
| action | `3` | 三个分支的动作索引 |
| old probability | `67` | 采样时三个分支的完整概率 |
| is train | `1` | 官方 AI 存活时为 `1` |
| sub action | `3` | 三个分支的条件训练权重 |
| 合计 | `148` | 每帧保存一次 |

协作 reward 使用两名可控英雄官方奖励的均值，加上对应 AI 英雄槽位的暴君额外奖励，并使用独立 collaboration value head 计算 GAE 和 PPO loss。因此 AI 单独击杀暴君时，协作策略获得完整的 AI 伤害占比奖励。

## 执行规则

- 当前生效的指令可以从帧状态中获取。
- `SetTarget` 和 `SetTargetPos` 存在内置冷却和最大持续时间；当前 `command_cooldown` 为 `150` 帧，`command_duration` 为 `450` 帧。
- 在第 `n` 帧指令生效后，下一个可生效指令帧为 `n + command_cooldown`；冷却期间发送的相关指令无效。
- 指令最多持续到 `n + command_duration` 帧，超时后会自动从帧状态中清除。
- 环境接口支持 `Interrupt`，当前策略将其 legal mask 永久设为 `0`，不会采样或执行该动作。
- 指令活动期和 150 帧冷却期内仅输出 `None`，三个 policy 分支不更新，collaboration value 仍按原奖励持续训练。
- 官方 AI 死亡后会清除本地活动指令计时，避免复活后继续被死亡前的指令状态阻塞。
- 官方模型与攻击目标越近，成功攻击目标的概率越高。距离较远时，可先通过 `SetTargetPos` 移动到目标附近，再使用 `SetTarget`。
- 如果攻击目标的操作尚未完成，可以在冷却结束后再次发送 `SetTarget`。
