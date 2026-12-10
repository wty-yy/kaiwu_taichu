# 开悟 2026 王者 3v3 人机协作全国总决赛

> **成绩**：2026 腾讯开悟人工智能全球公开赛（第十七届中国大学生服务外包创新创业大赛 D01 智能体决策算法赛道）**全国总决赛第二名（全国一等奖）**（`4140 / 349`，总局数 `4500`，胜率 `92.00%`；队伍：`outsiders`，西安交通大学）
>
> **比赛时间**：2026.07.06 – 2026.08.07

![2026王者3v3决赛最终榜单](./assets/hok_final_rank.jpg)

## 赛题概述

训练一个智能体控制己方两名英雄，并通过四维协作指令 `[action_type, runtime_id, pos_x, pos_z]` 调度一名官方 AI 队友，完成 3v3 长平攻防战（率先摧毁敌方水晶的一方获胜）。

- **固定阵容**：马可波罗 (`132`)、貂蝉 (`141`)、铠 (`193`)。训练与验证每局随机指定其中一名英雄由官方 AI 控制，策略模型控制另外两名英雄，并输出团队级协作指令。
- **官方 AI 行为机制**：无有效协作指令时官方 AI 不会主动参战，而是向己方泉水移动；收到有效指令后按指令行动；指令结束或超时后重新返回向己方泉水移动状态。

### 代码与文档导航

| 目录 / 文件 | 说明 |
| --- | --- |
| [`code/agent_ppo/feature/obs_builder.py`](./code/agent_ppo/feature/obs_builder.py) | 自定义原始观测构造（含红蓝方坐标归一化与 `raw world` 共享压缩） |
| [`code/agent_ppo/feature/obs_decompressor.py`](./code/agent_ppo/feature/obs_decompressor.py) | 模型内 GPU 端特征解压（twohot 位置编码还原与英雄视角排序） |
| [`code/agent_ppo/model/model.py`](./code/agent_ppo/model/model.py) | 三英雄共享主模型、双路前向与联合 PPO 损失计算 |
| [`code/agent_ppo/model/sub_models.py`](./code/agent_ppo/model/sub_models.py) | 图像/实体编码器、`TeamFeatureMerger`、`LNLSTMFusionEncoder`、`PolicyValueHead`、`CollaborationHead` |
| [`code/agent_ppo/feature/reward_manager.py`](./code/agent_ppo/feature/reward_manager.py) | 暴君击杀伤害占比自定义奖励 |
| [`code/agent_ppo/conf/train_env_conf.toml`](./code/agent_ppo/conf/train_env_conf.toml) | 终版环境零和奖励权重、`team_spirit`、时间衰减与协作指令冷却/持续配置 |
| [`code/agent_ppo/conf/conf.py`](./code/agent_ppo/conf/conf.py) | 观测维度、协作点位与 PPO 超参数配置 |
| [`code/agent_ppo/agent.py`](./code/agent_ppo/agent.py) | 推理、合法动作掩码、协作目标/位置解码与冷却状态管理 |
| [`code/agent_ppo/workflow/train_workflow.py`](./code/agent_ppo/workflow/train_workflow.py) | 对局循环、奖励汇总、GAE 采样与官方 AI 指标上报 |
| [`doc/collaboration_cmd.md`](./doc/collaboration_cmd.md) | 协作指令协议、合法动作掩码与 28 语义点位完整说明 |
| [`doc/model_and_official_metrics_debug.md`](./doc/model_and_official_metrics_debug.md) | 官方 AI 监控曲线失真排查与评估配置排查记录 |
| [`CHANGELOG.md`](./CHANGELOG.md) | `v0.8` – `v2.5.3` 完整版本迭代日志 |
| [`kaiwu_auto_eval/`](./kaiwu_auto_eval/) | Playwright 自动评估脚本及各版本脱敏胜率汇总（[`logs/summary/`](./kaiwu_auto_eval/logs/summary/)） |

<details>
<summary>长平攻防战地图坐标系与野怪目标槽位参考图</summary>

![长平地图坐标系](./assets/changping-map_axis.png)

![3v3野怪目标槽位](./assets/hok3v3_monsters_targets.png)

</details>

---

## 核心设计亮点与关键修复

1. **观测跨英雄共享压缩 + 模型内解压（减容 77%）**：
   直接传输三英雄完整展开特征（15,662 维/英雄）时单样本约 `3 MiB`，导致 Reverb 传输与显存瓶颈，只能用 `batch_size=256`。通过每帧只存一份 `raw world (4613)` 且所有位置仅存 2 维原始 `(x, z)`，在 `model.forward` 开头由 `ObsDecompressor` 实时还原为 117 维 twohot 位置编码并按英雄视角重排，单样本压缩至 `181,632 float32`（`0.693 MiB`），稳定跑满 `batch_size=512`。
2. **三英雄共享主干 + 双级跨英雄信息共享**：
   所有英雄复用一套实体编码与主干网络，并通过两处跨英雄 `max-pool` 共享团队状态：
   - `TeamFeatureMerger`：融合特征 `896 -> 512` 后，将前 `128` 维沿英雄维做 `max-pool` 广播回三英雄。
   - `LNLSTMFusionEncoder`：与 `LayerNorm-LSTM (1024)` 并行的旁路 `MLP (256)` 中，将前 `64` 维再次沿英雄维做 `max-pool` 共享。
3. **团队级协作策略头 (`CollaborationHead`) + 条件 Mask 独立 PPO**：
   不将 3 个英雄拆成异构网络，而是根据 5 维协作上下文中的 AI 槽位 one-hot，直接从共享主干抽取官方 AI 槽位的 LSTM 特征（`1280` 维）与 35 个实体 target embedding，输出条件分解动作 `[command_type(4), target(35), position(28)]` 和独立 `collaboration_value`。位置空间从早期 169 格联合网格收敛为 **28 个语义锚点**，并用 `sub_action` 屏蔽非决策帧及未使用分支的梯度。
4. **若干直接影响收敛与上限的工程 Bug 修复**：
   - 修复死亡英雄仍参与 policy / value / entropy loss 的问题（按 `hp > 0` 设置 `is_train`）。
   - 不使用多奖励输出头，改为单 Value Head，避免分头奖励映射错位。
   - 从 obs 中移除“防御塔连续攻击次数”噪声特征。
   - 修复早期代码 `algorithm.py` 中 LSTM `hidden` 与 `cell` 传入顺序错位的问题。
   - 修复 16 帧 RNN 样本块初始 `cell / hidden` 错误，改为严格记录每段首帧推理前的状态。
   - 修复官方 AI 随机轮换导致的监控曲线被零值稀释的问题（改为按终帧实际 AI 英雄直接上报 `official_*` 指标）。

---

## 网络架构设计 (`Model`)

总参数量：**`8,834,858`**（约 `33.70 MiB` FP32），三英雄共享参数。

```mermaid
flowchart TD
    IN["压缩输入 [H=3, B, L, 6347]<br/>image(1734) + shared raw_world(4613)"] --> DEC["ObsDecompressor<br/>坐标展开 twohot(117) + 英雄视角排序<br/>-> [3, B, L, 15662]"]

    DEC --> IMG["HeroImageEncoder<br/>ChannelAttn + 3xConv -> 256"]
    DEC --> HERO["HeroEncoder<br/>共享MLP + 敌/友/主英雄 -> 128x3<br/>+ hero_tar_embeds (8x32)"]
    DEC --> MON["MonsterEncoder<br/>24->20 弓手合并 + MaxPool -> 32<br/>+ monster_tar_embeds (20x32)"]
    DEC --> SOL["SoldierEncoder<br/>共享MLP + 敌/友 MaxPool -> 32x2<br/>+ soldier_emy_embeds (10x32)"]
    DEC --> ORG["OrganEncoder<br/>共享MLP + 敌/友 MaxPool -> 32x2<br/>+ nearest_organ_embed (1x32)"]
    DEC --> BUL["BulletEncoder<br/>英雄15 + 防御塔5 MaxPool -> 32x2"]
    DEC --> GLB["GlobalFeatureEncoder<br/>5位置实体 + KD + Time -> 32"]

    IMG --> CAT["特征拼接 [3, B*L, 896]"]
    HERO --> CAT
    MON --> CAT
    SOL --> CAT
    ORG --> CAT
    BUL --> CAT
    GLB --> CAT

    CAT --> TFM["TeamFeatureMerger<br/>MLP(896->512), 前128维跨英雄MaxPool共享"]
    TFM --> LSTM["LNLSTMFusionEncoder<br/>LN-LSTM(512->1024) 并行 Bypass MLP(512->256, 前64共享)<br/>拼接输出 [3, B, L, 1280]"]

    LSTM --> PV["PolicyValueHead (两可控英雄)"]
    IMG --> PV
    HERO -.->|"tar_embeds (39x32)"| PV
    MON -.-> PV
    SOL -.-> PV
    ORG -.-> PV
    PV --> PVO["动作头 161维:<br/>button(13) / move(25) / offset_x(42) / offset_z(42)<br/>+ Button门控 Target Attention(39)<br/>+ 单 Value Head(1)"]

    LSTM -->|"按 AI 槽位 one-hot 抽取 [B, L, 1280]"| CH["CollaborationHead (团队级)"]
    CTX["协作上下文 [B, L, 5]<br/>ai_slot(3) + can_issue + has_active"] --> CH
    HERO -.->|"collab_tar_embeds (35x32)"| CH
    MON -.-> CH
    SOL -.-> CH
    ORG -.-> CH
    CH --> CHO["协作输出 67维:<br/>command_type(4) / Target Attention(35) / position(28)<br/>+ 独立 Collaboration Value(1)"]
```

### 模块结构与参数量明细

| 模块 | 输入 | 核心结构 | 输出 | 参数量 |
| --- | ---: | --- | ---: | ---: |
| `HeroImageEncoder` | `6 x 17 x 17` | `ChannelAttention2D([6,4,4,6])` + `Conv(6->32,k5)` + `Conv(32->16,k3)` + `Conv(16->16,k3)` + 2x MaxPool | `256` | `11,854` |
| `HeroEncoder` | 敌 `3x387` / 友 `3x387` / 主 `387` | 共享 `MLP([387,512,256])` + 敌/友尾层 `256->128` + MaxPool；主英雄独立 `MLP([387,512,256,128])`；末 32 维作 target key | `128 x 3` + `8 x 32` | `758,656` |
| `MonsterEncoder` | `24 x 173` | `MLP([173,128,64,32])` + 4 对弓手按序 MaxPool 合并为 20 槽 + 全局 MaxPool | `32` + `20 x 32` | `32,608` |
| `SoldierEncoder` | 友 `10x165` / 敌 `10x165` | 共享 `MLP([165,128,64])` + 敌/友尾层 `64->32` + MaxPool | `32 x 2` + `10 x 32` | `33,664` |
| `OrganEncoder` | 友 `3x166` / 敌 `3x166` | 共享 `MLP([166,128,64])` + 敌/友尾层 `64->32` + MaxPool；取最近敌塔作 target | `32 x 2` + `1 x 32` | `33,792` |
| `BulletEncoder` | 英雄 `15x128` / 塔 `5x128` | 共享 `MLP([128,128,64])` + 英雄/塔尾层 `64->32` + MaxPool | `32 x 2` | `28,928` |
| `GlobalFeatureEncoder` | `598` (`5x119 + 2 + 1`) | 位置实体 `MLP([119,128,64,32])` + MaxPool，拼接 KD(2) 与 Time(1) 过 `MLP([35,32])` | `32` | `26,848` |
| `TeamFeatureMerger` | `896` | `MLP([896,512])`，前 `128` 维沿英雄维 MaxPool 广播，后 `384` 维保留个体特征 | `512` | `459,264` |
| `LNLSTMFusionEncoder` | `512` | 单层 `LayerNormLSTMCell(512->1024)`（三英雄独立 state 共 `3072`）并联 `Bypass MLP([512,256])`（前 `64` 维跨英雄 MaxPool） | `1280` | `6,441,216` |
| `PolicyValueHead` | `1280` + `img(256)` + `tar(39x32)` | `move/offset_x/offset_z` 拼接 `img` 过 `MLP([1536,64,dim])`；`button` 过 `MLP([1280,64,13])` 并经 sigmoid 门控调制 Target Attention query；单 Value `MLP([1280,128,64,1])` | `161` + `1` | `599,803` |
| `CollaborationHead` | `ai_lstm(1280)` + `ctx(5)` + `tar(35x32)` | `shared MLP([1285,256])` -> `type([256,64,4])` / `position([256,128,28])` / `Target Attention(35)` / `collab_value([256,64,1])` | `67` + `1` | `408,225` |
| **合计** | — | — | — | **`8,834,858`** |

### 英雄动作头 (`PolicyValueHead`) 细节

| 输出 | 维度 | 结构说明 |
| --- | ---: | --- |
| `button` | `13` | `LSTM(1280) -> 64 -> 13`，同时生成 32 维 sigmoid 门控信号用于 Target Attention |
| `move` | `25` | `[LSTM(1280), img(256)] -> 64 -> 25`（引入局部空间图像特征辅助走位） |
| `offset_x` | `42` | `[LSTM(1280), img(256)] -> 64 -> 42` |
| `offset_z` | `42` | `[LSTM(1280), img(256)] -> 64 -> 42` |
| `target` | `39` | 注意力打分：`keys(39x32) · (query(32) * sigmoid(button_gate))` |
| 合计 logits | `161` | 与压缩后的 `legal_action` 一一对齐 |

目标候选 39 个槽位顺序为：`None(1) + 敌方英雄(3) + 我方英雄(3) + 主英雄(1) + 野怪(20) + 敌方小兵(10) + 最近敌方防御塔(1)`。

---

## Observation 与共享压缩格式

为减少三英雄重复传输，采样和 Reverb 通信阶段发送压缩格式，进入模型前向时由 [`ObsDecompressor`](./code/agent_ppo/feature/obs_decompressor.py) 无损恢复（解压后与展开版逐元素一致）：

| 名称 | 维度 | 注释 |
| --- | ---: | --- |
| 单英雄图像特征 | `1734` | `6 * 17 * 17` 局部地图图像 |
| 共享 `raw world` | `4613` | 三个英雄共用一份，所有位置仅存原始 `(x, z)` |
| 单英雄压缩 obs | `6347` | `1734 + 4613` |
| 解压后单英雄 obs | `15662` | 模型内由 `ObsDecompressor` 还原（`1734 + 13928`） |

### 位置编码（`2 -> 117` 维）

| 名称 | 维度 | 注释 |
| --- | ---: | --- |
| 相对位置 twohot | `86` | `x / z` 各 `43` 维，步长 `600`，最大范围 `25200` |
| 相对位置连续值 | `2` | 相对 `x / z` 归一化至 `[-1, 1]` |
| 相对距离 | `1` | 欧氏距离归一化至 `[0, 1]` |
| 全局位置 twohot | `26` | `x / z` 各 `13` 维，步长 `10000`，地图范围 `130000` |
| 全局位置连续值 | `2` | 全局 `x / z` 归一化至 `[-1, 1]` |
| 合计 | `117` | `Args.DIM_DISTANCE` |

### 实体特征汇总

单位通用特征（`RAW_DIM_UNIT = 41` / `DIM_UNIT = 156`）：阵营 (`1`) + 血量 (`23`，`hp/max_hp` + 22 维 twohot) + 印记 (`15`，马可 `13200` / 貂蝉 `14190,14191` + 未知位) + 位置 (`2 -> 117`)。

英雄专属特征（`231` 维）：英雄类型 (`3`) + 行为 (`14`) + 法力 (`13`) + 5 个技能冷却 (`70`) + 等级 (`15`) + 金币 (`13`) + 草丛/塔范围/塔目标 (`3`) + buff (`81`，含 80 种已知 buff + 1 未知位) + 归一化战斗属性 (`16`) + KDA (`3`)。

| 模块 | 数量 | raw 单体维度 | 展开单体维度 | raw 总维度 | 展开总维度 | 专属说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 我方英雄 | `3` | `272` | `387` | `816` | `1161` | 英雄专属 `231` 维 |
| 敌方英雄 | `3` | `272` | `387` | `816` | `1161` | 同上 |
| 我方小兵 | `10` | `50` | `165` | `500` | `1650` | 行为、兵种、塔范围/目标 (`9`) |
| 敌方小兵 | `10` | `50` | `165` | `500` | `1650` | 同上，并提供 10 个目标 embedding |
| 野怪 | `24` | `58` | `173` | `1392` | `4152` | 类型、行为、刷新倒计时 (`17`)，4 对弓手在模型内合并为 20 个目标 |
| 我方防御塔 | `3` | `51` | `166` | `153` | `498` | 塔类型、攻击目标、塔后血包 (`10`)，模型内按距离排序 |
| 敌方防御塔 | `3` | `51` | `166` | `153` | `498` | 同上，最近存活塔提供目标 embedding |
| 敌方英雄子弹 | `15` | `13` | `128` | `195` | `1920` | 来源类型(4) + 技能槽位(7) + 位置(`2->117`)，模型内按距离排序 |
| 敌方防御塔子弹 | `5` | `13` | `128` | `65` | `640` | 同上 |
| 全局信息 | `1` | `23` | `598` | `23` | `598` | 5 个血包/中场 buff 实体 (`20->595`) + 我方总 KD (`2`) + 时间 (`1`) |
| **World 合计** | — | — | — | **`4613`** | **`13928`** | 拼接 `1734` 图像后：`6347 -> 15662` |

### 样本打包格式（`16` 帧序列）

| 名称 | 维度 | 注释 |
| --- | ---: | --- |
| 共享 `raw world` | `4613` | 每帧只存一次 |
| 单英雄私有数据 | `2069` | `image (1734) + 训练字段 (335)`；环境原始 `629` 维 `legal_action` 按已选 button 压缩为 `161` 维 |
| 协作训练数据 | `148` | `context(5) + legal(67) + reward_sum/adv(2) + action(3) + prob(67) + is_train(1) + sub_action(3)` |
| 单帧 sample | `10968` | `4613 + 3 * 2069 + 148` |
| 16 帧序列 | `175488` | `10968 * 16` |
| 初始 LSTM state | `6144` | 完整 team state：`cell (3072) + hidden (3072)` |
| **`SAMPLE_DIM`** | **`181632`** | `float32` 约 **`0.693 MiB`**（相比非共享方案降低 **77%**） |

> 三个英雄特征槽位始终保留；官方 AI 槽位没有底层图像时补零，其普通英雄动作 `is_train = 0`；协作策略每帧按团队维度只训练一次。

---

## 人机协作策略设计 (`CollaborationHead`)

协作头输出条件分解的三分支动作 `[command_type, target_index, position_index]`（共 `4 + 35 + 28 = 67` 维 logits），再经 [`agent.py`](./code/agent_ppo/agent.py) 解码为环境四维指令 `[action_type, runtime_id, pos_x, pos_z]`：

- **`command_type` (4)**：`None / SetTarget / SetTargetPos / Interrupt`，当前永久屏蔽 `Interrupt`。
- **`target_index` (35)**：`None(1) + 敌方英雄(3) + 野怪(20) + 敌方小兵(10) + 最近敌方防御塔(1)`，与模型实体 embedding 对齐，解码时自动映射到存活可攻击单位的 `runtime_id`（合并弓手槽位取距 AI 最近的存活实体）。
- **`position_index` (28)**：28 个高语义点位（我方英雄 3、敌方可见英雄 3、双方塔/水晶 6、14 个固定野怪刷新点、双方兵线最前排小兵 2），红方输出前自动做 `pos_x = -pos_x` 逆翻转。
- **节拍与条件训练掩码**：对齐环境 `command_cooldown = 150` 帧（~9.9s）、`command_duration = 450` 帧（~29.7s）。在活动指令或冷却窗口内仅允许输出 `None` 并将 3 个 policy `sub_action` 权重置 0，仅保留 `collaboration_value` 更新；AI 死亡时立即清空本地活动计时避免复活阻塞。

完整协议、掩码构造与坐标列表见 [`doc/collaboration_cmd.md`](./doc/collaboration_cmd.md)。

---

## Reward 奖励设计

每帧训练奖励由 **环境内置零和团队奖励** 与 **`RewardManager` 自定义暴君事件奖励** 组成：

```python
hero_reward = observation["heroes"][hero_index]["reward"][-1] + extra_reward[hero_slot]
collaboration_reward = mean(两位可控英雄的官方奖励) + extra_reward[ai_slot]
```

### 1. 环境奖励全局机制（[`train_env_conf.toml`](./code/agent_ppo/conf/train_env_conf.toml) 终版）

| 参数 | 终版取值 | 说明 |
| --- | ---: | --- |
| `whether_use_zero_sum_reward` | `true` | 开启零和奖励，抑制双方刷分 |
| `team_spirit` | `0.8` | 团队协作精神系数（从 `0 -> 0.3 -> 0.6 -> 0.8` 逐步提升） |
| `time_scaling_discount` | `0.6` | 时间衰减折扣因子 |
| `time_scaling_time` | `4500` | 时间缩放基准时长（帧） |

### 2. 分英雄环境奖励权重（终版 `v2.5.3`）

| 奖励项 | 马可波罗 (`132`, 射手) | 貂蝉 (`141`, 法师) | 铠 (`193`, 打野) | 设计意图 |
| --- | ---: | ---: | ---: | --- |
| `hp_rate_sqrt_sqrt` | `2.0` | `2.0` | `2.0` | 血量四次方根塑形；后期从 `3.0` 降至 `2.0`，压低连续奖励避免刷状态 |
| `money` | `0.004` | `0.004` | `0.004` | 经济收益；从 `0.008` 减半，防止刷经济不推塔 |
| `exp` | `0.004` | `0.004` | `0.004` | 经验收益 |
| `tower` | `1.0` | `1.0` | `1.0` | 防御塔血量推进 |
| `killCnt` | `2.0` | `2.0` | `2.0` | 击杀离散奖励；后期从 `1.0` 翻倍至 `2.0`，强化收割与团战收益 |
| `deadCnt` | `-1.0` | `-1.0` | `-1.0` | 死亡惩罚 |
| `assistCnt` | `1.0` | `1.0` | `1.0` | 助攻鼓励抱团协作 |
| `total_hurt_to_hero` | `0.3` | `0.3` | `0.3` | 对敌方英雄输出塑形 |
| `atk_monster` | **`0.02`** | **`0.005`** | **`0.05`** | **按分路差异化**：强化铠刷野控图、适度引导马可补野、抑制貂蝉沉迷打野 |
| `atk_crystal` | `4.0` | `4.0` | `4.0` | 攻击水晶（从 `1.0` 大幅提至 `4.0`，显著解决后期不点水晶问题） |
| `win_crystal` | `10.0` | `10.0` | `10.0` | 摧毁敌方水晶终局奖励（从 `2.5` 提至 `10.0`） |

### 3. 暴君击杀事件奖励（[`RewardManager`](./code/agent_ppo/feature/reward_manager.py)）

- 暴君（`config_id = 122`）被击杀时，击杀方三名英雄共享总计 **`+3.0`** 额外奖励，按各自在 `hurt_summary` 中对暴君的**实际伤害占比**精确分配；败方三名英雄均分 **`-3.0`**。
- 若官方 AI 独自或主要参与击杀暴君，其对应份额直接写入 `ai_slot`，完整流入 `collaboration_reward`，不会误分给可控英雄，从而正向激励模型学会调度官方 AI 控龙。
- 同一阵营单局第 **4 次及之后**击杀暴君，双方额外奖励自动缩放为 `0.5x`（`+1.5 / -1.5`），防止刷龙拖时长。

### 4. GAE 与损失汇总

两名可控英雄与协作策略分别独立计算 GAE（`GAMMA = 0.995`，`LAMDA = 0.95`）：

```text
delta = -value + reward + gamma * next_value
advantage = delta + gamma * lamda * next_advantage
reward_sum = advantage + value
```

总损失为可控英雄 PPO 损失与协作头 PPO 损失之和：

```text
total_loss = (hero_value_loss + hero_policy_loss + beta * hero_entropy_loss).sum()
           + collab_value_loss + collab_policy_loss + beta * collab_entropy_loss
```

---

## 训练超参数与版本迭代总结

### 终版训练超参数（[`conf.py`](./code/agent_ppo/conf/conf.py) & [`configure_app.toml`](./code/conf/configure_app.toml)）

| 参数 | 终版取值 | 备注 |
| --- | ---: | --- |
| `train_batch_size` | `512` | 经观测共享压缩后可稳定运行 |
| `replay_buffer_capacity` | `5000` | `Fifo` 移除 + `Uniform` 采样 |
| `reverb_samples_per_insert` | `1.8` | `SampleToInsertRatio`，`error_buffer = 2` |
| `LSTM_TIME_STEPS` | `16` | 序列训练步长 |
| `LSTM_UNIT_SIZE` | `3072` | `3 * 1024`，每英雄独立 1024 |
| `INIT_LEARNING_RATE_START` | `6e-5` | 前期 `6e-4` 快速收敛，后期精调降至 `6e-5` |
| `BETA_START` | `8e-3` | 熵系数（`v2.4.1` 阶段曾降至 `8e-4` 收敛精调） |
| `CLIP_PARAM` | `0.2` | PPO clip，ratio 上限 clamp 至 `3.0` |
| `GRAD_CLIP_RANGE` | `0.5` | 全局梯度范数裁剪 |
| `GAMMA` / `LAMDA` | `0.995` / `0.95` | 曾尝试 `gamma=0.9995` 导致性能大幅退化，回退至 `0.995` |

### 关键版本演进与调优经验（节选自 [`CHANGELOG.md`](./CHANGELOG.md)）

| 版本 | 核心改动 | 结论 / 现象 |
| --- | --- | --- |
| `v0.8 -> v1` | 迁移 3v3 网络与 obs，修复死亡 mask、LSTM hidden/cell 错位；上线共享观测压缩 | 单样本从 ~3 MiB 降至 0.693 MiB，支持 `batch_size=512` |
| `v2 -> v2.1` | 新增 `CollaborationHead`；将协作位置从 169 网格改为 28 语义点位，屏蔽 `Interrupt` | 消除高频指令打断导致官方 AI 原地卡死的问题 |
| `v2.2 -> v2.3.1` | 引入 `team_spirit=0.3` 与暴君伤害占比奖励；验证 `gamma=0.9995` | 确认 `gamma=0.9995` 严重掉点，回退 `0.995`；暴君奖励生效 |
| `v2.3.2` | 对齐 `command_duration=450 / cooldown=150`；修复 RNN 初始状态边界与 Official AI 指标稀释 | 监控与线上评估行为对齐，可准确追踪 AI 队友 KDA/经济/输出 |
| `v2.3.3` | 减半 `money (0.008->0.004)`，大幅提高水晶奖励（`atk_crystal 1->4, win_crystal 2.5->10`） | 解决“KDA 刷得很高但推塔/推水晶不积极”的典型问题 |
| `v2.3.4 -> v2.3.6` | 消融 `team_spirit (0.3 -> 0.8 / 0.6)` 与 `tower (1.0 -> 3.0)` | 发现中期 `team_spirit=0.6` 比直接拉到 `0.8` 更稳，强推 `tower=3.0` 收益有限 |
| `v2.4 -> v2.4.1` | 降低 `lr (6e-4 -> 6e-5)` 与 `ent (8e-3 -> 8e-4)` 精调 | 训练至 ~295h（`v2_4_1_674227`）对 `官方-baseline8` 达成 **100% (90/90)** 胜率 |
| `v2.5.1 -> v2.5.3` | 增大离散奖励、压低连续奖励（`hp 3->2, kill 1->2`, 差异化 `atk_monster`），再升 `team_spirit=0.8` 与降 `lr=6e-5` | 进一步强化团战终结与位置分工（`v2_5_2_671823` 对 `v2_4_1_674227` 胜率达 `55.06%`） |

> 续训注意事项：当前 checkpoint 仅保存模型参数，不包含 Adam 优化器动量，续训前期会出现短暂策略震荡，建议结合自动评估做短周期观察（详见 [`doc/model_and_official_metrics_debug.md`](./doc/model_and_official_metrics_debug.md)）。

---

## 监控与自动评估工具

### 官方 AI 监控指标

由于每局随机轮换一名英雄作为官方 AI，环境原生的 `official_model_132/141/193` 曲线会被未选英雄的零值稀释。当前在 [`train_workflow.py`](./code/agent_ppo/workflow/train_workflow.py) 中于终帧直接定位本局实际 AI 英雄并上报：

```text
official_kill / official_death / official_assist
official_gold_income / official_damage_dealt / official_damage_taken
```

### Playwright 自动评估脚本 (`kaiwu_auto_eval/`)

[`kaiwu_auto_eval/kaiwu_auto_eval.py`](./kaiwu_auto_eval/kaiwu_auto_eval.py) 支持自动监听训练中的最新模型并提交对战评估、记录各步数胜率 CSV。运行前请通过环境变量提供账号（代码中不含任何明文凭据）：

```bash
export KAIWU_USER_EMAIL="your_email@example.com"
export KAIWU_USER_PASSWORD="your_password"
python kaiwu_auto_eval/kaiwu_auto_eval.py
```

各版本消融与对局胜率汇总已保留在 [`kaiwu_auto_eval/logs/summary/`](./kaiwu_auto_eval/logs/summary/) 中供参考。
