# Official 指标与评估配置排查

## Official 曲线偏低

环境指标按英雄 ID 分成 `official_model_132/141/193` 三组，而训练每局只随机选择一个英雄作为官方 AI。未被选择的两个英雄在该局为零；`kaiwu_tools` 中的指标收集器还会按 `model_id` 对 Pushgateway 中的多个环境实例求均值。因此这些曲线不是“当前 AI 英雄每局的平均表现”，会显著低于可视化对局中的实际 KDA。

当前训练 workflow 在每局结束时，使用监控阵营和本局 `official_model` ID，从 `frame_state.hero_states` 定位唯一 AI 英雄，直接上报：

```text
official_kill
official_death
official_assist
official_gold_income
official_damage_dealt
official_damage_taken
```

日志包含 `hero_config_id`、监控阵营、数据源和完整指标，可与对局回放逐局核对。旧的按英雄 ID 指标仍可保留用于单英雄分析，但不能直接作为整体 AI 能力曲线。

## v2_2_115069 排查结论

检查文件：`<checkpoint_dir>/v2_2_115069/ckpt/model.ckpt-115069.pkl`

```text
checkpoint tensors: 122
current model tensors: 122
missing keys: 0
unexpected keys: 0
shape mismatches: 0
collaboration tensors: 18
strict load: success
```

该模型和当前网络定义完全兼容，协作头能够完整加载。生产代码继续使用原有的 `strict=False` 和模型路径缓存加载逻辑，不再加入额外文件签名及指纹处理。

## 评估胜率骤降

此前提供的历史评估日志加载的是 `model.ckpt-33792.pkl`。仓库自动评估记录中的 `v1/33792 = 0/180` 表示该次记录 180 局全部未获胜；它只能解释那次旧模型评估，不能证明当前 `115069` 任务仍加载了错误模型。

当前训练环境和 Agent 内部调度均已调整为 `command_duration=450`、`command_cooldown=150`，与本地 `kaiwu_tools` 评估默认值一致。该本地默认值仍不能证明线上评估使用相同配置。

三个数字的含义：

1. `450`：指令最长持续 450 个游戏帧，约 29.7 秒。
2. `150`：两次指令之间至少间隔 150 个游戏帧，约 9.9 秒。

Agent 会在活动指令期间屏蔽 collaboration policy 更新，因此发出 `SetTarget` 或 `SetTargetPos` 后，当前实现最长等待 450 帧再进行下一次策略决策；150 帧表示环境接受新指令的最小冷却时间。

评估时需要核对：

```text
checkpoint_id = 115069
实际环境 command_duration / command_cooldown
```

当前 checkpoint 只保存模型参数，不包含 Adam 动量。它不会导致评估不稳定，因为评估不执行优化器；但继续训练时优化器会从空状态开始，不能等价恢复训练进程。旧模型无法补回历史 Adam 状态，续训后应先做短周期评估，避免把续训引起的策略退化误判为加载失败。
