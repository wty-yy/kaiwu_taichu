# 开悟 2026 比赛
> 本仓库同时包含王者和四足赛道的比赛代码

| 仓库名 | 介绍 | 成绩 / 名次 | 队伍名称 |
| - | - | - | - |
| [`hok_prelim`](./hok_prelim/) | 王者初赛 | 17/242 | outsiders |
| [`rob_prelim`](./rob_prelim/) | 四足初赛 | 6/72 | 太初 |
| [`hok_semi`](./hok_semi/) | 王者复赛（1v1 西部区域赛） | [第一名（西部区域赛）](./hok_semi/assets/hok_semi_rank.jpg) | outsiders |
| [`hok_final`](./hok_final/) | 王者决赛（3v3 人机协作全国总决赛） | [第二名（全国一等奖）](./hok_final/assets/hok_final_rank.jpg) | outsiders |

- `hok_prelim`: 智能体赛道初赛代码
- `hok_semi`: 智能体赛道 1v1 复赛代码（含召唤师技能适配、4008 维实体观测与共享网络）
- `hok_final`: 智能体赛道 3v3 人机协作总决赛代码（含共享观测压缩解压、跨英雄特征共享、团队级协作指令头与完整奖励设计）
- `rob_prelim`: 机器人赛道初赛代码

> 在腾讯开悟客户端中选择对应工作路径（如 `/path/to/your/hok_final`、`/path/to/your/hok_semi` 等）即可直接加载训练与验证。


## 之前几届

### 2025

切换到2025分支：`git switch 2025`

| 仓库名 | 介绍 | 名次 |
| - | - | - |
| [`hok_prelim`](https://github.com/wty-yy/kaiwu_taichu/tree/2025/hok_prelim) | 王者(高级)初赛 | 41 |
| [`rob_prelim`](https://github.com/wty-yy/kaiwu_taichu/tree/2025/rob_prelim) | 具身初赛 | 11 |
| [`hok_semi`](https://github.com/wty-yy/kaiwu_taichu/tree/2025/hok_semi) | 王者(高级)复赛 | 1 |
| `hok_final` (未开源) | 王者(高级)决赛| 4 |
| [`rob_final`](https://github.com/wty-yy/go2_rl_gym) | 具身决赛 | 1 |

> hok_final成绩较差, 代码实现应该存在问题, 仍需改进, 先不开源了
> rob_final代码全部在isaacgym中实现，开源在[go2_rl_gym](https://github.com/wty-yy/go2_rl_gym)，包含训练、验证、部署代码

### 2024

切换到2024分支：`git switch 2024`

[比赛代码逻辑笔记](https://github.com/wty-yy/kaiwu_taichu/blob/2024/assets/code_logic.md)
