#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import numpy as np


class GameConfig:
    HERO_NUM = 3
    AI_HERO = True
    CONTROLLED_HERO_NUM = HERO_NUM - int(AI_HERO)
    # Model save interval configuration, used in workflow
    # 模型保存间隔配置，在workflow中使用
    MODEL_SAVE_INTERVAL = 1800
    SEND_SAMPLE_NUM = 1920
    MONSTER_CONFIG_IDS = [30, 31, 32, 33, 42, 43, 44, 45, 49, 59, 122]
    HERO_CONFIG_IDS = [132, 141, 193]  # 马可波罗, 貂蝉, 凯
    KILL_BAOJUN_TOTAL_REWARD = 3.0
    HERO_TYPE2CONFIG_ID = {
        'adc': 132,  # 射手: 马可波罗
        'mid': 141,  # 法师: 貂蝉
        'jgl': 193,  # 打野: 凯
    }

    """ DEBUG """
    # 是否启动debug agent控制
    debug_agent: bool = False
    # debug模式下最大回合数
    debug_max_run_episodes: int = 1
    # 是否保存obs到json文件
    debug_frame: bool = False
    # 从7开始, 一个step为6帧, 0.396秒, 一个frame为0.066s
    debug_max_save_frame_no: int = 2500
    # debug总帧数, 1000约1.1min, 9100约10min
    # 炮车出现3481约4min, 暴君刷新1825约2min, 走到暴君并打掉2137约2.4min
    debug_total_frames: int = 2500

class Args:
    ### Observation Builder 配置 ###
    # 单位通用特征
    RELATIVE_DISTANCE_UNIT_SIZE = 600  # 相对距离单位大小 (twohot)
    RELATIVE_DISTANCE_MAX_SIZE = 25200  # 相对距离最大大小
    DIM_RELATIVE_DISTANCE = (RELATIVE_DISTANCE_MAX_SIZE // RELATIVE_DISTANCE_UNIT_SIZE + 1) * 2 + 2 + 1
    WHOLE_DISTANCE_UNIT_SIZE = 10000  # 全局距离单位大小 (towhot)
    WHOLE_DISTANCE_MAX_SIZE = int(13e4)  # 全局距离最大大小
    DIM_WHOLE_DISTANCE = (WHOLE_DISTANCE_MAX_SIZE // WHOLE_DISTANCE_UNIT_SIZE) * 2 + 2
    DIM_DISTANCE = DIM_RELATIVE_DISTANCE + DIM_WHOLE_DISTANCE
    RAW_DIM_DISTANCE = 2
    HP_UNIT_SIZE = 500  # 生命值单位大小
    HP_MAX_SIZE = 10500  # 生命值最大大小 (towhot)
    MARK_ID_LAYERS = {  # 每个mark的最小/最大层数 (debug_agent获得)
        13200: (0, 9),  # 马可波罗
        14190: (1, 2),  # 貂蝉
        14191: (1, 2),  # 貂蝉
    }
    DIM_MARK = sum([v[1] - v[0] + 1 for v in MARK_ID_LAYERS.values()]) + 1  # 所有层数, 以及一个未知空位
    DIM_CAMP = 1  # 所属阵营 (野怪按位置判断)
    MONSTER_CAMP = [
        0, 1,       # 猩红石像
        0, 1,       # 大魔种先锋
        0, 1,       # 小魔种先锋
        0, 0, 1, 1, # 大魔种弓手x2
        0, 0, 1, 1, # 小魔种弓手x2
        0, 1,       # 大白尾鹿
        0, 1,       # 小白尾鹿
        0, 1,       # 大暗夜狼
        0, 1,       # 小暗夜狼
        0,          # 宝物盗贼
        0,          # 暴君
    ]
    DIM_UNIT = int(
        DIM_CAMP +
        DIM_DISTANCE +
        HP_MAX_SIZE // HP_UNIT_SIZE + 2 +
        DIM_MARK
    )
    RAW_DIM_UNIT = DIM_UNIT - DIM_DISTANCE + RAW_DIM_DISTANCE
    # 英雄专属特征
    HERO_NUM = GameConfig.HERO_NUM
    HERO_CONFIG_IDS = GameConfig.HERO_CONFIG_IDS  # 映射config id到编号
    HERO_BEHAVE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 27]  # 映射behave到编号
    EP_UNIT_SIZE = 300  # 法术单位大小
    EP_MAX_SIZE = 3300  # 法术最大大小 (twohot)
    CD_UNIT_SIZE = 1  # 冷却单位大小
    CD_MAX_SIZE = 11  # 冷却最大大小 (twohot)
    LEVEL_MAX = 15  # 最大等级
    MONEY_UNIT_SIZE = 100  # 金币获得单位大小
    MONEY_MAX_SIZE = 1100  # 金币获得最大大小 (twohot)
    MONEY_MAX_TOTAL = 10000  # 总金币缩放比例
    BUFFS = [  # 80种
        90015,  # 可能是泉水的回复buff
        10000,  # 点回复技能时候产生的buff (1.2s先消失)
        10010,  # 回复技能产生的恢复buff (5.8s)
        11001,  # 可能是加速buff
        11002,  # 可能是减速buff
        11010,  # 可能是净化buff
        11111,  # 可能是某种通用buff (虞姬)
        90005, 900052, 914110, 914230, 914232, 914250, 915127, 915128, 915190, 915720, 915731, 915734, 915950, 917671,
        915122, 915130, 915136, 915147, 915243, 915244, 915247, 915600, 915735,  # 一些未知buff (23,)
        # 马可波罗 (16,)
        132000, 132003, 132007, 132020, 132050, 132051, 132060, 132070,
        132100, 132150, 132160,
        132940, 132941, 132942, 132950, 1329999,
        # 貂蝉 (21,)
        141000, 141001,
        141100, 141110,
        141200, 141210, 141220, 141250,
        141300, 141340, 141350,
        141900, 141902, 141903, 141904, 141905, 141906, 141907, 141910, 141990, 141999,
        # 凯 (13,)
        193000, 193100, 193150, 193160, 193190, 193191, 193230, 193350, 193351, 193371, 193372, 193950, 193990
    ]
    DIM_BUFF = len(BUFFS) + 1
    property_min_max = {  # 属性值按照min/max缩放到(0, 1)
        'hp_recover': (40, 220),
        'ep_recover': (-10, 70),
        'phy_atk': (100, 900),
        'phy_def': (0, 1200),
        'mgc_atk': (0, 1000),
        'mgc_def': (0, 700),
        'mov_spd': (1250, 7000),
        'atk_spd': (0, 10000),
        'phy_armor_hurt': (0, 240),
        'mgc_armor_hurt': (0, 170),
        'crit_rate': (0, 5000),
        'crit_effe': (9500, 17000),
        'phy_vamp': (0, 4000),
        'mgc_vamp': (0, 3400),
        'cd_reduce': (0, 3600),
        'ctrl_reduce': (0, 3500),
    }
    MAX_KDA = 10  # 按照该最大值缩放KDA
    DIM_HERO = (
        DIM_UNIT + HERO_NUM + len(HERO_BEHAVE) + 1 +
        EP_MAX_SIZE // EP_UNIT_SIZE + 2 +
        (CD_MAX_SIZE // CD_UNIT_SIZE + 3) * 5 +
        LEVEL_MAX + 
        MONEY_MAX_SIZE // MONEY_UNIT_SIZE + 2 +
        1 +  # 是否在草丛
        2 +  # 是否在塔攻击范围内, 是否为塔的攻击目标
        DIM_BUFF +
        len(property_min_max) +  # 各种属性值
        3  # KDA
    )
    RAW_DIM_HERO = DIM_HERO - DIM_UNIT + RAW_DIM_UNIT
    DIM_HEROES = DIM_HERO * 3  # 一方3个英雄
    RAW_DIM_HEROES = RAW_DIM_HERO * 3
    # 小兵专属特征
    SOLDIER_MAX_NUM = 10  # 双方各考虑的最大小兵数目
    SOLDIER_BEHAVE = ['State_Dead', 'Attack_Path']  # 映射behave到编号
    SOLDIER_CONFIG_ID = [[16, 19], [17, 20], [18, 21], [22, 23]]  # 近战, 远程, 炮车, 超级兵
    DIM_SOLDIER = (
        DIM_UNIT + len(SOLDIER_BEHAVE) + 1 + len(SOLDIER_CONFIG_ID) +
        2  # 是否在塔的攻击范围内, 是否为塔的攻击目标
    )
    RAW_DIM_SOLDIER = DIM_SOLDIER - DIM_UNIT + RAW_DIM_UNIT
    DIM_SOLDIERS = DIM_SOLDIER * SOLDIER_MAX_NUM
    RAW_DIM_SOLDIERS = RAW_DIM_SOLDIER * SOLDIER_MAX_NUM
    # 野怪专属特征
    MONSTER_CONFIG_IDS = [49, 30, 31, 32, 33, 42, 43, 44, 45, 59, 122]
    MONSTER_TYPE = [
        49, 49,       # 猩红石像
        30, 30,       # 大魔种先锋
        31, 31,       # 小魔种先锋
        32, 32, 32, 32, # 大魔种弓手x2
        33, 33, 33, 33, # 小魔种弓手x2
        42, 42,       # 大白尾鹿
        43, 43,       # 小白尾鹿
        44, 44,       # 大暗夜狼
        45, 45,       # 小暗夜狼
        59,          # 宝物盗贼
        122,          # 暴君
    ]
    MONSTER_BEHAVE = ['State_Dead', 'State_Auto', 'State_Revive', 'State_Born']
    MONSTER_SPAWN_TIME_MAX = 120  # 最大剩余生成时间 (单位: s)
    DIM_MONSTER = DIM_UNIT + len(MONSTER_CONFIG_IDS) + len(MONSTER_BEHAVE) + 1 + 1
    RAW_DIM_MONSTER = DIM_MONSTER - DIM_UNIT + RAW_DIM_UNIT
    DIM_MONSTERS = DIM_MONSTER * 24
    RAW_DIM_MONSTERS = RAW_DIM_MONSTER * 24
    # 防御塔专属特征
    ORGAN_CONFIG_ID = [[66, 70], [67, 71], [68, 72]]  # 一塔, 二塔, 水晶
    DIM_ORGAN_TYPE = len(ORGAN_CONFIG_ID)  # 三种防御塔类别
    DIM_ORGAN_TARGET = 1 + HERO_NUM + 1  # (5,) 攻击目标: 无, 3种英雄, 小兵
    DIM_ORGAN_CAKE = 2  # (2,) 塔后是否有血包, 血包生成剩余时间
    DIM_ORGAN = DIM_UNIT + DIM_ORGAN_TYPE + DIM_ORGAN_TARGET + DIM_ORGAN_CAKE
    RAW_DIM_ORGAN = DIM_ORGAN - DIM_UNIT + RAW_DIM_UNIT
    DIM_ORGANS = DIM_ORGAN * 3  # 一方三座防御塔
    RAW_DIM_ORGANS = RAW_DIM_ORGAN * 3
    # 血包信息
    CAKE_GENERATE_FRAME = 913  # 1min
    # 全部单位特征
    DIM_ALL_UNITS = (
        DIM_HEROES * 2 + DIM_SOLDIERS * 2 +
        DIM_MONSTERS + DIM_ORGANS * 2
    )
    RAW_DIM_ALL_UNITS = (
        RAW_DIM_HEROES * 2 + RAW_DIM_SOLDIERS * 2 +
        RAW_DIM_MONSTERS + RAW_DIM_ORGANS * 2
    )
    # 敌方子弹特征
    BULLET_HERO_MAX = 15  # 15个英雄最大子弹数量
    BULLET_ORGAN_MAX = 5  # 5个防御塔最大子弹数量
    BULLET_SLOT = [0, 1, 2, 3, 4, 5, 6]
    DIM_BULLET_SOURCE = HERO_NUM + 1  # 3种英雄, 防御塔
    DIM_BULLET = (
        DIM_BULLET_SOURCE +
        len(BULLET_SLOT) +
        DIM_DISTANCE
    )
    RAW_DIM_BULLET = DIM_BULLET - DIM_DISTANCE + RAW_DIM_DISTANCE
    DIM_BULLETS = DIM_BULLET * (BULLET_HERO_MAX + BULLET_ORGAN_MAX)
    RAW_DIM_BULLETS = RAW_DIM_BULLET * (BULLET_HERO_MAX + BULLET_ORGAN_MAX)
    # 全局信息
    DIM_CAKE = 2 + DIM_DISTANCE  # 是否存在, 下次生成时间
    RAW_DIM_CAKE = 2 + RAW_DIM_DISTANCE
    DIM_GLOBAL_KD = 2
    TOTAL_FRAME_MAX = 18180  # 20min
    DIM_TOTAL_TIME = 1  # (当前帧 - 9090) / 18180, 缩放(-1, 1)
    DIM_GLOBAL = 5 * DIM_CAKE + DIM_GLOBAL_KD + DIM_TOTAL_TIME
    RAW_DIM_GLOBAL = 5 * RAW_DIM_CAKE + DIM_GLOBAL_KD + DIM_TOTAL_TIME
    # 全部自定义特征
    DIM_ALL = DIM_ALL_UNITS + DIM_BULLETS + DIM_GLOBAL
    RAW_DIM_ALL = RAW_DIM_ALL_UNITS + RAW_DIM_BULLETS + RAW_DIM_GLOBAL

# 维度配置，构建模型时使用
class DimConfig:
    # image feature
    SHAPE_OF_IMAGE = (6, 17, 17)
    DIM_OF_IMAGE = [int(np.prod(SHAPE_OF_IMAGE))]
    # our camp heroes
    DIM_OF_HERO_FRD = [Args.DIM_HERO] * 3
    # enemy camp heroes
    DIM_OF_HERO_EMY = [Args.DIM_HERO] * 3
    # our camp soldiers
    DIM_OF_SOLDIER_FRD = [Args.DIM_SOLDIER] * 10
    # enemy camp soldiers
    DIM_OF_SOLDIER_EMY = [Args.DIM_SOLDIER] * 10
    # monsters
    DIM_OF_MONSTER = [Args.DIM_MONSTER] * 24
    DIM_OF_MONSTER_MERGE_IDXS = [(6, 7), (8, 9), (10, 11), (12, 13)]  # 4个大小魔种弓手需要合并特征
    # our camp organ
    DIM_OF_ORGAN_FRD = [Args.DIM_ORGAN] * 3
    # enemy camp organ
    DIM_OF_ORGAN_EMY = [Args.DIM_ORGAN] * 3
    # enemy bullet
    DIM_OF_BULLET_HERO = [Args.DIM_BULLET] * Args.BULLET_HERO_MAX
    DIM_OF_BULLET_ORGAN = [Args.DIM_BULLET] * Args.BULLET_ORGAN_MAX
    # global
    DIM_OF_GLOBAL = [Args.DIM_GLOBAL]
    # main hero
    DIM_OF_HERO_MAIN = [Args.DIM_HERO]

# Configuration related to model and algorithms used
# 模型和算法使用的相关配置
class Config:
    HERO_NUM = GameConfig.HERO_NUM
    merge_monster_idxs = [
        (6, 7),     # 我方大魔种弓手
        (8, 9),     # 敌方大魔种弓手
        (10, 11),   # 我方小魔种弓手
        (12, 13),   # 敌方小魔种弓手
    ]
    feature_img_shape = [6, 17, 17]
    HERO_SERI_VEC_SPLIT_SHAPE = [
        feature_img_shape,
        Args.RAW_DIM_ALL,
    ]
    EXPANDED_HERO_SERI_VEC_SPLIT_SHAPE = [
        feature_img_shape,
        Args.DIM_ALL,
    ]

    LSTM_TIME_STEPS = 16
    LSTM_UNIT_SIZE = 1024 * 3  # 每个英雄用各自的lstm hidden
    BYPASS_HIDDEN_SIZE = 256
    USE_NOISY_NET = False

    HERO_LABEL_SIZE_LIST = [13, 25, 42, 42, 39]
    legal_action_shape = HERO_LABEL_SIZE_LIST
    feature_shape = [abs(sum([int(np.prod(x)) for x in HERO_SERI_VEC_SPLIT_SHAPE]))]
    expanded_feature_shape = [abs(sum([int(np.prod(x)) for x in EXPANDED_HERO_SERI_VEC_SPLIT_SHAPE]))]
    reward_sum_shape = [1]
    advantage_shape = [1]

    action_shape = [1] * len(HERO_LABEL_SIZE_LIST)
    probs_shape = HERO_LABEL_SIZE_LIST
    is_train_shape = [1]

    sub_action_shape = [1] * len(HERO_LABEL_SIZE_LIST)

    COLLABORATION_CONTEXT_SIZE = 5
    COLLABORATION_TYPE_SIZE = 4
    COLLABORATION_TARGET_SIZE = 35
    # Canonical blue-camp coordinates from frame_state.monster_spawn_infos.
    COLLABORATION_MONSTER_POSITIONS = [
        (-23470, -11250),
        (23160, -10960),
        (-29860, -24480),
        (-19840, -26940),
        (20060, -26790),
        (30070, -24610),
        (-25530, 23990),
        (25330, 23830),
        (-14010, 27670),
        (13980, 26850),
        (-20860, -17570),
        (20710, -17420),
        (-10, 21900),
        (20, -20990),
    ]
    COLLABORATION_POSITION_SIZE = 3 + 3 + 3 + 3 + len(COLLABORATION_MONSTER_POSITIONS) + 2
    COLLABORATION_LABEL_SIZE_LIST = [
        COLLABORATION_TYPE_SIZE,
        COLLABORATION_TARGET_SIZE,
        COLLABORATION_POSITION_SIZE,
    ]
    COLLABORATION_COMMAND_COOLDOWN = 150
    COLLABORATION_COMMAND_DURATION = 450

    HERO_DATA_SPLIT_SHAPE = (
        feature_shape
        + legal_action_shape
        + reward_sum_shape
        + advantage_shape
        + action_shape
        + probs_shape
        + is_train_shape
        + sub_action_shape
    )

    HERO_DATA_SPLIT_SHAPE_LIST = [
        feature_shape,
        legal_action_shape,
        reward_sum_shape,
        advantage_shape,
        action_shape,
        probs_shape,
        is_train_shape,
        sub_action_shape,
    ]

    COLLABORATION_DATA_SPLIT_SHAPE_LIST = [
        [COLLABORATION_CONTEXT_SIZE],
        COLLABORATION_LABEL_SIZE_LIST,
        [1],
        [1],
        [1] * len(COLLABORATION_LABEL_SIZE_LIST),
        COLLABORATION_LABEL_SIZE_LIST,
        [1],
        [1] * len(COLLABORATION_LABEL_SIZE_LIST),
    ]
    COLLABORATION_DATA_SPLIT_SHAPE = sum(COLLABORATION_DATA_SPLIT_SHAPE_LIST, [])
    collaboration_one_size = int(np.sum(COLLABORATION_DATA_SPLIT_SHAPE))

    sample_one_size = np.sum(HERO_DATA_SPLIT_SHAPE)
    sample_feature_extra_size = sample_one_size - feature_shape[0]
    sample_hero_private_size = int(np.prod(feature_img_shape)) + sample_feature_extra_size
    sample_frame_size = Args.RAW_DIM_ALL + HERO_NUM * sample_hero_private_size + collaboration_one_size
    SAMPLE_DIM_LIST = [[sample_frame_size * LSTM_TIME_STEPS + LSTM_UNIT_SIZE * 2]]
    DATA_SPLIT_SHAPE = feature_shape + legal_action_shape
    SERI_VEC_SPLIT_SHAPE = [(feature_shape,), (legal_action_shape,)]

    MIN_POLICY = 0.00001
    CLIP_PARAM = 0.2
    BETA_START = 8e-3
    INIT_LEARNING_RATE_START = 6e-5
    USE_GRAD_CLIP = True
    GRAD_CLIP_RANGE = 0.5

    GAMMA = 0.995
    LAMDA = 0.95

    # The input dimension of samples on the learner from Reverb varies depending on the algorithm used.
    # learner上reverb样本的输入维度, 注意不同的算法维度不一样
    SAMPLE_DIM = SAMPLE_DIM_LIST[0][0]

if __name__ == '__main__':
    print(Args.DIM_HERO)
    print(Args.DIM_MONSTER)
    print(Args.DIM_ALL)
    print(Config.feature_shape[0])
    print(GameConfig.MERGE_REWARD_IDX, GameConfig.NUM_REWARD)
    for skip_reward in GameConfig.TIME_SCALING_SKIPS:
        skip_idx = list(GameConfig.MERGE_REWARD.keys()).index(skip_reward)
        print(skip_idx)
