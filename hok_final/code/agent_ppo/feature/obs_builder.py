import math
import numpy as np
from agent_ppo.feature.unpack_state_dict import (
    Info, ActorInfo, HeroInfo, SlotInfo,
    BulletInfo, CakesInfo, OrgansInfo, CakeInfo
)
from agent_ppo.conf.conf import Args, GameConfig
from typing import List

def clip(x, mn, mx):
    return max(min(x, mx), mn)

def fix(x):
    return math.floor(x) if x > 0 else math.ceil(x)

EPS = 1e-9

class ObsBuilder:
    organ2cake = {
        66: 103,  # 蓝方一塔
        67: 104,  # 蓝方二塔
        70: 105,  # 红方一塔
        71: 106,  # 红方二塔
    }
    def __init__(self, logger=None):
        self.logger = logger
        self.reset()
    
    def reset(self):
        self.last_money = {  # 敌我英雄上一帧总金币
            132: [None, None],
            141: [None, None],
            193: [None, None],
        }
        # 所有血包的刷新时间均为60秒, 913 frame
        self.next_cake_frame = {
            102: 1368,  # 中场加速buff
            103: 913,   # 蓝方一塔血包
            105: 913,   # 红方一塔血包
            104: 913,   # 蓝方二塔血包
            106: 913,   # 红方二塔血包
        }
    
    def process_position_onehot(self, position):
        """将坐标信息转化为相对位置以及全局位置的one_hot (弃用, 使用twohot代替)"""
        # 相对位置特征 x_rpos
        p = position
        if p[0] == Info.UNSEEN_PADDING:
            return [0] * Args.DIM_DISTANCE
        unit_size, max_size = Args.RELATIVE_DISTANCE_UNIT_SIZE, Args.RELATIVE_DISTANCE_MAX_SIZE
        max_idx = max_size / unit_size + 1    # 向下取整41x41左右各加一个维度作为溢出, 0~42
        max_idx = max_idx / 2    # 单边最大索引 21
        rpos = [    # 相对位置
            int(clip(fix((p[i] - self.pos[i]) / unit_size), -max_idx, max_idx) + max_idx) for i in range(2)
        ]
        x_dis = clip(math.dist(p, self.pos) / (max_size / 2), 0, 1)    # 相对距离
        rpos_dim = int(2 * max_idx + 1)    # 维度大小 43
        x_rpos = [0] * (rpos_dim * 2 + 2 + 1)  # (离散相对位置, 连续缩放比例, 相对距离)
        x_rpos[rpos[0]] = x_rpos[rpos[1] + rpos_dim] = 1.0
        x_rpos[-3] = (p[0] - self.pos[0]) / (max_size / 2)
        x_rpos[-2] = (p[1] - self.pos[1]) / (max_size / 2)
        x_rpos[-1] = x_dis

        # 全局坐标特征 x_wpos
        unit_size = Args.WHOLE_DISTANCE_UNIT_SIZE
        max_size = Args.WHOLE_DISTANCE_MAX_SIZE
        wpos_dim = int(max_size / unit_size)
        wpos = [    # 相对位置
            int(clip(math.floor((p[i] + max_size / 2) / unit_size), 0, wpos_dim-1)) for i in range(2)
        ]
        x_wratio = [    # 相对小区域的比例位置
            clip((p[i] + max_size / 2) / unit_size - wpos[i], -1, 1) for i in range(2)
        ]
        x_wpos = [0] * (wpos_dim * 2 + 2)  # (离散相对位置, 连续缩放比例)
        x_wpos[wpos[0]] = x_wpos[wpos[1] + wpos_dim] = 1.0
        x_wpos[-2] = x_wratio[0]
        x_wpos[-1] = x_wratio[1]

        return x_rpos + x_wpos

    def process_position(self, position):
        """将坐标信息转化为相对位置以及全局位置的twohot"""
        # 相对位置特征 x_rpos
        p = position
        if p[0] == Info.UNSEEN_PADDING:
            return [0] * Args.DIM_DISTANCE
        unit_size, max_size = Args.RELATIVE_DISTANCE_UNIT_SIZE, Args.RELATIVE_DISTANCE_MAX_SIZE
        max_idx = max_size / unit_size / 2  # 单边最大索引21
        rpos_dim = int(2 * max_idx + 1)  # 离散维度大小43
        x_rpos = [0] * (rpos_dim * 2 + 2 + 1)  # (离散相对位置, 连续缩放比例, 相对距离)

        for i in range(2):
            raw_val = (p[i] - self.pos[i]) / unit_size

            clipped_val = clip(raw_val, -max_idx, max_idx) + max_idx  # (0, rpos_dim - 1)
            floor_idx = math.floor(clipped_val)
            ceil_idx = math.ceil(clipped_val)
            fraction = clipped_val - floor_idx
            x_rpos[ceil_idx + i * rpos_dim] = fraction
            x_rpos[floor_idx + i * rpos_dim] = 1.0 - fraction  # 相同索引时, 后赋值1.0, 避免重复覆盖为0.0

        x_dis = clip(math.dist(p, self.pos) / (max_size / 2), 0, 1)  # 相对距离
        x_rpos[-3] = clip((p[0] - self.pos[0]) / (max_size / 2), -1, 1)
        x_rpos[-2] = clip((p[1] - self.pos[1]) / (max_size / 2), -1, 1)
        x_rpos[-1] = x_dis

        # 全局坐标特征 x_wpos
        unit_size = Args.WHOLE_DISTANCE_UNIT_SIZE
        max_size = Args.WHOLE_DISTANCE_MAX_SIZE
        wpos_dim = int(max_size / unit_size)
        x_wpos = [0] * (wpos_dim * 2 + 2)  # (离散相对位置, 连续缩放比例)

        for i in range(2):
            raw_val = (p[i] + max_size / 2) / unit_size

            clipped_val = clip(raw_val, 0, wpos_dim - 1)
            floor_idx = math.floor(clipped_val)
            ceil_idx = math.ceil(clipped_val)
            fraction = clipped_val - floor_idx
            x_wpos[ceil_idx + i * wpos_dim] = fraction
            x_wpos[floor_idx + i * wpos_dim] = 1.0 - fraction

        x_wratio = [
            clip(p[i] / (max_size / 2), -1, 1) for i in range(2)
        ]
        x_wpos[-2] = x_wratio[0]
        x_wpos[-1] = x_wratio[1]

        return x_rpos + x_wpos

    def process_position_raw(self, position):
        if position[0] == Info.UNSEEN_PADDING:
            return [Info.UNSEEN_PADDING, Info.UNSEEN_PADDING]
        return [position[0], position[1]]

    def zero_raw_unit(self):
        return [0] * (Args.RAW_DIM_UNIT - Args.RAW_DIM_DISTANCE) + [
            Info.UNSEEN_PADDING,
            Info.UNSEEN_PADDING,
        ]

    def process_unit(self, info: ActorInfo, monster_camp: int = 0):
        """处理所有单位的共用信息 (所属阵营, 相对位置, 全局位置, 血量, 印记buff)"""
        if info is None:  # monster的info可能为None
            return [0] * Args.DIM_UNIT
        x_pos = self.process_position(info.position)
        # 阵营
        x_camp = [0]
        if info.camp != self.player_camp:
            x_camp[0] = 1
        if info.camp == -1:  # 野怪阵营, 直接通过Args.MONSTER_CAMP传入
            x_camp[0] = monster_camp
        # HP
        unit_size, max_size = Args.HP_UNIT_SIZE, Args.HP_MAX_SIZE
        hp_dim = int(max_size / unit_size) + 1    # 离散hp维度22 (twohot, 超出0~21均为21)
        x_hp = [0] * (1 + hp_dim)     # (now/max, 离散hp) = (23,)
        x_hp[0] = info.hp / (info.hp_max + EPS)

        clipped_hp = clip(info.hp / unit_size, 0, hp_dim - 1)
        floor_idx = math.floor(clipped_hp)
        ceil_idx = math.ceil(clipped_hp)
        fraction = clipped_hp - floor_idx
        x_hp[1+ceil_idx] = fraction
        x_hp[1+floor_idx] = 1 - fraction

        # 印记
        x_mark = [0] * Args.DIM_MARK
        now_feature_idx = 0
        use_marks = 0
        for id, (min_layer, max_layer) in Args.MARK_ID_LAYERS.items():
            if id in info.buff.marks_ids:
                index = info.buff.marks_ids.index(id)
                layer = max(min(info.buff.marks_layers[index], max_layer), min_layer) - min_layer
                x_mark[now_feature_idx+layer] = 1.0
                use_marks += 1
            now_feature_idx += max_layer - min_layer + 1
        if use_marks < len(info.buff.marks_ids):  # 其他未知印记
            x_mark[-1] = 1.0
        return x_camp + x_hp + x_mark + x_pos

    def process_unit_raw(self, info: ActorInfo, monster_camp: int = 0):
        if info is None:
            return self.zero_raw_unit()
        x_pos = self.process_position_raw(info.position)
        x_camp = [0]
        if info.camp != self.player_camp:
            x_camp[0] = 1
        if info.camp == -1:
            x_camp[0] = monster_camp

        unit_size, max_size = Args.HP_UNIT_SIZE, Args.HP_MAX_SIZE
        hp_dim = int(max_size / unit_size) + 1
        x_hp = [0] * (1 + hp_dim)
        x_hp[0] = info.hp / (info.hp_max + EPS)
        clipped_hp = clip(info.hp / unit_size, 0, hp_dim - 1)
        floor_idx = math.floor(clipped_hp)
        ceil_idx = math.ceil(clipped_hp)
        fraction = clipped_hp - floor_idx
        x_hp[1+ceil_idx] = fraction
        x_hp[1+floor_idx] = 1 - fraction

        x_mark = [0] * Args.DIM_MARK
        now_feature_idx = 0
        use_marks = 0
        for id, (min_layer, max_layer) in Args.MARK_ID_LAYERS.items():
            if id in info.buff.marks_ids:
                index = info.buff.marks_ids.index(id)
                layer = max(min(info.buff.marks_layers[index], max_layer), min_layer) - min_layer
                x_mark[now_feature_idx+layer] = 1.0
                use_marks += 1
            now_feature_idx += max_layer - min_layer + 1
        if use_marks < len(info.buff.marks_ids):
            x_mark[-1] = 1.0
        return x_camp + x_hp + x_mark + x_pos
    
    def process_hero_skill(self, info: SlotInfo):
        unit_size, max_size = Args.CD_UNIT_SIZE, Args.CD_MAX_SIZE
        cd_dim = int(max_size / unit_size) + 1    # 离散cd维度12 (twohot, 超出0~11均为11)
        x_cd = [0] * (2 + cd_dim)    # (now/max, 离散cd, 没学技能或看不到对方cd) = (14,)
        x_cd[0] = info.cd / (info.cd_max + EPS)

        clipped_cd = clip(info.cd / unit_size, 0, cd_dim - 1)
        floor_idx = math.floor(clipped_cd)
        ceil_idx = math.ceil(clipped_cd)
        fraction = clipped_cd - floor_idx
        x_cd[1+ceil_idx] = fraction
        x_cd[1+floor_idx] = 1 - fraction

        if not info.usable and info.level == 0:    # 还有一种情况是看不见对方cd且level=0, 但是对方技能usable=True, 这时对方也可以用该技能
            x_cd[-1] = 1.0
        return x_cd
    
    def process_hero_money(self, money, is_enemy: bool, config_id: int):
        idx = int(is_enemy)
        delta = money - self.last_money[config_id][idx]
        unit_size, max_size = Args.MONEY_UNIT_SIZE, Args.MONEY_MAX_SIZE
        money_dim = int(max_size / unit_size) + 1  # 离散money维度12 (twohot, 超出0~11均为11)
        x_money = [0] * (money_dim + 1)    # (离散money, 总金钱比例)

        clipped_money = clip(delta / unit_size, 0, money_dim - 1)
        floor_idx = math.floor(clipped_money)
        ceil_idx = math.ceil(clipped_money)
        fraction = clipped_money - floor_idx
        x_money[ceil_idx] = fraction
        x_money[floor_idx] = 1 - fraction

        x_money[-1] = min(money / Args.MONEY_MAX_TOTAL, 1.0)
        return x_money
    
    def process_hero_organ(self, hero: HeroInfo, opposed_organs: OrgansInfo):
        x_organ = [0] * 2    # (是否在塔的攻击范围内, 是否为塔的攻击目标)
        for organ in opposed_organs.all:
            if organ.hp == 0: continue
            if math.dist(hero.info.position, organ.position) <= organ.attack_range:
                x_organ[0] = 1.0
            if hero.info.id == organ.attack_target:
                x_organ[1] = 1.0
        return x_organ
    
    def process_hero(self, hero: HeroInfo, is_enemy: bool, opposed_organs: OrgansInfo):
        # 通用特征 x_unit
        x_unit = self.process_unit(hero.info)
        # 类型 x_hero_id
        x_hero_id = [0] * Args.HERO_NUM
        x_hero_id[Args.HERO_CONFIG_IDS.index(hero.info.config_id)] = 1.0
        # 专属行为 x_behave
        behaves = Args.HERO_BEHAVE
        x_behave = [0] * (len(behaves)+1)
        idx = -1
        if hero.info.behave in behaves:
            idx = behaves.index(hero.info.behave)
        x_behave[idx] = 1.0
        # 法力 x_ep
        unit_size, max_size = Args.EP_UNIT_SIZE, Args.EP_MAX_SIZE
        ep_dim = int(max_size / unit_size) + 1    # 离散ep维度12 (twohot, 超出0~11均为11)
        x_ep = [0] * (1 + ep_dim)     # (now/max, 离散hp) = (13,)
        x_ep[0] = hero.info.ep / (hero.info.ep_max + EPS)
        clipped_ep = clip(hero.info.ep / unit_size, 0, ep_dim - 1)
        floor_idx = math.floor(clipped_ep)
        ceil_idx = math.ceil(clipped_ep)
        fraction = clipped_ep - floor_idx
        x_ep[1+ceil_idx] = fraction
        x_ep[1+floor_idx] = 1 - fraction
        # 冷却 x_skill1, x_skill2, x_skill3, x_skill_summoner, x_skill_recover
        s = hero.skill
        x_skill1, x_skill2, x_skill3, x_skill_summoner, x_skill_recover = (
            self.process_hero_skill(x) for x in [s.first, s.second, s.thrid, s.summoner, s.recover]
        )
        # 等级 x_level
        x_level = [0] * Args.LEVEL_MAX
        x_level[min(hero.level-1, Args.LEVEL_MAX-1)] = 1.0
        # 金币获取 x_money
        x_money = self.process_hero_money(hero.money_total, is_enemy, hero.info.config_id)
        # 是否在草丛 x_grass
        x_grass = [float(hero.flag_in_grass)]
        # (是否在塔的攻击范围内, 是否为塔的攻击目标) x_organ
        x_organ = self.process_hero_organ(hero, opposed_organs)
        # buff
        x_buff = [0] * Args.DIM_BUFF
        for id in hero.info.buff.skill_ids:
            if id in Args.BUFFS:
                x_buff[Args.BUFFS.index(id)] = 1.0
            else:
                x_buff[-1] = 1.0  # 未知buff
        # 属性值
        x_prop = [0] * len(Args.property_min_max)
        for i, (key, (mn, mx)) in enumerate(Args.property_min_max.items()):
            val = hero.info.__getattribute__(key)
            x_prop[i] = clip((val - mn) / (mx - mn), 0, 1)
        # KDA
        x_kda = [hero.kda[i] / Args.MAX_KDA for i in range(3)]

        return (
            x_hero_id + x_behave + x_ep +
            x_skill1 + x_skill2 + x_skill3 + x_skill_summoner + x_skill_recover +
            x_level + x_money + x_grass + x_organ +
            x_buff + x_prop + x_kda +
            x_unit
        )

    def process_hero_raw(self, hero: HeroInfo, is_enemy: bool, opposed_organs: OrgansInfo):
        x_unit = self.process_unit_raw(hero.info)
        x_hero_id = [0] * Args.HERO_NUM
        x_hero_id[Args.HERO_CONFIG_IDS.index(hero.info.config_id)] = 1.0
        behaves = Args.HERO_BEHAVE
        x_behave = [0] * (len(behaves)+1)
        idx = -1
        if hero.info.behave in behaves:
            idx = behaves.index(hero.info.behave)
        x_behave[idx] = 1.0

        unit_size, max_size = Args.EP_UNIT_SIZE, Args.EP_MAX_SIZE
        ep_dim = int(max_size / unit_size) + 1
        x_ep = [0] * (1 + ep_dim)
        x_ep[0] = hero.info.ep / (hero.info.ep_max + EPS)
        clipped_ep = clip(hero.info.ep / unit_size, 0, ep_dim - 1)
        floor_idx = math.floor(clipped_ep)
        ceil_idx = math.ceil(clipped_ep)
        fraction = clipped_ep - floor_idx
        x_ep[1+ceil_idx] = fraction
        x_ep[1+floor_idx] = 1 - fraction

        s = hero.skill
        x_skill1, x_skill2, x_skill3, x_skill_summoner, x_skill_recover = (
            self.process_hero_skill(x) for x in [s.first, s.second, s.thrid, s.summoner, s.recover]
        )
        x_level = [0] * Args.LEVEL_MAX
        x_level[min(hero.level-1, Args.LEVEL_MAX-1)] = 1.0
        x_money = self.process_hero_money(hero.money_total, is_enemy, hero.info.config_id)
        x_grass = [float(hero.flag_in_grass)]
        x_organ = self.process_hero_organ(hero, opposed_organs)
        x_buff = [0] * Args.DIM_BUFF
        for id in hero.info.buff.skill_ids:
            if id in Args.BUFFS:
                x_buff[Args.BUFFS.index(id)] = 1.0
            else:
                x_buff[-1] = 1.0
        x_prop = [0] * len(Args.property_min_max)
        for i, (key, (mn, mx)) in enumerate(Args.property_min_max.items()):
            val = hero.info.__getattribute__(key)
            x_prop[i] = clip((val - mn) / (mx - mn), 0, 1)
        x_kda = [hero.kda[i] / Args.MAX_KDA for i in range(3)]

        return (
            x_hero_id + x_behave + x_ep +
            x_skill1 + x_skill2 + x_skill3 + x_skill_summoner + x_skill_recover +
            x_level + x_money + x_grass + x_organ +
            x_buff + x_prop + x_kda +
            x_unit
        )
    
    def process_soldiers(self, soldiers: List[ActorInfo], opposed_organs: OrgansInfo):
        """按照runtime_id排序, 专属行为, 类型, 防御塔相关参数"""
        ### 无需runtime_id重排序, 已按照runtime_id排序 ###
        max_num = Args.SOLDIER_MAX_NUM
        soldiers = soldiers[:max_num]  # 最大小兵数目
        behavers = Args.SOLDIER_BEHAVE
        config_ids = Args.SOLDIER_CONFIG_ID
        soldier_dim = Args.DIM_SOLDIER
        x_soldiers = []
        for i, soldier in enumerate(soldiers):
            x_soldier = [0] * (soldier_dim - Args.DIM_UNIT)
            # 专属行为
            base_idx = 0
            idx = -1
            if soldier.behave in behavers:
                idx = behavers.index(soldier.behave)
            x_soldier[base_idx + idx] = 1.0
            base_idx += len(behavers) + 1    # 3
            # 类型
            for j, ids in enumerate(config_ids):
                if soldier.config_id in ids:
                    x_soldier[base_idx + j] = 1.0
            base_idx += len(config_ids)
            # (是否在防御塔攻击范围内, 是否为防御塔攻击目标)
            for organ in opposed_organs.all:
                if math.dist(soldier.position, organ.position) <= organ.attack_range:
                    x_soldier[base_idx] = 1.0
                if soldier.id == organ.attack_target:
                    x_soldier[base_idx+1] = 1.0
            # 通用信息
            x_soldiers += x_soldier + self.process_unit(soldier)
        x_soldiers += [0] * (Args.DIM_SOLDIERS - len(x_soldiers))
        return x_soldiers

    def zero_raw_soldier(self):
        return [0] * (Args.RAW_DIM_SOLDIER - Args.RAW_DIM_UNIT) + self.zero_raw_unit()

    def process_soldiers_raw(self, soldiers: List[ActorInfo], opposed_organs: OrgansInfo):
        max_num = Args.SOLDIER_MAX_NUM
        soldiers = soldiers[:max_num]
        behavers = Args.SOLDIER_BEHAVE
        config_ids = Args.SOLDIER_CONFIG_ID
        x_soldiers = []
        for soldier in soldiers:
            x_soldier = [0] * (Args.RAW_DIM_SOLDIER - Args.RAW_DIM_UNIT)
            base_idx = 0
            idx = -1
            if soldier.behave in behavers:
                idx = behavers.index(soldier.behave)
            x_soldier[base_idx + idx] = 1.0
            base_idx += len(behavers) + 1
            for j, ids in enumerate(config_ids):
                if soldier.config_id in ids:
                    x_soldier[base_idx + j] = 1.0
            base_idx += len(config_ids)
            for organ in opposed_organs.all:
                if math.dist(soldier.position, organ.position) <= organ.attack_range:
                    x_soldier[base_idx] = 1.0
                if soldier.id == organ.attack_target:
                    x_soldier[base_idx+1] = 1.0
            x_soldiers += x_soldier + self.process_unit_raw(soldier)
        for _ in range(max_num - len(soldiers)):
            x_soldiers += self.zero_raw_soldier()
        return x_soldiers

    def process_monsters(self):
        """按照固定顺序处理monsters, self.info.monsters.all已经排好顺序"""
        behave = Args.MONSTER_BEHAVE
        config_ids = Args.MONSTER_CONFIG_IDS
        x_monsters = []
        for i, monster in enumerate(self.info.monsters.all):
            x_type = [0] * len(config_ids)
            x_type[config_ids.index(Args.MONSTER_TYPE[i])] = 1.0
            x_behave = [0] * (len(behave) + 1)
            if monster.info is not None:
                idx = -1
                if monster.info.behave in behave:
                    idx = behave.index(monster.info.behave)
                x_behave[idx] = 1.0
            x_spawn = [monster.spwan_timer_sec / Args.MONSTER_SPAWN_TIME_MAX]
            x_monsters += x_type + x_behave + x_spawn + self.process_unit(monster.info, monster_camp=Args.MONSTER_CAMP[i])
        return x_monsters

    def process_monsters_raw(self):
        behave = Args.MONSTER_BEHAVE
        config_ids = Args.MONSTER_CONFIG_IDS
        x_monsters = []
        for i, monster in enumerate(self.info.monsters.all):
            x_type = [0] * len(config_ids)
            x_type[config_ids.index(Args.MONSTER_TYPE[i])] = 1.0
            x_behave = [0] * (len(behave) + 1)
            if monster.info is not None:
                idx = -1
                if monster.info.behave in behave:
                    idx = behave.index(monster.info.behave)
                x_behave[idx] = 1.0
            x_spawn = [monster.spwan_timer_sec / Args.MONSTER_SPAWN_TIME_MAX]
            x_monsters += x_type + x_behave + x_spawn + self.process_unit_raw(
                monster.info, monster_camp=Args.MONSTER_CAMP[i]
            )
        return x_monsters
    
    def process_organs(self, organs: OrgansInfo, cakes: CakesInfo, is_enemy: bool):
        """所有防御塔按从进到远顺序加入特征"""
        organs_and_cakes = [(organs.sub_tower1, cakes.cake1, 0), (organs.sub_tower2, cakes.cake2, 1), (organs.crystal, None, 2)]
        organs_and_cakes = sorted(organs_and_cakes, key=lambda x: (x[0].hp == 0, math.dist(x[0].position, self.pos)))  # 优先考虑没有被推掉的防御塔
        x_organs = []
        for organ, cake, organ_idx in organs_and_cakes:
            x_type = [0] * Args.DIM_ORGAN_TYPE
            x_type[organ_idx] = 1.0
            x_organs += x_type
            if organ.hp == 0:  # 塔被推掉
                x_organs += [0] * (Args.DIM_ORGAN - Args.DIM_ORGAN_TYPE)
                continue
            x_target = [0] * 5  # 无, 3种英雄, 小兵
            if organ.attack_target == 0:
                x_target[0] = 1.0
            else:
                type, config_id = self.info.id2type.get(organ.attack_target, (None, None))
                if type is None:
                    message = f"sub_tower target={organ.attack_target} not in id2type{self.info.id2type}"
                    if self.logger is not None: self.logger.warning(message)
                    else: print("[WARNING]", message)
                elif type == 'hero':
                    x_target[1+Args.HERO_CONFIG_IDS.index(config_id)] = 1.0
                elif type == 'soldier':
                    x_target[-1] = 1.0
                else:
                    message = f"sub_tower target type={type} not in [hero, soldier]"
                    if self.logger is not None: self.logger.warning(message)
                    else: print("[WARNING]", message)
            x_cake = [0] * 2  # 塔后是否有血包, 血包生成剩余时间
            x_cake[0] = float(cake is not None)
            if cake is None and organ.config_id in self.organ2cake:  # 没有血包且是前两个塔
                x_cake[1] = min((
                    self.next_cake_frame[self.organ2cake[organ.config_id]] - self.n_frame
                ) / Args.CAKE_GENERATE_FRAME, 1.5)
            x_organs += x_target + x_cake + self.process_unit(organ)
        return x_organs

    def process_organs_raw(self, organs: OrgansInfo, cakes: CakesInfo, is_enemy: bool):
        organs_and_cakes = [(organs.sub_tower1, cakes.cake1, 0), (organs.sub_tower2, cakes.cake2, 1), (organs.crystal, None, 2)]
        x_organs = []
        for organ, cake, organ_idx in organs_and_cakes:
            x_type = [0] * Args.DIM_ORGAN_TYPE
            x_type[organ_idx] = 1.0
            if organ.hp == 0:
                x_organs += (
                    x_type +
                    [0] * (Args.DIM_ORGAN_TARGET + Args.DIM_ORGAN_CAKE) +
                    self.process_unit_raw(organ)
                )
                continue
            x_target = [0] * 5
            if organ.attack_target == 0:
                x_target[0] = 1.0
            else:
                type, config_id = self.info.id2type.get(organ.attack_target, (None, None))
                if type == 'hero':
                    x_target[1+Args.HERO_CONFIG_IDS.index(config_id)] = 1.0
                elif type == 'soldier':
                    x_target[-1] = 1.0
            x_cake = [0] * 2
            x_cake[0] = float(cake is not None)
            if cake is None and organ.config_id in self.organ2cake:
                x_cake[1] = min((
                    self.next_cake_frame[self.organ2cake[organ.config_id]] - self.n_frame
                ) / Args.CAKE_GENERATE_FRAME, 1.5)
            x_organs += x_type + x_target + x_cake + self.process_unit_raw(organ)
        return x_organs

    def process_bullet(self, bullet: BulletInfo):
        # 来源对象
        x_source = [0] * Args.DIM_BULLET_SOURCE
        if bullet.type == 'organ':
            x_source[-1] = 1.0
        else:
            x_source[Args.HERO_CONFIG_IDS.index(bullet.config_id)] = 1.0
        # 来源技能
        x_slot = [0] * len(Args.BULLET_SLOT)
        x_slot[Args.BULLET_SLOT.index(bullet.slot_type)] = 1.0
        return x_source + x_slot + self.process_position(bullet.position)

    def process_bullet_raw(self, bullet: BulletInfo):
        x_source = [0] * Args.DIM_BULLET_SOURCE
        if bullet.type == 'organ':
            x_source[-1] = 1.0
        else:
            x_source[Args.HERO_CONFIG_IDS.index(bullet.config_id)] = 1.0
        x_slot = [0] * len(Args.BULLET_SLOT)
        x_slot[Args.BULLET_SLOT.index(bullet.slot_type)] = 1.0
        return x_source + x_slot + self.process_position_raw(bullet.position)
        
    def process_bullets(self):
        # 只考虑最近15个敌方英雄子弹, 5个防御塔子弹, 从近到远排序
        hero_bullets = self.info.bullets_enemy.hero
        hero_bullets = sorted(hero_bullets, key=lambda b: math.dist(b.position, self.pos))
        hero_bullets = hero_bullets[:Args.BULLET_HERO_MAX]
        x_bullets = []
        for b in hero_bullets:
            x_bullets += self.process_bullet(b)
        x_bullets += [0] * (Args.BULLET_HERO_MAX * Args.DIM_BULLET - len(x_bullets))
        # 考虑最近5个敌方防御塔子弹
        organ_bullets = self.info.bullets_enemy.organ
        organ_bullets = sorted(organ_bullets, key=lambda b: math.dist(b.position, self.pos))
        organ_bullets = organ_bullets[:Args.BULLET_ORGAN_MAX]
        for b in organ_bullets:
            x_bullets += self.process_bullet(b)
        x_bullets += [0] * (Args.DIM_BULLETS - len(x_bullets))
        return x_bullets

    def zero_raw_bullet(self):
        return [0] * (Args.RAW_DIM_BULLET - Args.RAW_DIM_DISTANCE) + [
            Info.UNSEEN_PADDING,
            Info.UNSEEN_PADDING,
        ]

    def process_bullets_raw(self):
        hero_positions = [hero.info.position for hero in self.info.heroes_our.all]
        hero_bullets = sorted(
            self.info.bullets_enemy.hero,
            key=lambda b: min(math.dist(b.position, pos) for pos in hero_positions),
        )[:Args.BULLET_HERO_MAX]
        x_bullets = []
        for b in hero_bullets:
            x_bullets += self.process_bullet_raw(b)
        for _ in range(Args.BULLET_HERO_MAX - len(hero_bullets)):
            x_bullets += self.zero_raw_bullet()

        organ_bullets = sorted(
            self.info.bullets_enemy.organ,
            key=lambda b: min(math.dist(b.position, pos) for pos in hero_positions),
        )[:Args.BULLET_ORGAN_MAX]
        for b in organ_bullets:
            x_bullets += self.process_bullet_raw(b)
        for _ in range(Args.BULLET_ORGAN_MAX - len(organ_bullets)):
            x_bullets += self.zero_raw_bullet()
        return x_bullets
    
    def process_cake(self, cake: CakeInfo, config_id: int):
        x = [0] * 2  # 是否存在, 下次生成时间
        x[0] = float(cake is not None)
        if cake is None:
            x[1] = clip((
                self.next_cake_frame[config_id] - self.n_frame
            ) / Args.CAKE_GENERATE_FRAME, 0, 1.5)
            return x + [0] * Args.DIM_DISTANCE
        return x + self.process_position(cake.position)

    def process_cake_raw(self, cake: CakeInfo, config_id: int):
        x = [0] * 2
        x[0] = float(cake is not None)
        if cake is None:
            x[1] = clip((
                self.next_cake_frame[config_id] - self.n_frame
            ) / Args.CAKE_GENERATE_FRAME, 0, 1.5)
            return x + [Info.UNSEEN_PADDING, Info.UNSEEN_PADDING]
        return x + self.process_position_raw(cake.position)

    def process_global(self):
        x_cakes = self.process_cake(self.info.cake_mid.cake1, self.info.cake_mid.cake1_config_id)
        for cakes in [self.info.cakes_our, self.info.cakes_enemy]:
            x_cakes += self.process_cake(cakes.cake1, cakes.cake1_config_id)
            x_cakes += self.process_cake(cakes.cake2, cakes.cake2_config_id)
        x_kd = [0, 0]
        for hero in self.info.heroes_our.all:
            x_kd[0] += hero.kda[0]
            x_kd[1] += hero.kda[1]
        x_kd[0] /= Args.MAX_KDA
        x_kd[1] /= Args.MAX_KDA
        x_total_frame = [clip((self.n_frame - Args.TOTAL_FRAME_MAX / 2) / (Args.TOTAL_FRAME_MAX / 2), -1, 1)]
        return x_cakes + x_kd + x_total_frame

    def process_global_raw(self):
        x_cakes = self.process_cake_raw(self.info.cake_mid.cake1, self.info.cake_mid.cake1_config_id)
        for cakes in [self.info.cakes_our, self.info.cakes_enemy]:
            x_cakes += self.process_cake_raw(cakes.cake1, cakes.cake1_config_id)
            x_cakes += self.process_cake_raw(cakes.cake2, cakes.cake2_config_id)
        x_kd = [0, 0]
        for hero in self.info.heroes_our.all:
            x_kd[0] += hero.kda[0]
            x_kd[1] += hero.kda[1]
        x_kd[0] /= Args.MAX_KDA
        x_kd[1] /= Args.MAX_KDA
        x_total_frame = [clip((self.n_frame - Args.TOTAL_FRAME_MAX / 2) / (Args.TOTAL_FRAME_MAX / 2), -1, 1)]
        return x_cakes + x_kd + x_total_frame

    def build_observation(self, info: Info, main_hero: HeroInfo):
        self.info = info
        self.n_frame = info.n_frame
        self.pos = main_hero.info.position
        self.player_camp = info.player_camp

        """将info中信息转化为obs向量"""
        # 英雄
        x_heroes_our, x_heroes_enemy = [], []
        for hero in info.heroes_our.all:
            x_hero = self.process_hero(hero, False, info.organs_enemy)
            x_heroes_our += x_hero
        for hero in info.heroes_enemy.all:
            x_heroes_enemy += self.process_hero(hero, True, info.organs_our)
        # 小兵
        x_soldiers_our = self.process_soldiers(info.soldiers_our.all, info.organs_enemy)
        x_soldiers_enemy = self.process_soldiers(info.soldiers_enemy.all, info.organs_our)
        # 野怪
        x_monsters = self.process_monsters()
        # 防御塔
        x_organs_our = self.process_organs(info.organs_our, info.cakes_our, False)
        x_organs_enemy = self.process_organs(info.organs_enemy, info.cakes_enemy, True)

        x_all_units = (
            x_heroes_our + x_heroes_enemy + x_soldiers_our + x_soldiers_enemy +
            x_monsters + x_organs_our + x_organs_enemy
        )
        assert len(x_all_units) == Args.DIM_ALL_UNITS, f"{len(x_all_units)=}, {Args.DIM_ALL_UNITS=}"

        # 飞行物 (子弹)
        x_bullet = self.process_bullets()
        assert len(x_bullet) == Args.DIM_BULLETS, f"{len(x_bullet)=}, {Args.DIM_BULLETS=}"

        # 全局信息
        x_global = self.process_global()
        assert len(x_global) == Args.DIM_GLOBAL, f"{len(x_global)=}, {Args.DIM_GLOBAL=}"

        x = x_all_units + x_bullet + x_global
        assert len(x) == Args.DIM_ALL, f"{len(x)=}, {Args.DIM_ALL=}"
        return x

    def build_compressed_observation(self, info: Info):
        self.info = info
        self.n_frame = info.n_frame
        self.player_camp = info.player_camp

        x_heroes_our, x_heroes_enemy = [], []
        for hero in info.heroes_our.all:
            x_heroes_our += self.process_hero_raw(hero, False, info.organs_enemy)
        for hero in info.heroes_enemy.all:
            x_heroes_enemy += self.process_hero_raw(hero, True, info.organs_our)

        x_soldiers_our = self.process_soldiers_raw(info.soldiers_our.all, info.organs_enemy)
        x_soldiers_enemy = self.process_soldiers_raw(info.soldiers_enemy.all, info.organs_our)
        x_monsters = self.process_monsters_raw()
        x_organs_our = self.process_organs_raw(info.organs_our, info.cakes_our, False)
        x_organs_enemy = self.process_organs_raw(info.organs_enemy, info.cakes_enemy, True)

        x_all_units = (
            x_heroes_our + x_heroes_enemy + x_soldiers_our + x_soldiers_enemy +
            x_monsters + x_organs_our + x_organs_enemy
        )
        x_bullet = self.process_bullets_raw()
        x_global = self.process_global_raw()
        x = x_all_units + x_bullet + x_global
        assert len(x) == Args.RAW_DIM_ALL, f"{len(x)=}, {Args.RAW_DIM_ALL=}"
        return x
    
    def build_all_observation(self, info: Info):
        """ 将Info解包的信息构造为Obs
        Return:
            {   # 三个英雄的config_id
                # 特征顺序为: 图像特征, 压缩共享特征
                config_id: feature
            }
        """
        obs = {}
        # 如果是第一次计算last_money直接设置为当下的money, 否则在计算完money后保存
        def update_last_money(check_none: bool = True):
            for camp, heros in enumerate([info.heroes_our, info.heroes_enemy]):
                for hero in heros.all:
                    if self.last_money[hero.info.config_id][camp] is None or not check_none:
                        self.last_money[hero.info.config_id][camp] = hero.money_total
        
        update_last_money(True)
        compressed_feature = self.build_compressed_observation(info)
        for hero in info.heroes_our.all:
            x = hero.img_feature.copy()
            x += compressed_feature
            obs[hero.info.config_id] = np.array(x, np.float32)
        update_last_money(False)

        # 计算下次生成血包的帧数
        for cake in info.cakes_all:
            if cake is None: continue
            if cake.cake1 is not None:
                self.next_cake_frame[cake.cake1.config_id] = self.n_frame + Args.CAKE_GENERATE_FRAME
            if cake.cake2 is not None:
                self.next_cake_frame[cake.cake2.config_id] = self.n_frame + Args.CAKE_GENERATE_FRAME
        return obs
        
def debug_builder():
    import json, time
    # with open("/data/projects/hok3v3_collaboration/agent_ppo/debug/important_frames/start/7.json", 'r') as file:
    # with open("/data/projects/hok3v3_collaboration/agent_ppo/debug/important_frames/baojun_and_hexie/1903.json", 'r') as file:
    with open("/data/projects/hok3v3_collaboration/agent_ppo/debug/important_frames/blue_almost_dead/9067.json", 'r') as file:
        state_dicts = json.load(file)
    info = Info(state_dicts[0])
    # print(info.cakes_our.cake1, info.cakes_enemy.cake1)
    obs_builder = ObsBuilder()
    start_time = time.time()
    obs = obs_builder.build_all_observation(info)
    print("list version time used:", time.time() - start_time)
    print(Args.DIM_ALL_UNITS, Args.DIM_BULLETS, Args.DIM_GLOBAL, Args.DIM_BULLET, Args.DIM_DISTANCE, Args.DIM_ORGAN)
    print(obs.keys())
    from agent_ppo.conf.conf import Config
    for key, val in obs.items():
        print(key, val.shape, Config.feature_shape, Config.HERO_SERI_VEC_SPLIT_SHAPE)

if __name__ == '__main__':
    # debug_position()
    # debug_hp()
    # debug_ep()
    # debug_cd()
    # debug_money()
    debug_builder()
