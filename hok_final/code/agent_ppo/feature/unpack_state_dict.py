"""
对环境返回的state_dicts进行解包, 转为易用的类形式,
从属性中直接获取相关信息值

behave包含
UPDATE 2026: 现在全变成索引了, 完全不知道和之前这些字符串的关系是什么了, 测试中得到的behaves有{0, 1, 2, 4, 5, 9, 10, 27}
[
    'State_Dead': 阵亡时, (单位死亡后会一直处于该状态)
    'State_Idle': 空闲 (原地不动, 或者在视野外),
    'Direction_Move': 移动,
    'State_GameOver': 游戏终止, (这个状态无关紧要)
    'Attack_Move': 移动攻击, (防御塔一直处于该状态), id=5
    'Normal_Attack': 普通攻击,
    'State_Revive': 恢复中 (在泉水里回血回蓝)
    'State_Auto': 自动状态 (只有野怪具有这个状态信息, 表示自动移动)
    'Attack_Path': 小兵在攻击轨迹上
    'State_Born': 野怪出现时候
    'UseSkill_1': 英雄使用一技能
    'UseSkill_2': 英雄使用二技能
    'UseSkill_3': 英雄使用三技能
]

passive_skill

通用buff_skills (7,)
90015: 可能是泉水的回复buff
10000: 点回复技能时候产生的buff (1.2s先消失)
10010: 回复技能产生的恢复buff (5.8s)
11001: 可能是加速buff
11002: 可能是减速buff
11010: 可能是净化buff (狄仁杰2技能)
11111: 可能某种通用buff (虞姬)
一些未知buff (23,):
90005, 900052, 914110, 914230, 914232, 914250, 915127, 915128, 915190, 915720, 915731, 915734, 915950, 917671
915122, 915130, 915136, 915147, 915243, 915244, 915247, 915600, 915735

英雄的buff编号规律:
    前三位是英雄的id, 132, 141, 193分别为马可波罗, 貂蝉, 凯
    第四位如果是0~3则表示被动,1,2,3技能的buff

马可波罗
buff_skills (16,):
132000, 132003, 132007, 132020, 132050, 132051, 132060, 132070,
132100, 132150, 132160,
132940, 132941, 132942, 132950, 1329999
buff_marks及其对应层数 (1,)
13200: 0~9

貂蝉相关: 
buff_skills (21,):
141000, 141001,
141100, 141110,
141200, 141210, 141220, 141250
141300, 141340, 141350,
141900, 141902, 141903, 141904, 141905, 141906, 141907, 141910, 141990, 141999,
buff_marks及其对应层数 (2,):
14190: 1~2
14191: 1~2

凯相关:
buff_skills (13,)
193000, 193100, 193150, 193160, 193190, 193191, 193230, 193350, 193351, 193371, 193372, 193950, 193990

hit_target_info:
游戏开始158 (5s)内会发现每个英雄自身会以自己为target产生slot_id=SLOT_SKILL_VALID的攻击, 不清楚是什么东西, 也可能是开始时泉水的回血?
从蓝色方阵营视角可以看到双方英雄对对方阵营单位的攻击信息, 包含小兵, 英雄, 防御塔的所有攻击信息
因此要判断当前英雄攻击的英雄, 防御塔的奖励需要从蓝方阵营的info.hero_enemy.info.hit_target_infos中查看每个hit_target_info,
通过id2type[hit_target_info.hit_target]转化为'hero', 'soldier', 'organ', 'monster'

防御塔:
子弹信息
    防御塔的子弹信息为来源为防御塔的id, slot_type="SLOT_SKILL_0"
攻击目标
    通过ActorState中的attack_target确定攻击目标的runtime_id, 在通过id2type找到对应的类别

2026更新:
1. 将所有camp由str改为数字输入
2. 不再使用actor_state, 直接从hero_state和npc_state中获取
3. actor_info中删除monster_endurance, organ_onti_attack, can_buy_equip
4. actor_type, actor_sub_type类型改为数字编码
5. behav_mode现在全变成索引了, 完全不知道和之前这些字符串的关系是什么了, 测试中得到的behaves有{0, 1, 2, 4, 5, 9, 10, 27}
"""
from typing import List, Dict, Tuple
import json
import numpy as np
from agent_ppo.conf.conf import Config, GameConfig
from pprint import pprint
from collections import defaultdict

ACTOR_TYPE2ID = {
    'ACTOR_MONSTER': 1,
    'ACTOR_ORGAN': 2,
}

ACTOR_SUB_TYPE2ID = {
    'ACTOR_SUB_SOLDIER': 11,
}

inverse_position = False  # 是否翻转
player_camp = None  # 当前阵营 (0/1, 蓝色/红色)

class Info:
    UNSEEN_PADDING = 100000    # 对无法看到位置的填充值 (与默认填充值保持一致)
    """将环境返回信息进行解包(将key转化为属性)
    Args:
        state_dict: (dict) 环境返回的某一方信息state_dicts[0/1]
        reverse_camp1: (bool) 是否将红色方阵营获得的所有位置及朝向进行反转

    由于bullet可能是由当前不在视野中的单位发出的, 但是之前见过,
    因此需要记录下当前全部的id类型, 使用id2type进行记忆
    """
    def __init__(self, state_dict=None, reverse_camp1=True):
        # 将能够发子弹的id与类别进行对应: {runtime_id: (类别, config_id)}
        # 类别包含hero, organ, soldier, moster (用于子弹从属, 攻击目标判定)
        self.id2type: Dict[int, Tuple[str, int]] = {}
        self.state_dict = state_dict
        self.reverse_camp1 = reverse_camp1
        if state_dict is not None:
            self.update(state_dict)
    
    def reset(self):
        self.id2type: Dict[int, Tuple[str, int]] = {}
    
    def update(self, state_dict: dict):
        s = self.state_dict = state_dict

        ### 更新: 阵营信息 ###
        global player_camp
        player_camp = self.player_camp = s['heroes'][0]['camp'] - 1  # 0/1 蓝方/红方

        ### 更新: 将红色方阵营所有位置及方向进行反转 ###
        global inverse_position
        inverse_position = (player_camp == 1 and self.reverse_camp1)

        self.frame_state = frame = s['frame_state']  # 帧内状态信息
        self.n_frame = frame['frame_no']  # 帧数

        ### 英雄信息HeroLowLevels, HeroStates ###
        hero_lows = s['heroes']
        hero_states = frame['hero_states']
        self.heroes_our = HeroesInfo(hero_lows, hero_states, player_camp)
        self.heroes_enemy = HeroesInfo(hero_lows, hero_states, 1-player_camp)
        for hero in (self.heroes_our.all + self.heroes_enemy.all):
            self.id2type[hero.info.id] = ('hero', hero.info.config_id)

        ### 处理非英雄信息 ###
        npc_states = frame['npc_states']
        ### 防御塔信息 ###
        self.organs_our = OrgansInfo(npc_states, player_camp)
        self.organs_enemy = OrgansInfo(npc_states, 1-player_camp)
        for organ in (self.organs_our.all + self.organs_enemy.all):
            self.id2type[organ.id] = ('organ', organ.config_id)
        ### 小兵信息 ###
        self.soldiers_our = SoldiersInfo(npc_states, player_camp)
        self.soldiers_enemy = SoldiersInfo(npc_states, 1-player_camp)
        for soldier in (self.soldiers_our.all + self.soldiers_enemy.all):
            self.id2type[soldier.id] = ('soldier', soldier.config_id)
        ### 野怪信息 ###
        self.monsters = MonstersInfo(npc_states, frame['monster_spawn_infos'])
        for monster in self.monsters.all:
            if monster.info is None: continue
            self.id2type[monster.info.id] = ('monster', monster.info.config_id)
        ### 血包信息 ###
        cakes = frame.get('cakes')    # 血包可能没有出现
        self.cake_mid = CakesInfo(cakes, -1)
        self.cakes_our = CakesInfo(cakes, player_camp)
        self.cakes_enemy = CakesInfo(cakes, 1-player_camp)
        self.cakes_all = [self.cake_mid, self.cakes_our, self.cakes_enemy]
        ### 子弹信息 ###
        bullets = frame.get('bullets')    # 子弹可能没有出现
        self.bullets_our = BulletsInfo(bullets, player_camp, self.id2type)
        self.bullets_enemy = BulletsInfo(bullets, 1-player_camp, self.id2type)
        # TODO: frame_action 死亡事件 (补野怪, 补兵, 杀死英雄)
        self.deads = DeadsInfo(frame['frame_action'].get('dead_action', []))    # 死亡事件

class HeroesInfo:
    """按照action targets中的config_id从小到大的顺序, 维护all列表"""
    hero_type2config_id = {
        'adc': 132,  # 射手: 马可波罗
        'mid': 141,  # 法师: 貂蝉
        'jgl': 193,  # 打野: 凯
    }
    def __init__(self, hero_lows, hero_states, camp):
        self.adc = HeroInfo(hero_lows, hero_states, camp, self.hero_type2config_id['adc'])
        self.mid = HeroInfo(hero_lows, hero_states, camp, self.hero_type2config_id['mid'])
        self.jgl = HeroInfo(hero_lows, hero_states, camp, self.hero_type2config_id['jgl'])
        # 按config_id升序加入到all中
        self.all = [self.adc, self.mid, self.jgl]
        self.ai = []  # 当前的AI队友
        for hero in self.all:
            if hero.is_ai:
                self.ai.append(hero)

class HeroInfo:
    """
    通过camp, config_id找到对应阵营英雄的如下信息:
    state_dicts[0/1]['heroes']列表取出对应的底层信息(img_feature, legal_action, sub_action_mask, rewards)
    state_dicts[0/1]['frame_state']['hero_states']列表取出对应的HeroState
    """
    def __init__(self, hero_lows, hero_states, camp, config_id):
        ### heroes列表中底层信息 ###
        self.hero_low = None
        for low in hero_lows:
            if low['camp'] - 1 == camp and low['config_id'] == config_id:
                self.hero_low = low
        # assert player_camp != camp or self.hero_low is not None  # 我方的hero 底层信息必须存在 (有人机队友时不一定存在)
        l = self.hero_low
        self.is_ai = False
        if player_camp == camp and l is None:  # 我方阵营的AI
            self.is_ai = True
        if l is not None:
            self.img_feature = l['feature']  # 展平后英雄周围的图像特征 (6*17*17=1734)
            # 全体合法动作 button, move, offset_x/z, button*targets, 由于targets选择和button有关因此是一个(13, 39)的矩阵
            self.legal_action = l['legal_action']  # 13+25+42*2+13*39=629
            if len(self.legal_action) and GameConfig.debug_agent:  # 如果是debug且legal_action存在, 对其进行划分
                cum_label_sizes = np.cumsum(Config.HERO_LABEL_SIZE_LIST[:-1])
                self.legal_actions = np.split(self.legal_action, cum_label_sizes)  # [(13,), (25,), (42,)*2, (13*39,)]
                self.legal_actions[-1] = self.legal_actions[-1].reshape(13, 39)
            else:  # 如果是eval状态时, legal_action可能是[], 即无法操控, train_workflow不会进行预测
                self.legal_actions = []
            self.sub_action_mask = l['sub_action_mask']  # 第一维动作对整个动作的mask shape=(13, 5)
        else:  # 当验证时可能存在人机队友, 无法获取hero_low, 也不受控制, 随便补全即可
            self.img_feature = [0] * 1734
            self.legal_action = [0] * 629
            self.sub_action_mask = [[0] * 5 for _ in range(13)]

        ### hero_states列表中英雄信息 ###
        self.hero_state = None
        for s in hero_states:
            if int(s['camp']) - 1 == camp and s['config_id'] == config_id:
                self.hero_state = s
        assert self.hero_state is not None
        s = self.hero_state
        self.player_id: int = s['player_id']  # 玩家编号(控制该英雄的玩家)
        self.info = ActorInfo(s)  # 角色
        self.skill = SkillInfo(s['skill_state'])  # 技能
        self.equip_state = s['equip_state']  # 装备(未解包)
        # self.buff_state = s['buff_state']  # buff(未解包)与ActorInfo中的buff一模一样, 跳过
        self.level = s['level']  # 英雄等级
        self.exp = s['exp']  # 当前经验值(累计经验值需要加上之前等级的)
        self.money = s['money']  # 当前金币(不是总金币)
        self.money_total = s['money_cnt']  # 总金币
        self.revive_time = s['revive_time']  # 复活时间
        self.kda = [s['kill_cnt'], s['dead_cnt'], s['assist_cnt']]
        self.hurt_total = s['total_hurt']  # 总输出
        self.hurt_hero_total = s['total_hurt_to_hero']  # 对英雄总输出
        self.be_hurt_total = s['total_be_hurt_by_hero']  # 承受英雄总伤害
        self.flag_in_grass = s['is_in_grass']  # 是否在草丛中
        self.passive_skill = s.get('passive_skill')  # 被动技能的详细信息应该都在buff_state中, 因此不再处理

class ActorInfo:
    """处理actor_state信息"""
    def __init__(self, actor_state):
        s = self.actor_state = actor_state
        self.config_id: int = s['config_id']  # 如果是英雄, 则是英雄编号
        self.id: int = s['runtime_id']  # 唯一id
        self.type: List[str] = [s['actor_type'], s['sub_type']]
        self.camp = s['camp'] - 1
        self.behave: int = s['behav_mode']  # 当前执行的行为
        self.position = cvt_position(s['location'])  # 位置
        self.forward = cvt_position(s['forward'])  # 朝向
        self.hp = s['hp']  # 当前生命值
        self.hp_max = s['max_hp']  # 最大生命值
        ### 数值信息提取 ###
        self.ep = s['ep']  # 当前法力值
        self.ep_max = s['max_ep']  # 当前法力值
        self.hp_recover = s['hp_recover']  # 生命恢复量
        self.ep_recover = s['ep_recover']  # 法术恢复量
        self.phy_atk = s['phy_atk']  # 物理攻击
        self.phy_def = s['phy_def']  # 物理防御
        self.mgc_atk = s['mgc_atk']  # 法术攻击
        self.mgc_def = s['mgc_def']  # 法术防御
        self.mov_spd = s['mov_spd']  # 移动速度
        self.atk_spd = s['atk_spd']  # 攻击速度
        self.phy_armor_hurt = s['phy_armor_hurt']  # 物理穿甲
        self.mgc_armor_hurt = s['mgc_armor_hurt']  # 法术穿甲
        self.crit_rate = s['crit_rate']  # 暴击率
        self.crit_effe = s['crit_effe']  # 暴击效果
        self.phy_vamp = s['phy_vamp']  # 物理吸血
        self.mgc_vamp = s['mgc_vamp']  # 法术吸血
        self.cd_reduce = s['cd_reduce']  # cd缩减
        self.ctrl_reduce = s['ctrl_reduce']  # 韧性

        self.attack_range = s['attack_range']  # 攻击范围
        self.attack_target = s['attack_target']  # 攻击目标编号 (0为没有目标)
        self.kill_bonus = s['kill_income']  # 被击杀奖励
        self.visible: bool = s['camp_visible'][player_camp]  # 是否可以被我方看见
        self.sight_range = s['sight_area']  # 视野范围
        
        # 只能从蓝方阵营才能看到双方英雄的HitTargetInfo信息 (TODO: 不确定)
        self.hit_target_infos = [HitTargetInfo(x) for x in s.get('hit_target_info', [])]
        # buff configId: 133001(从头开始就有), 90015(可能是泉水回血)
        self.buff_state = s['buff_state']  # buff状态信息 (TODO: 具体内容需调试)
        self.buff = BuffInfo(self.buff_state)  # buff信息

class SkillInfo:
    """处理skill_state信息"""
    def __init__(self, skill_state):
        self.skill_state = skill_state
        slots = self.skill_state['slot_states']
        self.noraml_attack = SlotInfo(slots[0]) # 普攻
        self.first = SlotInfo(slots[1])         # 一技能
        self.second = SlotInfo(slots[2])        # 二技能
        self.thrid = SlotInfo(slots[3])         # 三技能
        self.recover = SlotInfo(slots[4])       # 恢复
        self.summoner = SlotInfo(slots[5])         # 召唤师技能 (闪现: 80115, 惩戒: 80104)

class SlotInfo:
    """slot_states列表中的每个元素, 每一个可用按钮"""
    def __init__(self, slot_state):
        s = self.slot_state = slot_state
        self.config_id = s['configId']
        self.slot_type = s['slot_type']    # 技能名称 "SLOT_SKILL_x" (0~5)
        self.level = s['level']    # 技能等级 (如果是技能)
        self.usable = s['usable']    # 是否可用
        self.cd = s['cooldown']    # 冷却 (单位: ms)
        self.cd_max = s['cooldown_max']    # 最大冷却时间 (单位: ms)
        self.count = s['usedTimes']    # 使用次数
        self.hit_hero_count = s['hitHeroTimes']    # 打中对方英雄次数
        self.flag_used = s['succUsedInFrame']    # 当前帧成功使用

class OrgansInfo:
    """npc_states中找到对应阵营的防御塔信息"""
    organ_type2config_ids = {  # 蓝/红防御塔编号
        'sub_tower1': [66, 70],  # 一塔
        'sub_tower2': [67, 71],  # 二塔
        'crystal': [68, 72],     # 水晶
        'spring': [42, 43],      # 泉水
    }
    sub_tower1: ActorInfo
    sub_tower2: ActorInfo
    crystal: ActorInfo
    spring: ActorInfo

    def __init__(self, npc_states, camp):
        self.all: List[ActorInfo] = []
        for s in npc_states:
            if s['actor_type'] != ACTOR_TYPE2ID['ACTOR_ORGAN']: continue
            if s['camp'] - 1 != camp: continue
            for tower_name, config_ids in self.organ_type2config_ids.items():
                if s['config_id'] == config_ids[camp]:
                    tower_info = ActorInfo(s)
                    self.__setattr__(tower_name, tower_info)
                    self.all.append(tower_info)
                    break

class SoldiersInfo:
    """npc_states中找到对应阵营的小兵信息"""
    soldier_type2config_ids = {  # 蓝/红兵种编号
        'close': [16, 19],  # 近战
        'remote': [17, 20], # 远程
        'car': [18, 21],    # 炮车
        'super': [22, 23],  # 超级兵
    }
    def __init__(self, npc_states, camp):
        self.close: List[ActorInfo] = []
        self.remote: List[ActorInfo] = []
        self.car: List[ActorInfo] = []
        self.super: List[ActorInfo] = []
        self.all: List[ActorInfo] = []  # runtime_id升序排序
        for s in npc_states:
            if s['actor_type'] != ACTOR_TYPE2ID['ACTOR_MONSTER']: continue
            if s['sub_type'] != ACTOR_SUB_TYPE2ID['ACTOR_SUB_SOLDIER']: continue
            if s['camp'] - 1 != camp: continue
            for soldier_name, config_ids in self.soldier_type2config_ids.items():
                if s['config_id'] == config_ids[camp]:
                    soldier_info = ActorInfo(s)
                    self.__getattribute__(soldier_name).append(soldier_info)
                    self.all.append(soldier_info)
                    break
        self.all = sorted(self.all, key=lambda x: x.id)

class MonstersInfo:
    """处理所有野怪信息及剩余生成时间, 按照targets顺序 (多个大/小魔种弓手不堆叠, 在网络处理时max合并特征)"""
    config_id2idx = {  # 单方的野怪及索引, 2维分别为我/敌方野怪(靠近水晶更近判断), 1维为中轴线上野怪
        49: (0, 1),     # 猩红石像
        30: (2, 3),     # 大魔种先锋
        31: (4, 5),     # 小魔种先锋
        32: (6, 8),     # 大魔种弓手x2
        33: (10, 12),   # 小魔种弓手x2
        42: (14, 15),   # 大白尾鹿
        43: (16, 17),   # 小白尾鹿
        44: (18, 19),   # 大暗夜狼
        45: (20, 21),   # 小暗夜狼
        59: (22,),      # 宝物盗贼
        122: (23,),     # 暴君
    }
    archer_split_x = [-24850, 25065]  # 蓝/红分割魔种弓手的x界限
    has_small_monster = [30, 32, 42, 44]  # 带有小野怪的大野怪config_id
    def __init__(self, npc_states, monster_spawn_infos):
        comp_sign = 1 if player_camp == 0 else -1  # 野怪x轴*comp_sign>0, 则为敌方
        monster_dict_infos: Dict[tuple, dict] = {}  # {(config_id, sub_id, is_enemy): {'spawn_timer': ..., 'actor_state': ...}}

        def update_moster_dict(config_id: int, x: int, data: dict, update_small_monster: bool):
            """通过config_id位置x来找到怪物所属的方向, 并更新data (spawn_timer或actor_state)"""
            sub_id = 0
            is_enemy = int(x * comp_sign > 0) if len(self.config_id2idx[config_id]) == 2 else 0
            if config_id in [32, 33]:  # 蓝/红魔种弓手需要区分位置
                sub_id = int(x > self.archer_split_x[int(x>0)])
            key = (config_id, sub_id, is_enemy)
            if key not in monster_dict_infos:
                monster_dict_infos[key] = data
            else:
                monster_dict_infos[key].update(data)

            # 在spawn_timer中小怪物生成时间从大怪物获取
            if config_id in self.has_small_monster and update_small_monster:
                small_config_id = config_id + 1
                monster_dict_infos[(small_config_id, sub_id, is_enemy)] = data.copy()

        for info in monster_spawn_infos:
            data = {'spawn_timer': info['spawn_timer']}
            update_moster_dict(info['monster_id'], info['born_pos_x'], data, True)

        for s in npc_states:
            if s['actor_type'] != ACTOR_TYPE2ID['ACTOR_MONSTER']: continue
            config_id = s['config_id']
            if config_id in self.config_id2idx:
                data = {'actor_state': s}
                update_moster_dict(config_id, s['location']['x'], data, False)
        
        self.all: List[MonsterInfo] = [None] * 24
        for (config_id, sub_id, is_enemy), val in monster_dict_infos.items():
            self.all[self.config_id2idx[config_id][is_enemy]+sub_id] = MonsterInfo(**val)

class MonsterInfo:
    """处理单个野怪信息"""
    def __init__(self, actor_state=None, spawn_timer=None):
        # print(actor_state, spawn_timer)
        self.spwan_timer = spawn_timer  # 出现剩余时间 (单位: ms)
        self.spwan_timer_sec = spawn_timer / 1000  # 出现剩余时间 (单位: s)
        self.info = None
        if actor_state is not None:
            self.info = ActorInfo(actor_state)

class CakesInfo:
    """cakes中找到对应阵营的血包信息"""
    cake_type2config_ids = {
        'mid_cake': [102,],   # 中场加速buff
        'cake1': [103, 105],  # 蓝/红方一塔血包
        'cake2': [104, 106],  # 蓝/红方二塔血包
    }
    def __init__(self, cakes, camp):
        """camp=[-1, 0, 1] 中间, 蓝方, 红方血包"""
        self.cake1: CakeInfo = None  # 一塔血包/中间血包
        self.cake2: CakeInfo = None  # 二塔血包

        # 即使没有cake也要存储cake对应config_id, 便于obs处理
        self.cake1_config_id = self.cake2_config_id = 0, 0
        if camp == -1:
            self.cake1_config_id = self.cake_type2config_ids['mid_cake'][0]
        else:
            self.cake1_config_id = self.cake_type2config_ids['cake1'][camp]
            self.cake2_config_id = self.cake_type2config_ids['cake2'][camp]

        if cakes is None: return
        for cake in cakes:
            config_id = cake['configId']
            if config_id in self.cake_type2config_ids['mid_cake'] and camp == -1:  # 中间血包
                self.cake1 = CakeInfo(cake, camp)
                break
            camp_ = int(cake['collider']['location']['x'] > 0)
            if camp != camp_: continue
            if config_id in self.cake_type2config_ids['cake1']:
                self.cake1 = CakeInfo(cake, camp)
            if config_id in self.cake_type2config_ids['cake2']:
                self.cake2 = CakeInfo(cake, camp)

class CakeInfo:
    """cake信息"""
    def __init__(self, cake, camp):
        self.position = cvt_position(cake['collider']['location'])
        self.config_id = cake['configId']
        self.camp = camp

class BulletsInfo:
    """bullets中找到对应阵营的子弹信息"""
    def __init__(self, bullets, camp, id2type):
        self.id2type = id2type
        self.soldier: List[BulletInfo] = []    # 小兵子弹
        self.hero: List[BulletInfo] = []    # 英雄子弹
        self.organ: List[BulletInfo] = []    # 防御塔子弹
        self.all = []    # 全部信息
        # TODO: 找到更多子弹信息, 英雄普攻子弹, 技能子弹, 防御塔子弹
        if bullets is None: return
        for bullet in bullets:
            if bullet['camp'] - 1 != camp: continue
            source = bullet['source_actor']
            if source not in self.id2type:
                ## print(f"{'='*30}[WARNING] id={source} never seen it before ids={self.id2type.keys()}, skip it!{'='*30}")
                # raise Exception("[ERROR] Bullets key not found!")
                continue
            type, config_id = self.id2type[source]
            info = BulletInfo(bullet, type, config_id)
            if type == 'soldier':
                self.soldier.append(info)
            if type == 'hero':
                self.hero.append(info)
            if type == 'organ':
                self.organ.append(info)
        for l in [self.soldier, self.hero, self.organ]:
            self.all.extend(l)

class BulletInfo:
    """bullets中每个元素的信息"""
    def __init__(self, bullet, type, config_id):
        self.type = type  # 发出者类型 hero, soldier, organ, monster
        self.config_id = config_id  # 发出者config_id
        self.id = bullet['runtime_id']  # id编号
        self.source_id = bullet['source_actor']  # 发射子弹的对象id
        self.camp = bullet['camp'] - 1  # 0/1 蓝方/红方
        self.slot_type = bullet['slot_type']  # 由发射对象的哪个按钮产生的 SLOT_SKILL_VALID, SLOT_SKILL_0~6
        self.skill_id = bullet['skill_id']    # 所属技能 (无用, 一直是0)
        self.position = cvt_position(bullet['location'])

class DeadsInfo:
    """frame_action中的dead_action列表进行分类解包 (List[DeadAction])"""
    def __init__(self, deads):
        self.soldiers: List[DeadInfo] = []  # 士兵死亡
        self.organs: List[DeadInfo] = []  # 防御塔死亡
        self.heroes: List[DeadInfo] = []  # 英雄死亡
        self.monsters: List[DeadInfo] = []  # 野怪死亡
        self.all = []  # 全部信息
        for dead in deads:
            tmp = DeadInfo(dead)
            if tmp.death.type[1] == 'ACTOR_SUB_SOLDIER':
                self.soldiers.append(tmp)
            if tmp.death.type[0] == 'ACTOR_ORGAN':
                self.organs.append(tmp)
            if tmp.death.type[0] == 'ACTOR_HERO':
                self.heroes.append(tmp)
            if tmp.death.config_id in GameConfig.MONSTER_CONFIG_IDS:
                self.monsters.append(tmp)
        for l in [self.soldiers, self.heroes, self.organs, self.monsters]:
            self.all.extend(l)

class DeadInfo:
    """对dead_action中每个元素进行解包 (DeadAction)"""
    def __init__(self, dead):
        self.death = ActionActorInfo(dead['death'])  # 死亡者
        self.killer = ActionActorInfo(dead['killer'])  # 击杀者
        # TODO: 助攻 assist_set: 本任务可以忽略

class ActionActorInfo:
    """对dead_action进行解包 (ActionActorInfo)"""
    def __init__(self, info):
        self.config_id = info['config_id']
        self.id = info['runtime_id']
        self.type: List[str] = [info['actor_type'], info['sub_type']]
        self.camp = info['camp'] - 1
        self.hurt_list = info.get('single_hurt_list', [])
        self.hurt_summary = HurtSummary(self.hurt_list)

class HurtSummary:
    """对dead_action中的single_hurt_list按照runtime_id对hurt_val进行总和"""
    def __init__(self, hurt_list):
        self.id2hurt: Dict[int, int] = defaultdict(int)
        self.total_hurt = 0
        for info in hurt_list:
            id = info['runtime_id']
            hurt_val = info['hurt_info']['hurt_val']
            self.id2hurt[id] += hurt_val
            self.total_hurt += hurt_val

class BuffInfo:
    """对actor_state中的buff_state进行解包 (BuffState)"""
    def __init__(self, buff_state):
        self.skills: List[BuffSkillInfo] = []  # buff组
        self.skill_ids: List[int] = []  # buff_config_id组
        self.marks: List[BuffMarkInfo] = []    # 印记组
        self.marks_ids: List[int] = []  # mark_id组
        self.marks_layers: List[int] = []  # mark_layer组
        for s in buff_state.get('buff_skills', []):
            self.skills.append(BuffSkillInfo(s))
            self.skill_ids.append(self.skills[-1].id)
        for s in buff_state.get('buff_marks', []):
            self.marks.append(BuffMarkInfo(s))
            self.marks_ids.append(self.marks[-1].id)
            self.marks_layers.append(self.marks[-1].layer)

class BuffSkillInfo:
    """对buff_state中的buff_skills进行解包 (BuffSkillState)"""
    def __init__(self, buff_skill):
        s = buff_skill
        self.id = s['configId']    # 配置id
        self.start_time: str = s['startTime']    # 开始时间 (C中的uint64)
        self.times = s['times']    # 生效次数 (好像没什么意义)
        self.buff_skill_id = self.id

class BuffMarkInfo:
    """对buff_state中的buff_marks进行解包 (BuffMarkState)"""
    def __init__(self, buff_mark):
        s = buff_mark
        self.actor_id = s['origin_actorId']    # 施放者id
        self.id = s['configId']    # 配置id
        self.layer = s['layer']    # 层数
        self.buff_mark_id = self.id

class HitTargetInfo:
    """对hit_target_info中每个元素解包"""
    def __init__(self, info):
        self.hit_target = info['hit_target']    # 命中目标的id
        self.skill_id = info['skill_id']    # 技能ID
        self.slot_type = info['slot_type']    # 槽编号 (SLOT_SKILL_[0,1,2,3] 判断是0,1,2,3分别表示普攻, 1,2,3技能)

def cvt_position(d: dict):
    """处理location信息中的x坐标, 并处理无法看见的填充值"""
    flags = [-1, 1] if inverse_position else [1, 1]
    fn = lambda x, flag: Info.UNSEEN_PADDING if x == 100000 else flag * x
    return [fn(d[i], flag) for i, flag in zip(['x', 'z'], flags)]

from agent_ppo.utils import show_iter
SHOW_SKIP_KEYS = ['state_dict', 'legal_action', 'reward',
'frame_state', 'actor_state', 'hero_state', 'skill_state',
'slot_state', 'equip_state', 'buff_state',
'values', 'logger']
def info2dict(info: Info, skip_keys=True, keys=SHOW_SKIP_KEYS, depth=0, show=False):
    """将Info中的信息进行简化, 跳过不重要信息, 并可转为str输出出来
    Args:
        info: 待显示的Info
        skip_keys: 是否跳过SHOW_SKIP_KEYS中的key
        depth: 当前递归深度
        show: 是否直接print输出结果
    Returns: (递归第一层)
        d: Info化简后的字典
        s: 可用于打印的str
    """
    d = info
    if hasattr(info, '__dict__'):    # 如果是class
        d = {}
        for key, value in info.__dict__.items():
            if skip_keys and key in keys: continue
            if hasattr(value, '__dict__') or isinstance(value, list):
                d[key] = info2dict(value, skip_keys, keys, depth+1)
            else:
                d[key] = value
    if isinstance(info, list):    # 如果是list
        d = []
        for i in info:
            d.append(info2dict(i, skip_keys, keys, depth+1))
    if depth > 0: return d
    s = show_iter(d)
    if show: print(s)
    return d, s

if __name__ == '__main__':
    import json, time
    from agent_ppo.utils.dfs_iterable_struct import dfs_iter_apply_fn
    # with open("/data/projects/hok3v3_collaboration/agent_ppo/debug/frames/7.json", 'r') as file:
    # with open("/data/projects/hok3v3_collaboration/agent_ppo/debug/important_frames/start_cake/913.json", 'r') as file:
    # with open("/data/projects/hok3v3_collaboration/agent_ppo/debug/frames/9067.json", 'r') as file:
    # with open("/data/projects/hok3v3_collaboration/agent_ppo/debug/important_frames/start_archer_monster/307.json", 'r') as file:
    # with open("/data/projects/hok3v3_collaboration/agent_ppo/debug/important_frames/baojun_and_hexie/1903.json", 'r') as file:
    # with open("/data/projects/hok3v3_collaboration/agent_ppo/debug/frames/523.json", 'r') as file:
    with open("/data/projects/hok3v3_collaboration/agent_ppo/debug/important_frames/baojun_dead/2137.json", 'r') as file:
        state_dicts = json.load(file)

    start_time = time.time()
    info = Info(state_dicts[0])
    """ 测试marks """
    def fn(x, key, passby: dict):
        if key == 'marks':
            # print(x)
            for mark in x:
                passby.add((mark['buff_mark_id'], mark['layer']))
    buffs = set()
    dfs_iter_apply_fn(info2dict(info, skip_keys=False)[0], fn, only_dict=False, input_key=True, only_leaf=False, passby=buffs)
    print(buffs)
    """ 调试hero """
    adc, mid, jgl = info.heroes_our.adc, info.heroes_our.mid, info.heroes_our.jgl
    # for x in [adc, mid, jgl]:
    #     print(x.info.position, x.info.hp, x.info.hp_max)
    # print(np.array(info.heroes_our.adc.sub_action_mask))
    """ 调试cakes """
    # print(info.cake_mid.cake1.position)
    # print(info.cakes_our.cake1, info.cakes_our.cake2)
    # print(info.cakes_enemy.cake1.position, info.cakes_enemy.cake2.position)
    """ 调试monsters """
    for i, monster in enumerate(info.monsters.all):
        if monster.info is None: continue
        print(i, monster.info.config_id, monster.info.position)
    print(f"time used: {time.time() - start_time:.6f} sec")

    start_time = time.time()
    info = Info(state_dicts[1])
    """ 调试cakes """
    # print(info.cake_mid.cake1.position)
    # print(info.cakes_our.cake1.position, info.cakes_our.cake2.position)
    # print(info.cakes_enemy.cake1, info.cakes_enemy.cake2)
    """ 调试monster """
    for i, monster in enumerate(info.monsters.all):
        if monster.info is None: continue
        print(i, monster.info.config_id, monster.info.position)
    # for soldier in info.soldiers_enemy.all:
    #     print(soldier.config_id, soldier.id)
    """ 调试hero """
    # print(info.heroes_our.adc.info.position)
    # print(info.heroes_our.mid.info.position)
    # print(info.heroes_our.jgl.info.position)
    # print(info.heroes_enemy.adc.info.position)
    print(f"time used: {time.time() - start_time:.6f} sec")
    # reward = reward_manager.result(info, info.hero_our.info.hit_target_infos)
    # state_dicts['1']['reward'] = reward
    # info.update(state_dicts['1'])
    # print(info.sub_action_mask, info.sub_action_mask.shape)
    """ 调试hurt summary """
    for monster in info.deads.monsters:
        print(monster.death.hurt_summary.id2hurt)
        print(monster.killer.hurt_summary.id2hurt)
    exit()
    # print(info.hero_our.info.position)
    # print(info.hero_our.info.forward)
    # print(info.soldiers_our.close)
    # print(info.soldiers_our.remote)
    # print(info.soldiers_enemy)
    # info = Info(None, state_dicts['1'])
    # print(info.soldiers_our.close)
    # print(info.soldiers_our.remote)
    # print(info.hero_our.info.position)
    # print(info.hero_our.info.forward)
    info2dict(info, show=True)
    # info2dict(info.legal_actions, show=True)
    ### 查看hit_target_info是否出现 ###
    def fn(x, key, passby: list):
        if key == 'hit_target_infos' and len(x):
            passby.append([(info.id2type[i['hit_target']], i['slot_type']) for i in x])
    tmp = []
    dfs_iter_apply_fn(info2dict(info)[0], fn, only_dict=True, input_key=True, passby=tmp, only_leaf=False)
    if len(tmp):
        print(f"hit_target_info={tmp}")
    exit()
    ### 统计有多少种buff ###
    def fn(x, key, passby: list):
        if key == 'buff_state' and len(x):
            passby.append(x)
    buff_list = []
    dfs_iter_apply_fn(info2dict(info)[0], fn, only_dict=False, input_key=True, passby=buff_list, only_leaf=False)
    print(buff_list)

    ### 统计分类buff ###
    buff_list = {'skills': set(), 'marks': set()}
    def fn(x, key, passby: dict):
        if key == 'buff_skill_id': passby['skills'].add(x)
        if key == 'buff_mark_id': passby['marks'].add(x)
    dfs_iter_apply_fn(info2dict(info, skip_keys=False)[0], fn, only_dict=False, input_key=True, passby=buff_list)
    print(buff_list)

    ### 统计共有多少种behave ###
    def fn(x, key, passby: list):
        if key == 'behave':
            passby.append(x)
    passby = []
    with open("test.yaml", 'w') as file:
        file.write(info2dict(info)[1])
    dfs_iter_apply_fn(info2dict(info, skip_keys=False)[0], fn, only_dict=False, input_key=True, passby=passby)
    behaves = set()
    behaves = behaves.union(passby)
    print(behaves)

    print(len(info.deads.all))
    frame_state = state_dicts['1']['frame_state']
    key = 'frame_action'
    if key not in frame_state: exit()
    info = frame_state[key]
    if key == 'frame_action':
        key = 'dead_action'
        info = info.get(key)
        if info is None: exit()
    if len(info) == 0: exit()
    print(json.dumps(info, indent=2))
