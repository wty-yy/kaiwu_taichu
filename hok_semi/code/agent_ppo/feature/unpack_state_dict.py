"""
Author: Tianyang Wu

对环境返回的state_dicts进行解包, 转为易用的类形式,
从属性中直接获取相关信息值

UPDATE:
1. 第一版为2024年比赛使用
2. 2026年更新ActorInfo不再定义, 直接从HeroState和NpcState中获取
3. camp从str变为int {1, 2, TODO: 河道蟹中立阵营是什么}
4. 所有的str变量都变成int索引了, 例如actor_type和actor_sub_type都从str变为int索引了, 需建立映射关系

第一次出现时间
river_crab: frame=920, time=30.7s
cake: frame=1778, time=59.3s
car: frame=6254, time=208.5s
河蟹复活时间: 
river crab: 复活时间1878帧, 1min 2s, 
河蟹第二次死亡有102帧, 3s多处于'State_Dead'状态, 然后出现在dead_action中 (WHY?)

behave包含
UPDATE 2026: 现在全变成索引了, 完全不知道和之前这些字符串的关系是什么了, 测试中得到的behaves有{0, 1, 2, 4, 5, 9, 10, 27}
[
    'State_Dead': 阵亡时, (单位死亡后会一直处于该状态)
    'State_Idle': 空闲 (原地不动, 或者在视野外),
    'Direction_Move': 移动,
    'State_GameOver': 游戏终止, (这个状态无关紧要)
    'Attack_Move': 移动攻击, (防御塔一直处于该状态), 5
    'Normal_Attack': 普通攻击,
    'State_Revive': 恢复中 (在泉水里回血回蓝)
    'State_Auto': 自动状态 (只有河蟹具有这个状态信息, 表示自动移动)
    'Attack_Path': 小兵在攻击轨迹上
    'State_Born': 河蟹出现时候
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
一些未知buff (9,):
90110, 911220, 911290, 914110, 914210, 914211, 914250, 167600, 167602

英雄的buff编号规律:
    前三位是英雄的id, 112, 133分别为鲁班, 狄仁杰
    第四位如果是0~3则表示被动,1,2,3技能的buff

对应英雄的buff_skills和buff_marks有如下这些
鲁班相关:
buff_skills (17,):
112000, 112001, 112010, 112015, 112020, 112025, 112030, 112035,
112040, 112041, 112043, 112044, 112045, 112046, 112047, 112048,
112890

buff_marks及其对应层数 (0,)
无

狄仁杰相关: 
buff_skills (11,):
133000, 133001, 133010, 133011, 133020, 133090,
133100,
133250, 133260,
133950, 133951
buff_marks (0,):
无

hit_target_info:
游戏开始158 (5s)内会发现每个英雄自身会以自己为target产生slot_id=SLOT_SKILL_VALID的攻击, 不清楚是什么东西, 也可能是开始时泉水的回血?
从蓝色方阵营视角可以看到双方英雄对对方阵营单位的攻击信息, 包含小兵, 英雄, 防御塔的所有攻击信息
因此要判断当前英雄攻击的英雄, 防御塔的奖励需要从蓝方阵营的info.hero_enemy.info.hit_target_infos中查看每个hit_target_info,
通过id2type[hit_target_info.hit_target]转化为'hero', 'soldier', 'organ', 'crab'

防御塔:
子弹信息
    防御塔的子弹信息为来源为防御塔的id, slot_type="SLOT_SKILL_0"
攻击目标
    通过ActorState中的attack_target确定攻击目标的runtime_id, 在通过id2type找到对应的类别
"""
from typing import List
import json
import numpy as np
from agent_ppo.conf.conf import Config, GameConfig

inverse_position = False        # 是否翻转红色方阵营位置

ACTOR_TYPE2IDX = {
    'HERO': 0,      # 英雄
    'MONSTER': 1,   # 野怪
    'ORGAN': 2,     # 机关 (防御塔/水晶)
    'BULLET': 3,    # 子弹
    'SHENFU': 4,    # 神符
}

ACTOR_SUB_TYPE2IDX = {
    'SOLDIER': 11,       # 小兵
    'TOWER_SPRING': 23, # 泉水
    'TOWER': 21,        # 普通防御塔
    'CRYSTAL': 24,      # 基地水晶
}

class Info:
    UNSEEN_PADDING = 100000     # 对无法看到位置的填充值 (与默认填充值保持一致)
    """将环境返回信息进行解包(将key转化为属性)
    Args:
        state_dict: [dict] 环境返回的某一方信息state_dicts[0/1], 2025,26年版本叫observation
        reverse_camp1: [bool] 是否将红色方阵营获得的所有位置及朝向进行反转

    由于bullet可能是由当前不在视野中的单位发出的, 但是之前见过,
    因此需要记录下当前全部的id类型, 使用id2type进行记忆
    """
    def __init__(self, state_dict=None, reverse_camp1=True):
        # 将能够发子弹的id与类别进行对应
        # 类别包含hero, organ, soldier, crab (用于子弹从属, 攻击目标判定)
        self.id2type = {}
        self.state_dict = state_dict
        self.reverse_camp1 = reverse_camp1
        if state_dict is not None:
            self.update(state_dict)
    
    def reset(self):
        self.id2type = {}
    
    def update(self, state_dict: dict):
        s = self.state_dict = state_dict
        self.player_id = s['player_id']     # 玩家编号(用于确定使用的英雄)
        self.player_camp = s['camp'] - 1    # 0/1 蓝方/红方

        ### 将红色方阵营所有位置及方向进行反转 ###
        global inverse_position
        inverse_position = (self.player_camp == 1 and self.reverse_camp1)

        self.legal_action = s['legal_action']   # 全体合法动作 12+16*4+12*9 (最后一维由于与第一维相关, 因此是一个(12, 9)的矩阵)
        if len(self.legal_action) and GameConfig.DEBUG_AGENT:  # 如果是debug且legal_action存在, 对其进行划分
            cum_label_sizes = np.cumsum(Config.LABEL_SIZE_LIST[:-1])
            self.legal_actions = np.split(self.legal_action, cum_label_sizes)  # [(12,), (16,)*4, (12*9,)]
            self.legal_actions[-1] = self.legal_actions[-1].reshape(12, 9)
        else:  # 如果是eval状态时, legal_action可能是[], 即无法操控, train_workflow不会进行预测
            self.legal_actions = []
        self.sub_action_mask = s['sub_action_mask'] # 第一维动作对整个动作的mask shape=(12, 6)
        self.frame_state = frame = s['frame_state'] # 帧内状态信息
        self.n_frame = frame['frame_no']            # 帧数
        self.map_state = frame['map_state']         # True: 已坍塌, False: 未坍塌 (不会使用到)

        ### 解包英雄信息HeroState ###
        hero_states = frame['hero_states']
        self.hero_our = HeroInfo(hero_states, self.player_camp)
        self.hero_enemy = HeroInfo(hero_states, 1-self.player_camp)
        for hero in [self.hero_our, self.hero_enemy]:
            self.id2type[hero.info.id] = 'hero'

        ### 以下处理npc信息 ###
        npc_states = frame['npc_states']
        ### 解包防御塔信息 ###
        self.organ_our = OrganInfo(npc_states, self.player_camp)
        self.organ_enemy = OrganInfo(npc_states, 1-self.player_camp)
        for organ in [self.organ_our, self.organ_enemy]:
            self.id2type[organ.sub_tower.id] = 'organ'
            self.id2type[organ.crystal.id] = 'organ'
            self.id2type[organ.spring.id] = 'organ'
        ### 解包小兵信息 ###
        self.soldiers_our = SoldierInfo(npc_states, self.player_camp)
        self.soldiers_enemy = SoldierInfo(npc_states, 1-self.player_camp)
        for soldiers in [self.soldiers_our, self.soldiers_enemy]:
            for l in [soldiers.close, soldiers.remote, soldiers.car]:
                for s in l: self.id2type[s.id] = 'soldier'
        ### 河蟹信息 ###
        self.river_crab = None
        for s in npc_states:
            if s['config_id'] == 6827:  # 河蟹id
                self.river_crab = ActorInfo(s)
                self.id2type[self.river_crab.id] = 'river_crab'
        ### 血包信息 ###
        cakes = frame.get('cakes')  # 血包可能没有出现
        self.cake_our, self.cake_enemy = None, None
        if cakes is not None:
            self.cake_our = CakeInfo(cakes, self.player_camp)
            self.cake_enemy = CakeInfo(cakes, 1-self.player_camp)
            if self.cake_our.position is None: self.cake_our = None  # 可能没有对应塔后的血包
            if self.cake_enemy.position is None: self.cake_enemy = None
        ### 子弹信息 ###
        bullets = frame.get('bullets')  # 子弹可能没有出现
        self.bullets_our = BulletsInfo(bullets, self.player_camp, self.id2type)
        self.bullets_enemy = BulletsInfo(bullets, 1-self.player_camp, self.id2type)
        # TODO: frame_action 死亡事件 (补河蟹, 补兵, 杀死英雄)
        self.deads = DeadsInfo(frame['frame_action'].get('dead_action', []))  # 死亡事件

class HeroInfo:
    """将state_dicts[0/1]['frame_state']['hero_states']列表取出对应阵营的HeroState"""
    def __init__(self, hero_states, camp):
        self.hero_state = None
        for s in hero_states:
            if s['camp'] - 1 == camp:
                self.hero_state = s
                break
        assert self.hero_state is not None
        s = self.hero_state
        """角色信息"""
        self.info = ActorInfo(s)                    # 角色信息直接从HeroState中获取

        """Hero独有信息 (18个)"""
        self.player_id: int = s['player_id']        # 玩家编号(控制该英雄的玩家)
        self.skill = SkillInfo(s['skill_state'])    # 技能
        self.equip_state = s['equip_state']         # 装备(未解包)
        self.level = s['level']                     # 英雄等级
        self.exp = s['exp']                         # 当前经验值(累计经验值需要加上之前等级的)
        self.money = s['money']                     # 当前金币(不是总金币)
        self.revive_time = s['revive_time']         # 复活时间
        self.kda = [s['kill_cnt'], s['dead_cnt'], s['assist_cnt']]  # KDA
        self.money_total = s['money_cnt']           # 总金币
        self.hurt_total = s['total_hurt']           # 总输出
        self.hurt_hero_total = s['total_hurt_to_hero']  # 对英雄总输出
        self.be_hurt_total = s['total_be_hurt_by_hero'] # 承受英雄总伤害
        self.passive_skill = [PassiveSkill(skill) for skill in s['passive_skill']] # 被动技能列表
        self.real_cmd = s['real_cmd']               # 实际执行指令(未解包)
        self.flag_in_grass = s['is_in_grass']       # 是否在草丛中
        self.take_hurt_infos = s['take_hurt_infos'] # 承受伤害序列(未解包)

class PassiveSkill:
    """处理PassiveSkill单个被动技能"""
    def __init__(self, passive_skill):
        p = self.passive_skill = passive_skill
        self.config_id = p['passive_skillid']   # 被动技能ID
        self.cd = p['cooldown']                 # CD剩余时间

class ActorInfo:
    """处理actor_state信息, 26年从HeroState和NpcState中直接提取"""
    def __init__(self, actor_state):
        s = self.actor_state = actor_state
        """基础信息与基础状态 (8个)"""
        self.config_id: int = s['config_id']        # 如果是英雄, 则是英雄编号
        self.id: int = s['runtime_id']              # 唯一id
        self.type: List[str] = [s['actor_type'], s['sub_type']]
        self.camp = s['camp'] - 1
        self.behave: str = s['behav_mode']          # 当前执行的行为 (现在也是映射关系, 但是无法获取和原来字符串的关系了)
        self.position = cvt_position(s['location']) # 位置
        self.forward = cvt_position(s['forward'])   # 朝向
        """战斗与生存属性 (25个)"""
        self.hp = s['hp']                           # 当前生命值
        self.hp_max = s['max_hp']                   # 最大生命值
        # self.abilities = s['abilites']            # 能力状态 (无法获取)
        self.attack_range = s['attack_range']       # 攻击范围
        self.attack_target = s['attack_target']     # 攻击目标编号 (0为没有目标, 目标为id)
        self.kill_bonus = s['kill_income']          # 被击杀奖励
        self.camp_visible = s['camp_visible']       # 阵营可见
        self.sight_area = s['sight_area']           # 视野范围
        self.phy_atk = s['phy_atk']                 # 物理攻击
        self.phy_def = s['phy_def']                 # 物理防御
        self.mgc_atk = s['mgc_atk']                 # 魔法攻击
        self.mgc_def = s['mgc_def']                 # 魔法防御
        self.mov_spd = s['mov_spd']                 # 移动速度
        self.atk_spd = s['atk_spd']                 # 攻速加成
        self.ep = s['ep']                           # 当前法力值
        self.ep_max = s['max_ep']                   # 最大法力值
        self.hp_recover = s['hp_recover']           # 生命恢复
        self.ep_recover = s['ep_recover']           # 法术恢复量
        self.phy_armor_hurt = s['phy_armor_hurt']   # 物穿
        self.mgc_armor_hurt = s['mgc_armor_hurt']   # 法穿
        self.crit_rate = s['crit_rate']             # 暴击率
        self.crit_effe = s['crit_effe']             # 暴击效果
        self.phy_vamp = s['phy_vamp']               # 物理吸血
        self.mgc_vamp = s['mgc_vamp']               # 魔法吸血
        self.cd_reduce = s['cd_reduce']             # cd缩减
        self.ctrl_reduce = s['ctrl_reduce']         # 韧性

        # TODO: 是否可以看到完整的双方英雄HitTargetInfo信息
        self.hit_target_infos = [HitTargetInfo(x) for x in s.get('hit_target_info', [])]

        # TODO: 调试出当前任务所有可能产生的buff编码
        self.buff_state = s['buff_state']           # buff状态信息
        self.buff = BuffInfo(self.buff_state)       # buff解包信息

        """NPC专属"""
        self.hurt_hero_info = [HurtHeroInfo(info) for info in s.get('hurt_hero_info', [])] # 对英雄造成伤害

class SkillInfo:
    """处理skill_state信息"""
    def __init__(self, skill_state):
        self.skill_state = skill_state
        slots = self.skill_state['slot_states']
        self.noraml_attack = SlotInfo(slots[0])     # 普攻
        self.first = SlotInfo(slots[1])             # 一技能
        self.second = SlotInfo(slots[2])            # 二技能
        self.thrid = SlotInfo(slots[3])             # 三技能
        self.recover = SlotInfo(slots[4])           # 回复
        self.flash = SlotInfo(slots[5])             # 召唤师技能
        self.back = SlotInfo(slots[6])              # 回城

class SlotInfo:
    """slot_states列表中的每个元素, 每一个可用按钮"""
    def __init__(self, slot_state):
        s = self.slot_state = slot_state
        self.config_id = s['configId']      # 配置ID
        self.slot_type = s['slot_type']     # 技能槽类型 (0~6)
        self.level = s['level']             # 技能等级 (如果是技能)
        self.usable = s['usable']           # 是否可用
        self.cd = s['cooldown']             # 冷却 (单位: ms)
        self.cd_max = s['cooldown_max']     # 最大冷却时间 (单位: ms)
        self.count = s['usedTimes']         # 使用次数
        self.hit_hero_count = s['hitHeroTimes'] # 打中对方英雄次数
        self.flag_used = s['succUsedInFrame']   # 当前帧成功使用
        self.next_config_id = s['nextConfigID'] # 多段技能的下一个技能ID
        self.combo_effect_time = s['comboEffectTime']   # 组合技能激活余留时间

class OrganInfo:
    """npc_states中找到对应阵营的防御塔信息"""
    def __init__(self, npc_states, camp):
        for s in npc_states:
            if s['actor_type'] != ACTOR_TYPE2IDX['ORGAN']: continue
            if s['camp'] - 1 != camp: continue
            sub_type = s['sub_type']
            if sub_type == ACTOR_SUB_TYPE2IDX['TOWER']:
                self.sub_tower = ActorInfo(s)
            elif sub_type == ACTOR_SUB_TYPE2IDX['CRYSTAL']:
                self.crystal = ActorInfo(s)
            elif sub_type == ACTOR_SUB_TYPE2IDX['TOWER_SPRING']:
                self.spring = ActorInfo(s)
            
class SoldierInfo:
    """npc_states中找到对应阵营的小兵信息"""
    def __init__(self, npc_states, camp):
        self.close: List[ActorInfo] = []    # 近战小兵
        self.remote: List[ActorInfo] = []   # 远程小兵
        self.car: List[ActorInfo] = []      # 炮车
        self.merge: List[ActorInfo] = []    # 全部信息
        for s in npc_states:
            if s['actor_type'] != ACTOR_TYPE2IDX['MONSTER']: continue
            if s['sub_type'] != ACTOR_SUB_TYPE2IDX['SOLDIER']: continue
            if s['camp'] - 1 != camp: continue
            if s['config_id'] in [6801, 6804]:      # 蓝方/红方近战编号
                self.close.append(ActorInfo(s))
            elif s['config_id'] in [6800, 6803]:    # 蓝方/红方远程编号
                self.remote.append(ActorInfo(s))
            elif s['config_id'] in [6802, 6805]:    # 蓝方/红方炮车编号 (TODO: 检验下是不是炮车)
                self.car.append(ActorInfo(s))
        for l in [self.close, self.remote, self.car]:
            self.merge.extend(l)

class CakeInfo:
    """cakes中找到对应阵营的血包信息"""
    def __init__(self, cakes, camp):
        self.position, self.camp = None, None
        for cake in cakes:
            position = cvt_position(cake['collider']['location'])
            camp_ = int(position[0] > 0)
            if camp == camp_:
                self.position, self.camp = position, camp_

class BulletsInfo:
    """bullets中找到对应阵营的子弹信息"""
    def __init__(self, bullets, camp, id2type):
        self.id2type = id2type
        self.soldier: List[BulletInfo] = [] # 小兵子弹
        self.hero: List[BulletInfo] = []    # 英雄子弹
        self.organ: List[BulletInfo] = []   # 防御塔子弹
        self.merge = []                     # 全部信息
        # TODO: 找到更多子弹信息, 英雄普攻子弹, 技能子弹, 防御塔子弹
        if bullets is None: return
        for bullet in bullets:
            if bullet['camp'] - 1 != camp: continue
            source = bullet['source_actor']
            if source not in self.id2type:
                # logger.info(f"id={source} never seen it before ids={self.id2type.keys()}, skip it!")
                # raise Exception("[ERROR] Bullets key not found!")
                continue
#             assert source in self.id2type, f"[ERROR](Unpack state): \
# source_id: {source} not in {self.id2type=}, \n\n\
# state_dict=\n{json.dumps(state_dict, indent=2)}"
            type = self.id2type[source]
            info = BulletInfo(bullet, type)
            if type == 'soldier':
                self.soldier.append(info)
            if type == 'hero':
                self.hero.append(info)
            if type == 'organ':
                self.organ.append(info)
        for l in [self.soldier, self.hero, self.organ]:
            self.merge.extend(l)

class BulletInfo:
    """bullets中每个元素的信息"""
    def __init__(self, bullet, type):
        self.id = bullet['runtime_id']          # id编号
        self.source_id = bullet['source_actor'] # 发射子弹的对象id
        self.camp = bullet['camp'] - 1          # 0/1 蓝方/红方
        self.slot_type = bullet['slot_type']    # 由发射对象的哪个按钮产生的 0~6
        self.skill_id = bullet['skill_id']      # 所属技能 (无用, 一直是0)
        self.position = cvt_position(bullet['location'])
        self.type = type

class DeadsInfo:
    """frame_action中的dead_action列表进行分类解包 (List[DeadAction])"""
    def __init__(self, deads):
        self.soldier: List[DeadInfo] = []       # 士兵死亡
        self.organ: List[DeadInfo] = []         # 防御塔死亡
        self.hero: List[DeadInfo] = []          # 英雄死亡
        self.river_crab: List[DeadInfo] = []    # 河蟹死亡
        self.merge = []                         # 全部信息
        for dead in deads:
            tmp = DeadInfo(dead)
            if tmp.death.type[0] == ACTOR_TYPE2IDX['MONSTER'] and tmp.death.type[1] == ACTOR_SUB_TYPE2IDX['SOLDIER']:
                self.soldier.append(tmp)
            if tmp.death.type[0] == ACTOR_TYPE2IDX['ORGAN']:
                self.organ.append(tmp)
            if tmp.death.type[0] == ACTOR_TYPE2IDX['HERO']:
                self.hero.append(tmp)
            if tmp.death.config_id == 6827:
                self.river_crab.append(tmp)
        for l in [self.soldier, self.hero, self.organ, self.river_crab]:
            self.merge.extend(l)

class DeadInfo:
    """对dead_action中每个元素进行解包 (DeadAction)"""
    def __init__(self, dead):
        self.death = ActionActorInfo(dead['death'])     # 死亡者
        self.killer = ActionActorInfo(dead['killer'])   # 击杀者
        # TODO: 助攻 assist_set: 本任务可以忽略

class ActionActorInfo:
    """对dead_action进行解包 (ActionActorInfo)"""
    def __init__(self, info):
        self.config_id = info['config_id']          # 配置ID
        self.id = info['runtime_id']                # 对象唯一ID
        self.type: List[str] = [info['actor_type'], info['sub_type']]  # type的索引
        self.camp = info['camp'] - 1                # 阵营
        self.hurt_info = info['hurt_info']          # 伤害信息列表 (不解包)
        self.income_exp = info['income_info']['exp']    # 击杀获得经验
        self.income_money = info['income_info']['money']# 击杀获得金币
        # self.achievement_info  # 多重击杀, 多重死亡等 (无用)
        # self.single_hurt_list  # 单词伤害明细列表 (无用)

class BuffInfo:
    """对actor_state中的buff_state进行解包 (BuffState)"""
    def __init__(self, buff_state):
        self.skills: List[BuffSkillInfo] = []   # buff组
        self.skill_ids: List[int] = []          # buff_config_id组
        self.marks: List[BuffMarkInfo] = []     # 印记组
        self.marks_ids: List[int] = []          # mark_id组
        self.marks_layers: List[int] = []       # mark_layer组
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
        self.id = s['configId']                 # 配置id
        self.start_time: str = s['startTime']   # 开始时间 (C中的uint64)
        self.times = s['times']                 # 生效次数 (好像没什么意义)
        self.buff_skill_id = self.id

class BuffMarkInfo:
    """对buff_state中的buff_marks进行解包 (BuffMarkState)"""
    def __init__(self, buff_mark):
        s = buff_mark
        self.actor_id = s['origin_actorId']     # 施放者id
        self.id = s['configId']                 # 配置id
        self.layer = s['layer']                 # 层数
        self.buff_mark_id = self.id

class HitTargetInfo:
    """对hit_target_info中每个元素解包"""
    def __init__(self, info):
        self.hit_target = info['hit_target']    # 命中目标的id
        self.skill_id = info['skill_id']        # 技能ID
        self.slot_type = info['slot_type']      # 槽编号 ([0,1,2,3] 判断是0,1,2,3分别表示普攻, 1,2,3技能)

class HurtHeroInfo:
    """NPC对英雄造成伤害"""
    def __init__(self, info):
        self.hurt_target = info['hurt_target']  # 受伤英雄的runtime_id
        self.hurt = info['hurt']                # 伤害值

def cvt_position(d: dict):
    """处理location信息中的x, z坐标, 并处理无法看见的填充值"""
    flag = -1 if inverse_position else 1
    fn = lambda x: Info.UNSEEN_PADDING if x == 100000 else flag * x
    return [fn(d[i]) for i in ['x', 'z']]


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
    from ppo.utils.dfs_iterable_struct import dfs_iter_apply_fn
    with open("/data/projects/hok1v1/diy/debug/state_dicts.json", 'r') as file:
    # with open("/data/projects/hok1v1/diy/debug/state_dicts_90.json", 'r') as file:
    # with open("/data/projects/hok1v1/diy/debug/state_dicts_狄仁杰二技能打到多段伤害.json", 'r') as file:
    # with open("/data/projects/hok1v1/diy/debug/state_dicts_268.json", 'r') as file:
        state_dicts = json.load(file)
    from diy.feature.reward_manager import GameRewardManager
    reward_manager = GameRewardManager(None)
    start_time = time.time()
    info = Info(None, state_dicts['0'])
    print(info.hero_our.info.position)
    print(time.time() - start_time)
    start_time = time.time()
    info = Info(None, state_dicts['1'])
    print(info.hero_our.info.position)
    print(time.time() - start_time)
    # reward = reward_manager.result(info, info.hero_our.info.hit_target_infos)
    # state_dicts['1']['reward'] = reward
    # info.update(state_dicts['1'])
    # print(info.sub_action_mask, info.sub_action_mask.shape)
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

    print(len(info.deads.merge))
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
