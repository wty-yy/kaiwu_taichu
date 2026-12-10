"""
Action一个长度为5的列表: (5,), 下面一共有5项, 分别表示action的对应维度上的含义 (1v1为6项, 区别在于move的维度, 1v1为x,z坐标, 3v3用角度一个维度代替)
1. button: (1,) 取值范围 0~12 (后面0/1向量为对应的mask, sub_action_mask)
(这里sub_action_mask是指做了第一维动作后, 整个action的mask就会变成对应的sub_action_mask)
(这里的sub_action_mask对于每个英雄都是固定不变的, 技能释放和该技能是否为指向性技能有关)
    [1. 0. 0. 0. 0.]         0, 1: 无动作
    [1. 1. 0. 0. 0.]         2: 移动
    [1. 0. 0. 0. 1.]         3: 普攻
    马可波罗为例
    [1. 0. 1. 1. 1.]         4: 技能1
    [1. 0. 1. 1. 1.]         5: 技能2
    [1. 0. 1. 1. 1.]         6: 技能3
    [1. 0. 0. 0. 0.]         7: 技能4 (无用)
    [1. 0. 1. 1. 1.]         8: 召唤师技能
    [1. 0. 0. 0. 0.]         9: 回城
    [1. 0. 0. 0. 1.]         10: 装备主动技能 (禁用)
    [1. 0. 0. 0. 0.]         11: 治疗技能
    [1. 0. 0. 0. 1.]         12: 支援队友技能 (禁用)

2. move: (1,) 0~24相对角度的移动方向, 按照15度为间隔进行划分, 不包括索引0
3. offset_x/z: (2,) 相对网格技能释放点, 以target为中心点(42, 42), 英雄与其的连线
    x: 取值范围 0~41
    z: 取值范围 0~41
4. target: (1,) 取值范围 0~38
0: None
1~3: 敌方英雄 (按照config_id升序)
4~6: 我方英雄 (按照config_id升序)
7: 当前英雄
8~27: 20个野怪 (按照固定顺序, 参见unpack_state_dict.py中MonstersInfo类)
28~37: 敌方小兵 (按照runtime_id升序)
38: 距离最近敌方防御塔

1. 从各方走到(0, 0)大约需要20s, 295frames
2. 大弓手野怪位置分别为: (-29860, -24480), (-19840, -26940), (20060, -26790), (30070, -24610), 到达野怪位置大约要277frames,  野怪出现时间为20s, 307frames,
3. 暴君和宝物盗贼全局可见, 其他野怪需要到视野范围内才能看见
4. 双方都走到兵线交汇处, 一方普攻刷级
    马可波罗: 2级: 625frame, 3级: 919frame, 4级: 1243frame
    貂蝉: 2级: 625frame, 3级: 961frame, 4级: 1369frame
    凯: 2级: 589frame, 3级: 925frame, 4级: 1381frame
"""
import numpy as np
from agent_ppo.utils import get_dist
from agent_ppo.feature.unpack_state_dict import Info, ActorInfo, info2dict, HeroInfo
from agent_ppo.utils.dfs_iterable_struct import dfs_iter_apply_fn
from agent_ppo.conf.conf import GameConfig
    
NO_ACTION = [0] * 5
HERO_ACTIONS = {  # 不执行动作, 同时处理三个英雄的动作
    k: [0] * 5 for k in GameConfig.HERO_CONFIG_IDS
}
COLLABORATION_ACTIONS = [0] * 4  # 协作动作, 默认不用
# move的角度对应, 注意索引从1开始
MOVE_ANGLES = np.array([180, 165, 150, 135, 120, 105, 90, 75, 60, 45, 30, 15, 0, 345, 330, 315, 300, 285, 270, 255, 240, 225, 210, 195])
class DebugAgent:
    def __init__(self):
        self.last_position = None
        self.avg_move_dist = 0
        self.count = 0
        self.behaves = set()
        self.soldier_behaves = set()
        self.max_bullets = 0
        self.last_level = 0
        self.find_target = False
        self.near_target = False
        self.first_in_grass = False
        self.use_skill_count = 0
        self.first_use_skill1 = False
        self.first_use_skill2 = False
        self.first_use_skill3 = False
        self.frame_debug = 0
        self.has_been_near = False
        self.max_money_delta = 0
        self.last_money = 0
        self.last_hp = 0
        self.max_hp_delta_minus = 0
        self.buff_dict = {'skills': set(), 'marks': set()}
        self.last_at_target = False
        self.last_use_skill = False
        self.main_hero_type = 'adc'  # 控制英雄类型: adc, mid, jgl
        self.main_hero_config_id = GameConfig.HERO_TYPE2CONFIG_ID[self.main_hero_type]
        
    def act(self, info: Info):
        """基于当前帧信息, 给出想要debug目标所需的动作"""
        self.info = info
        self.camp = info.player_camp
        self.n_frame = info.n_frame
        self.main_hero: HeroInfo = info.heroes_our.__getattribute__(self.main_hero_type)

        ### 记录等级升级信息 ###
        if self.main_hero.level != self.last_level:
            self.print(f"Upgrade to level={self.main_hero.level}")
            self.last_level = self.main_hero.level

        ### 统计共有多少种behave ###
        # def fn(x, key, passby: list):
        #     if key == 'behave': passby.append(x)
        # passby = []
        # dfs_iter_apply_fn(info2dict(info, skip_keys=False)[0], fn, only_dict=False, input_key=True, passby=passby)
        # self.behaves = self.behaves.union(passby)

        ### 统计一共有多少种behave ###
        for hero_info in (info.heroes_our.all + info.heroes_enemy.all):
            self.behaves.add(hero_info.info.behave)
        for soldier_info in (info.soldiers_our.all + info.soldiers_enemy.all):
            self.behaves.add(soldier_info.behave)

        ### 查看hit_target_info出现的帧数 ###
        def fn(x, key, passby: list):
            if key == 'hit_target_infos' and len(x):
                passby.append([(i['hit_target'], i['slot_type']) for i in x])
        tmp = []
        dfs_iter_apply_fn(info2dict(info)[0], fn, only_dict=True, input_key=True, passby=tmp, only_leaf=False)
        if len(tmp):
            self.print(f"hit_target_info={tmp}")

        ### 查看防御塔的状态 ###
        assert info.organs_our.sub_tower1.behave == 5  # 'Attack_Move'
        assert info.organs_enemy.sub_tower1.behave == 5  # 'Attack_Move'

        ### 统计有多少种buff ###
        def fn(x, key, passby: dict):
            if key == 'buff_skill_id': passby['skills'].add(x)
            if key == 'marks':
                for mark in x:
                    passby['marks'].add((mark['buff_mark_id'], mark['layer']))
        dfs_iter_apply_fn(info2dict(info, skip_keys=False)[0], fn, only_dict=False, input_key=True, only_leaf=False, passby=self.buff_dict)

        ### 检查是否可以看到己方在敌方加的印记 (2025比赛可以看到了) ###
        if self.camp == 1:
            for hero_enemy in info.heroes_enemy.all:
                if len(hero_enemy.info.buff.marks):
                    self.print(f"我方能看到敌方的印记信息, exit!")
                    exit()
        
        ### 查看野怪信息 ###
        monster_info_count = 0
        for i, monster in enumerate(info.monsters.all):
            if monster.info is None: continue
            if monster.info.config_id != 122: continue
            self.print(f"{i=}, {monster.info.config_id=}, {monster.info.position=}, {monster.info.hp=}")
        #     monster_info_count += 1
        # self.print(f"{monster_info_count=}")
        # if monster_info_count:
        #     exit()

        self.action = NO_ACTION  # 当前控制英雄的Action
        """ 注意修改action的顺序, 后面的action可能覆盖上面的动作 """
        if self.camp == 0:  # 蓝方动作
            if self.n_frame < 1500:
                target = np.array([0, 6170])  # 兵线交汇处
            # target = np.array(info.organs_enemy.sub_tower1.position)  # 敌方一塔
            # target = (np.array((-29860, -24480)) + np.array((-19840, -26940)))/2  # 蓝方弓手中间位置
            # target = np.array((-23470, -11250))  # 魔种先锋
            elif self.n_frame < 1600:
                target = np.array([-10430, -5625])
            elif self.n_frame < 1700:
                target = np.array([-10430, -24480])
            elif self.n_frame < 1800:
                target = np.array([0, -24480])
            else:
                target = np.array((20, -20990))  # 暴君
            # target = np.array((-20860, -17570))  # 猩红石像
            # target = np.array((20710, -17420))  # 红方猩红石像
            # target = np.array((-25530, 23990))  # 白尾鹿
            # target = np.array((-14010, 27670))  # 暗夜狼
            # target = np.array((-10, 21900))  # 宝物盗贼
            dist = self.move_target(*target)
            # self.print(f"{self.main_hero.info.position=}")
            if dist < 1000:
                if not self.last_at_target:
                    self.print(f"at {target}")
                self.last_at_target = True
            else:
                self.last_at_target = False
            
            """ 测试技能, 可能需要两帧连续释放才能放出, 因此判断cd是最准确的 """
            use_skill = False
            if self.n_frame > 1900 and not use_skill and not self.first_use_skill1:
                use_skill = self.use_skill(1)
                if use_skill:
                    self.print("Use skill 1")
            if self.main_hero.skill.first.cd != 0 and not self.first_use_skill1:
                self.print("Use skill 1 Good")
                self.first_use_skill1 = True
            if self.n_frame > 1900 and not use_skill and not self.first_use_skill2:
                use_skill = self.use_skill(2)
                if use_skill:
                    self.print("Use skill 2")
            if self.main_hero.skill.second.cd != 0 and not self.first_use_skill2:
                self.print("Use skill 2 Good")
                self.first_use_skill2 = True
            if self.n_frame > 1900 and not use_skill and not self.first_use_skill3:
                use_skill = self.use_skill(3)
                if use_skill and not self.first_use_skill3:
                    self.print("Use skill 3")
            if self.main_hero.skill.thrid.cd != 0 and not self.first_use_skill3:
                self.print("Use skill 3 Good")
                self.first_use_skill3 = True

            """ 上帧使用技能下帧普攻可能导致技能被吞, 需要延迟 """
            if (
                dist < 1000 and self.n_frame > 300 and
                not use_skill and not self.last_use_skill
            ):
                self.print("normal attack")
                self.normal_attack()

            self.last_use_skill = use_skill

        if self.camp == 1:    # 红方动作
            # target = np.array((0, 6170))  # 兵线交汇处
            # # target = np.array(info.organs_enemy.sub_tower1.position)  # 敌方一塔
            # # target = (np.array((-20060, -26790)) + np.array((-30070, -24610)))/2  # 红方弓手中间位置 (经过对称后)
            # # target = np.array((-23160, -10960))  # 魔种先锋
            # # target = np.array((-20, -20990))  # 暴君
            # # target = np.array((-20710, -17420))  # 猩红石像
            # # target = np.array((-25330, 23830))  # 白尾鹿
            # # target = np.array((-13980, 26850))  # 暗夜狼
            # # target = np.array((10, 21900))  # 宝物盗贼
            # dist = self.move_target(*target)
            # # self.print(f"{self.main_hero.info.position=}")
            # if dist < 1000:
            #     if not self.last_at_target:
            #         self.print(f"at {target}")
            #     self.last_at_target = True
            # else:
            #     self.last_at_target = False

            ### 调试每帧的扣血量 ###
            now = self.main_hero.info.hp
            delta = now - self.last_hp
            self.last_hp = now
            self.max_hp_delta_minus = min(self.max_hp_delta_minus, delta)
            if delta != 0:    # 扣血
                self.print(f"hero hp delta={delta}, now hp={now}")

        ### 检查阵亡信息 ###
        if len(info.deads.soldiers) > 0:
            for dead in info.deads.soldiers:
                self.print(f"soldier{dead.death.camp+1} was killed by: {dead.killer.type}")
        if len(info.deads.heroes) > 0:
            for dead in info.deads.heroes:
                self.print(f"hero was killed by: {dead.killer.type}")
        if len(info.deads.monsters) > 0:
            for dead in info.deads.monsters:
                self.print(f"monster{dead.death.config_id} was killed by: {dead.killer.type}")

        ### 检查子弹信息 ###
        n = len(info.bullets_our.all) + len(info.bullets_enemy.all)
        self.max_bullets = max(n, self.max_bullets)
        # if n:
        #     # self.print(f"Total bullets: {n}")
        #     for bullet in info.bullets_our.hero:
        #         self.print(f"Hero Bullet: {bullet.type}, slot={bullet.slot_type}, cmap={bullet.camp+1}")
        #         # self.print(f"Bullet: {bullet.type}, slot={bullet.slot_id}, skill={bullet.skill_id}, cmap={bullet.camp+1}")
        
        ### 金币增长量 ###
        # if self.camp == 1:
        #     now = info.hero_our.money_total
        #     delta = now - self.last_money
        #     self.max_money_delta = max(self.max_money_delta, delta)
        #     if delta != 0:
        #         self.print(f"Money delta={delta}")
        #     self.last_money = now
        
        if info.n_frame % 400 < 6 or info.n_frame > GameConfig.debug_total_frames - 10:
            self.print(f"behaves={self.behaves}")
            self.print(f"soldier behaves={self.soldier_behaves}")
            self.print(f"buff_dict[skills]={sorted(self.buff_dict['skills'])}, buff_dict[marks]={sorted(self.buff_dict['marks'])}")
            # self.print(f"max_hp_delta_minus={self.max_hp_delta_minus}")
            # self.print(f"all id2type={info.id2type}, len={len(info.id2type)}")
            self.print(f"max_bullets={self.max_bullets}")
            # self.print(f"Max money delta={self.max_money_delta}")
        
        ### 检查不同hero的sub_action_mask ###
        # self.print(f"{Args.ID2HERO_NAME[info.hero_our.info.config_id]}, {info.sub_action_mask}")
        
        hero_actions = HERO_ACTIONS.copy()
        hero_actions[self.main_hero_config_id] = self.action
        return hero_actions, COLLABORATION_ACTIONS
    
    def normal_attack(self, target=None):
        """target选择为
        'hero': 敌方1号英雄
        'soldier[0,1,...,9]': runtime_id从小到大前10个
        'organ': 最近敌方防御塔
        """
        a = self.action = [3, 0, 0, 0, 0]
        if target is None:
            return a
        if target == 'hero':
            a[-1] = 1
        elif 'soldier' in target:
            a[-1] = int(target[-1]) + 28
        elif 'organ' in target:
            a[-1] = 38
        else:
            raise Exception(f"Don't know {target=}")
        return a
    
    def print_position(self):
        self.print(f"position: {self.info.hero_our.info.position}")

    def print(self, message):
        message = f"[DEBUG] Frame{self.n_frame} Camp{self.camp+1}: {message}"
        # self.logger.info(message)
        print(message)
    
    def move_target(self, x, z):
        """ 到达指定位置所需的动作, camp默认None, 即两方都到达该位置
        Returns:
            distance: 二者相差的L2距离
        """
        info = self.info
        target = np.array([x, z], np.float32)
        now = self.main_hero.info.position
        idx = self.delta_action_angle_idx(now, target)
        self.action = [2, idx+1, 0, 0, 0]  # 动作的move索引是从1开始的
        return get_dist(now, target)
    
    def follow_target(self, actor_info: ActorInfo):
        x, z = actor_info.position
        return self.move_target(x, z)

    def use_skill(self, skill_id: int, target: str=None, skill_x: int=1, skill_z: int=1):
        """
        Args:
            skill_id: int, 1,2,3分别表示一二三技能
            target: str | None, 选择小兵从近到远'soldier0, soldier1, soldier2, soldier3'
        Returns:
            success: [bool] 是否成功执行动作
        """
        assert skill_id in [1,2,3]
        id = 3 + skill_id
        info = self.main_hero
        if len(info.legal_actions) == 0:
            self.print(f"[WARNING] No legal_actions skip use skill!")
            return False
        if not info.legal_actions[0][id]: return False
        legal_target = info.legal_actions[-1][id]
        if target is None:
            target = np.argwhere(legal_target).reshape(-1)[0]
        else:
            if 'soldier' in target: target = 3 + int(target[-1])
            elif target == 'hero':    # 可以选择 1, 2, 8 (只执行了一次, 没有任何作用)
                target = 1
            elif target == 'moster': target = 7
            else: ValueError
            if not legal_target[target]: return False
        mask = np.array(info.sub_action_mask[id], np.int32)
        self.action = np.array([id, 0, skill_x, skill_z, target], np.int32) * mask
        self.action = self.action.tolist()
        return True
    
    @staticmethod
    def delta_action_16x16(center, target):
        delta = target - center
        return np.ceil(delta / np.max(np.abs(delta)) * 7).astype(np.int32) + [8, 8]
    
    @staticmethod
    def delta_action_angle_idx(center, target):
        delta = target - center
        angle_deg = np.degrees(np.arctan2(delta[1], delta[0]))  # range: [-180, 180]
        angle_deg_positive = (angle_deg + 360) % 360
        diff = np.abs(MOVE_ANGLES - angle_deg_positive)
        angular_diff = np.minimum(diff, 360 - diff)  # 取顺/逆时针方向上的最小值
        closest_index = np.argmin(angular_diff)
        return closest_index
