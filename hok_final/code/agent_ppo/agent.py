#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import os
import time
from agent_ppo.model.model import Model
from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.feature.definition import *
import numpy as np
from kaiwudrl.interface.agent import BaseAgent
from agent_ppo.conf.conf import GameConfig, Config, Args

import math
from agent_ppo.feature.obs_builder import ObsBuilder
from agent_ppo.feature.unpack_state_dict import Info

class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        super().__init__(agent_type, device, logger, monitor)
        self.device = device
        self.logger = logger
        self.monitor = monitor

        # Create Model and convert the model to a channel-last memory format to achieve better performance.
        # 创建模型, 将模型转换为通道后内存格式，以获得更好的性能。
        self.model = Model().to(self.device)
        self.model = self.model.to(memory_format=torch.channels_last)
        self.cur_model_name = ""

        # config info
        # 配置信息
        self.hero_num = GameConfig.HERO_NUM
        self.label_size_list = Config.HERO_LABEL_SIZE_LIST
        self.legal_action_size = Config.legal_action_shape
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.lstm_hidden = np.zeros([self.lstm_unit_size])
        self.lstm_cell = np.zeros([self.lstm_unit_size])

        # learning info
        # 学习信息
        self.train_step = 0
        initial_lr = Config.INIT_LEARNING_RATE_START
        parameters = self.model.parameters()
        self.optimizer = torch.optim.Adam(params=parameters, lr=initial_lr, betas=(0.9, 0.999), eps=1e-8)
        self.parameters = [p for param_group in self.optimizer.param_groups for p in param_group["params"]]
        self.algorithm = Algorithm(self.model, self.optimizer, self.device, self.logger, self.monitor)

        # DIY
        self.info = Info()
        self.obs_builder = ObsBuilder()
        self.last_ai_in_range = 0
        self.collaboration_last_frame = -Config.COLLABORATION_COMMAND_COOLDOWN
        self.collaboration_active_until = 0
        self.collaboration_act_data = None

    def _model_inference(self, list_obs_data):
        # Using the network for inference
        # 使用网络进行推理
        feature = [obs_data.feature for obs_data in list_obs_data]
        legal_action = [obs_data.legal_action for obs_data in list_obs_data]
        lstm_cell = [obs_data.lstm_cell for obs_data in list_obs_data]
        lstm_hidden = [obs_data.lstm_hidden for obs_data in list_obs_data]
        hero_slots = list_obs_data[0].hero_slots
        collaboration_context = torch.from_numpy(
            np.asarray(list_obs_data[0].collaboration_context, dtype=np.float32)
        ).to(self.device).reshape(1, 1, Config.COLLABORATION_CONTEXT_SIZE)

        input_list = [np.array(feature), np.array(lstm_cell), np.array(lstm_hidden)]
        torch_inputs = [torch.from_numpy(nparr).to(torch.float32).to(self.device) for nparr in input_list]
        for i, data in enumerate(torch_inputs):
            data = data.reshape(-1)
            torch_inputs[i] = data.float()

        feature, lstm_cell, lstm_hidden = torch_inputs
        feature_vec = feature.reshape(-1, Config.feature_shape[0]).unsqueeze(1).unsqueeze(1)
        lstm_hidden_state = lstm_hidden.reshape(-1, self.lstm_unit_size)
        lstm_cell_state = lstm_cell.reshape(-1, self.lstm_unit_size)
        format_inputs = [feature_vec, lstm_hidden_state, lstm_cell_state, collaboration_context]

        self.model.set_eval_mode()
        with torch.no_grad():
            output_list = self.model(format_inputs, inference=True)

        np_output = []
        for output in output_list:
            np_output.append(output.detach().cpu().numpy())

        logits, value, _lstm_cell, _lstm_hidden, collaboration_logits, collaboration_value = np_output[:6]

        _lstm_cell = _lstm_cell.squeeze(axis=0)
        _lstm_hidden = _lstm_hidden.squeeze(axis=0)

        list_act_data = list()

        for hero_index, hero_slot in enumerate(hero_slots):
            prob, d_prob, action, d_action = self._sample_masked_action(
                logits[hero_slot].squeeze(), legal_action[0][hero_index]
            )
            list_act_data.append(
                ActData(
                    action=action,
                    d_action=d_action,
                    prob=prob,
                    d_prob=d_prob,
                    value=value[hero_slot].squeeze(),
                    lstm_cell=_lstm_cell,
                    lstm_hidden=_lstm_hidden,
                )
            )
        prob, d_prob, action, d_action = self._sample_masked_collaboration_action(
            collaboration_logits.squeeze(), list_obs_data[0].collaboration_legal_action
        )
        collaboration_act_data = CollaborationActData(
            action=action,
            d_action=d_action,
            prob=prob,
            d_prob=d_prob,
            value=collaboration_value.squeeze(),
            weight=[
                int(list_obs_data[0].collaboration_policy_is_train),
                int(list_obs_data[0].collaboration_policy_is_train and action[0] == 1),
                int(list_obs_data[0].collaboration_policy_is_train and action[0] == 2),
            ],
        )
        return list_act_data, collaboration_act_data

    def predict(self, observation):
        # Prediction function, usually called during training
        # Returns a random sampling action
        # 预测函数，通常在训练时调用，返回随机采样动作
        obs_data = self.observation_process(observation)

        # Call _model_inference for model inference, executing local model inference
        # 模型推理调用_model_inference, 执行本地模型推理
        act_data, collaboration_act_data = self._model_inference([obs_data])
        self.update_status(obs_data, act_data, collaboration_act_data)
        return self.action_process(observation, act_data, True)

    def exploit(self, observation):
        # exploit is automatically called when submitting an evaluation task.
        # The parameter is the observation returned by env, and it returns the action used by env.step.
        # exploit在提交评估任务时自动调用，参数为env返回的observation, 返回env.step使用的action
        obs_data = self.observation_process(observation)

        # Call _model_inference for model inference, executing local model inference
        # 模型推理调用_model_inference, 执行本地模型推理
        act_data, collaboration_act_data = self._model_inference([obs_data])
        self.update_status(obs_data, act_data, collaboration_act_data)
        return self.action_process(observation, act_data, False)

    def action_process(self, observation, act_data, is_stochastic):
        hero_actions = {}
        heroes_info = observation["heroes"]

        # Collaboration command: 4-element list [action_type, runtime_id, pos_x, pos_z].
        # 协作指令为4维列表 [action_type, runtime_id, pos_x, pos_z]。
        #
        # action[0] (action_type): one of {0, 1, 2, 3}
        #   0 = None    — Equivalent to not sending any command / 等同不发送指令
        #   1 = SetTarget  — Attack/move to a target entity, runtime_id must be a valid enemy unit / 攻击指定有效目标实体
        #   2 = SetTargetPos — Move to a map position / 移动到指定地图位置
        #   3 = Interrupt  — Cancel the current command immediately, not counted toward cooldown / 立即中断当前指令，不计入冷却时间
        # action[1] (runtime_id): only used when action_type == 1 / 仅 action_type==1 时有效
        # action[2] (pos_x):      only used when action_type == 2 / 仅 action_type==2 时有效
        # action[3] (pos_z):      only used when action_type == 2 / 仅 action_type==2 时有效
        collaboration_model_action = (
            self.collaboration_act_data.action if is_stochastic else self.collaboration_act_data.d_action
        )
        coll_action = self._decode_collaboration_action(observation, collaboration_model_action)
        coll_action = self.legal_collaboration_action_mask(observation, coll_action)
        frame_no = observation["frame_state"]["frame_no"]
        if self.obs_data.collaboration_policy_is_train:
            self.collaboration_last_frame = frame_no
        if coll_action[0] in [1, 2]:
            self.collaboration_active_until = frame_no + Config.COLLABORATION_COMMAND_DURATION

        for hero_index in range(len(heroes_info)):
            act = act_data[hero_index]
            hero_actions[heroes_info[hero_index]["config_id"]] = act.action if is_stochastic else act.d_action
        return hero_actions, coll_action

    def observation_process(self, observation):
        legal_actions, hero_slots = [], []
        self.info.update(observation)
        obs_dict = self.obs_builder.build_all_observation(self.info)
        heroes_info = observation["heroes"]
        for hero_index in range(len(heroes_info)):
            hero_slots.append(GameConfig.HERO_CONFIG_IDS.index(heroes_info[hero_index]["config_id"]))
            legal_actions.append(heroes_info[hero_index]["legal_action"])

        target_ids = self._build_collaboration_target_ids()
        position_candidates, position_legal_action = self._build_collaboration_position_candidates()
        has_target = any(target_ids[1:])
        frame_no = observation["frame_state"]["frame_no"]
        can_issue = frame_no >= self.collaboration_last_frame + Config.COLLABORATION_COMMAND_COOLDOWN

        ai_slot = 0
        collaboration_is_train = False
        if self.info.heroes_our.ai:
            ai_hero = self.info.heroes_our.ai[0]
            ai_slot = GameConfig.HERO_CONFIG_IDS.index(ai_hero.info.config_id)
            collaboration_is_train = ai_hero.info.hp > 0
        if not collaboration_is_train:
            self.collaboration_active_until = 0
        has_active_command = frame_no < self.collaboration_active_until
        collaboration_policy_is_train = collaboration_is_train and can_issue and not has_active_command

        collaboration_context = np.zeros(Config.COLLABORATION_CONTEXT_SIZE, dtype=np.float32)
        collaboration_context[ai_slot] = 1.0
        collaboration_context[3] = float(collaboration_policy_is_train)
        collaboration_context[4] = float(has_active_command)

        type_legal_action = np.array(
            [1, collaboration_policy_is_train and has_target, collaboration_policy_is_train, 0],
            dtype=np.float32,
        )
        target_legal_action = np.array([runtime_id != 0 for runtime_id in target_ids], dtype=np.float32)
        target_legal_action[0] = float(not has_target)

        return ObsData(
            feature=[obs_dict[config_id] for config_id in GameConfig.HERO_CONFIG_IDS],
            legal_action=legal_actions,
            lstm_cell=self.lstm_cell,
            lstm_hidden=self.lstm_hidden,
            hero_slots=hero_slots,
            collaboration_context=collaboration_context,
            collaboration_legal_action=[type_legal_action, target_legal_action, position_legal_action],
            collaboration_target_ids=target_ids,
            collaboration_position_candidates=position_candidates,
            collaboration_is_train=collaboration_is_train,
            collaboration_policy_is_train=collaboration_policy_is_train,
        )

    def learn(self, list_sample_data):
        return self.algorithm.learn(list_sample_data)

    def save_model(self, path=None, id="1"):
        # To save the model, it can consist of multiple files, and it is important to ensure that
        #  each filename includes the "model.ckpt-id" field.
        # 保存模型, 可以是多个文件, 需要确保每个文件名里包括了model.ckpt-id字段
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        torch.save(self.model.state_dict(), model_file_path)
        self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, path=None, id="1"):
        # When loading the model, you can load multiple files, and it is important to ensure that
        # each filename matches the one used during the save_model process.
        # 加载模型, 可以加载多个文件, 注意每个文件名需要和save_model时保持一致
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        if self.cur_model_name == model_file_path:
            self.logger.info(f"current model is {model_file_path}, so skip load model")
        else:
            self.model.load_state_dict(
                torch.load(model_file_path, map_location=self.device),
                strict=False,
            )
            self.cur_model_name = model_file_path
            self.logger.info(f"load model {model_file_path} successfully")

    def reset(self, observation):
        self.lstm_hidden = np.zeros([self.lstm_unit_size])
        self.lstm_cell = np.zeros([self.lstm_unit_size])
        self.hero_num = len(observation["heroes"])
        self.model.hero_num = GameConfig.HERO_NUM
        self.hero_camp = observation["heroes"][0]["camp"]

        # DIY
        self.info.reset()
        self.obs_builder.reset()
        self.last_ai_in_range = 0
        self.collaboration_last_frame = -Config.COLLABORATION_COMMAND_COOLDOWN
        self.collaboration_active_until = 0
        self.collaboration_act_data = None

    def load_opponent_agent(self, id="1"):
        # Framework provides loading opponent agent function, no need to implement function content
        # 框架提供的加载对手模型功能，无需实现函数内容
        pass

    def update_status(self, obs_data, act_data, collaboration_act_data):
        self.obs_data = obs_data
        self.act_data = act_data
        self.collaboration_act_data = collaboration_act_data
        self.lstm_cell = act_data[0].lstm_cell
        self.lstm_hidden = act_data[0].lstm_hidden

    def _sample_masked_action(self, logits, legal_action):
        """
        Sample actions from predicted logits and legal actions
        return: probability, stochastic and deterministic actions with additional []
        """
        """
        从预测的logits和合法动作中采样动作
        返回：以列表形式概率、随机和确定性动作
        """

        prob_list = []
        d_prob_list = []
        action_list = []
        d_action_list = []
        label_split_size = [sum(self.label_size_list[: index + 1]) for index in range(len(self.label_size_list))]

        legal_actions = np.split(legal_action, label_split_size[:-1])
        logits_split = np.split(logits, label_split_size[:-1])

        for index in range(len(self.label_size_list) - 1):
            probs = self._legal_soft_max(logits_split[index], legal_actions[index])
            prob_list += list(probs)
            d_prob_list += list(probs)
            sample_action = self._legal_sample(probs, use_max=False)
            action_list.append(sample_action)
            d_action = self._legal_sample(probs, use_max=True)
            d_action_list.append(d_action)

        # deals with the last prediction, target
        # 处理最后的预测，目标
        index = len(self.label_size_list) - 1
        target_legal_action_o = np.reshape(
            legal_actions[index],
            [
                self.legal_action_size[0],
                self.legal_action_size[-1],
            ],
        )

        one_hot_actions = np.eye(self.label_size_list[0])[action_list[0]]
        one_hot_actions = np.reshape(one_hot_actions, [self.label_size_list[0], 1])
        target_legal_action = np.sum(target_legal_action_o * one_hot_actions, axis=0)
        probs = self._legal_soft_max(logits_split[-1], target_legal_action)
        prob_list += list(probs)
        sample_action = self._legal_sample(probs, use_max=False)
        action_list.append(sample_action)

        one_hot_actions = np.eye(self.label_size_list[0])[d_action_list[0]]
        one_hot_actions = np.reshape(one_hot_actions, [self.label_size_list[0], 1])
        target_legal_action_d = np.sum(target_legal_action_o * one_hot_actions, axis=0)
        probs = self._legal_soft_max(logits_split[-1], target_legal_action_d)
        d_prob_list += list(probs)
        d_action = self._legal_sample(probs, use_max=True)
        d_action_list.append(d_action)

        return [prob_list], [d_prob_list], action_list, d_action_list

    def _legal_soft_max(self, input_hidden, legal_action):
        _lsm_const_w, _lsm_const_e = 1e20, 1e-5
        _lsm_const_e = 0.00001

        tmp = input_hidden - _lsm_const_w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_lsm_const_w, 1)
        tmp = (np.exp(tmp) + _lsm_const_e) * legal_action
        probs = tmp / np.sum(tmp, keepdims=True)
        return probs

    def _legal_sample(self, probs, legal_action=None, use_max=False):
        # Sample with probability, input probs should be 1D array
        # 根据概率采样，输入的probs应该是一维数组
        probs = np.asarray(probs, dtype=np.float64).reshape(-1)
        if probs.size == 0:
            raise ValueError("Cannot sample from an empty probability array")
        if not np.all(np.isfinite(probs)):
            raise ValueError("Probabilities must contain only finite values")
        if np.any(probs < 0):
            raise ValueError("Probabilities must be non-negative")

        total = np.sum(probs, dtype=np.float64)
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Probability sum must be greater than zero")
        probs /= total

        if use_max:
            return int(np.argmax(probs))

        # Inverse-CDF sampling avoids multinomial's strict float64 prefix-sum check.
        cumulative_probs = np.cumsum(probs, dtype=np.float64)
        cumulative_probs[-1] = 1.0
        return int(np.searchsorted(cumulative_probs, np.random.random(), side="right"))

    def _sample_masked_collaboration_action(self, logits, legal_action_list):
        split_points = np.cumsum(Config.COLLABORATION_LABEL_SIZE_LIST)[:-1]
        logits_list = np.split(logits, split_points)
        prob_list = []
        d_prob_list = []
        action_list = []
        d_action_list = []
        for task_logits, legal_action in zip(logits_list, legal_action_list):
            probs = self._legal_soft_max(task_logits, legal_action)
            prob_list.extend(probs)
            d_prob_list.extend(probs)
            action_list.append(self._legal_sample(probs, use_max=False))
            d_action_list.append(self._legal_sample(probs, use_max=True))
        return prob_list, d_prob_list, action_list, d_action_list

    def _build_collaboration_target_ids(self):
        ai_hero = self.info.heroes_our.ai[0] if self.info.heroes_our.ai else self.info.heroes_our.all[0]
        ai_position = ai_hero.info.position

        target_ids = [0]
        for hero in self.info.heroes_enemy.all:
            target_ids.append(hero.info.id if hero.info.hp > 0 else 0)

        monster_groups = (
            [[i] for i in range(6)]
            + [[6, 7], [8, 9], [10, 11], [12, 13]]
            + [[i] for i in range(14, 24)]
        )
        enemy_monster_slots = {1, 3, 5, 7, 9, 11, 13, 15, 17, 18, 19}
        for target_slot, source_slots in enumerate(monster_groups):
            candidates = []
            if target_slot in enemy_monster_slots:
                candidates = [
                    self.info.monsters.all[source_slot].info
                    for source_slot in source_slots
                    if self.info.monsters.all[source_slot].info is not None
                    and self.info.monsters.all[source_slot].info.hp > 0
                ]
            target = min(candidates, key=lambda actor: math.dist(actor.position, ai_position)) if candidates else None
            target_ids.append(target.id if target is not None else 0)

        soldiers = self.info.soldiers_enemy.all[:Args.SOLDIER_MAX_NUM]
        target_ids.extend([soldier.id if soldier.hp > 0 else 0 for soldier in soldiers])
        target_ids.extend([0] * (Args.SOLDIER_MAX_NUM - len(soldiers)))

        organs = [organ for organ in self.info.organs_enemy.all if organ.hp > 0]
        nearest_organ = min(organs, key=lambda organ: math.dist(organ.position, ai_position)) if organs else None
        target_ids.append(nearest_organ.id if nearest_organ is not None else 0)
        return target_ids

    def _build_collaboration_position_candidates(self):
        positions = []
        legal_action = []

        for hero in self.info.heroes_our.all:
            positions.append(tuple(hero.info.position))
            legal_action.append(float(not hero.is_ai and hero.info.hp > 0))

        for hero in self.info.heroes_enemy.all:
            positions.append(tuple(hero.info.position))
            legal_action.append(float(hero.info.hp > 0 and hero.info.position[0] != Info.UNSEEN_PADDING))

        for organs in [self.info.organs_our, self.info.organs_enemy]:
            for organ in [organs.sub_tower1, organs.sub_tower2, organs.crystal]:
                positions.append(tuple(organ.position))
                legal_action.append(float(organ.hp > 0))

        positions.extend(Config.COLLABORATION_MONSTER_POSITIONS)
        legal_action.extend([1.0] * len(Config.COLLABORATION_MONSTER_POSITIONS))

        our_soldiers = [soldier for soldier in self.info.soldiers_our.all if soldier.hp > 0]
        enemy_soldiers = [soldier for soldier in self.info.soldiers_enemy.all if soldier.hp > 0]
        our_front = max(our_soldiers, key=lambda soldier: soldier.position[0]) if our_soldiers else None
        enemy_front = min(enemy_soldiers, key=lambda soldier: soldier.position[0]) if enemy_soldiers else None
        for soldier in [our_front, enemy_front]:
            positions.append(tuple(soldier.position) if soldier is not None else (0, 0))
            legal_action.append(float(soldier is not None))

        return positions, np.asarray(legal_action, dtype=np.float32)

    def _decode_collaboration_action(self, observation, model_action):
        action_type, target_index, position_index = [int(value) for value in model_action]
        if action_type == 1:
            return [1, self.obs_data.collaboration_target_ids[target_index], 0, 0]
        if action_type == 2:
            pos_x, pos_z = self.obs_data.collaboration_position_candidates[position_index]
            if self.info.player_camp == 1:
                pos_x = -pos_x
            return [2, 0, int(pos_x), int(pos_z)]
        return NONE_COL_ACTION

    def legal_collaboration_action_mask(self, observation, collaboration_action):
        """Validate collaboration action legality. Only validates action_type and target_rid, runtime_id is filled by env.
        验证协作指令的合法性，仅验证 action_type 和 target_rid，runtime_id 由 env 填充。"""
        action_type = collaboration_action[0]
        target_rid = collaboration_action[1]

        if action_type not in [1, 2]:
            return [0] * 4

        heroes_info = observation["heroes"]
        camp_index = observation["heroes"][0]["camp"]
        self_camp_name = f"PLAYERCAMP_{camp_index}"
        frame_state = observation["frame_state"]
        valid_runtime_ids = []

        # Collect enemy units as valid targets.
        # 收集敌方单位作为合法目标。
        for hero_state in frame_state["hero_states"]:
            rid = hero_state["runtime_id"]
            hero_camp = hero_state["camp"]
            if isinstance(hero_camp, int):
                hero_camp = f"PLAYERCAMP_{hero_camp}"
            if hero_camp != self_camp_name:
                valid_runtime_ids.append(rid)

        if action_type == 1:
            for npc_state in frame_state["npc_states"]:
                npc_rid = npc_state["runtime_id"]
                npc_config_id = npc_state["config_id"]
                npc_camp = npc_state["camp"]
                if isinstance(npc_camp, int):
                    npc_camp = f"PLAYERCAMP_{npc_camp}"
                npc_actor_type = npc_state["actor_type"]
                npc_sub_type = npc_state["sub_type"]
                if isinstance(npc_actor_type, int):
                    npc_actor_type = {1: "ACTOR_MONSTER", 2: "ACTOR_ORGAN"}.get(npc_actor_type, npc_actor_type)
                if isinstance(npc_sub_type, int):
                    npc_sub_type = {0: "ACTOR_SUB_NONE"}.get(npc_sub_type, npc_sub_type)
                is_mid_monster = npc_config_id in [59, 122]
                is_monster = npc_actor_type == "ACTOR_MONSTER" and npc_sub_type == "ACTOR_SUB_NONE"
                if is_monster and not is_mid_monster:
                    if npc_state["location"]["x"] < 0:
                        npc_camp = "PLAYERCAMP_1"
                    else:
                        npc_camp = "PLAYERCAMP_2"
                if npc_camp != self_camp_name or is_mid_monster:
                    if npc_config_id in [22, 42, 43] and npc_actor_type == "ACTOR_ORGAN":
                        continue
                    valid_runtime_ids.append(npc_rid)
            if target_rid not in valid_runtime_ids:
                return [0] * 4

        return collaboration_action
