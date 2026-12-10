#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


from common_python.utils.common_func import create_cls, Frame, attached
import numpy as np
import collections
from agent_ppo.conf.conf import GameConfig, Config
import random
import itertools
import os
import json
from collections import defaultdict

SampleData = create_cls("SampleData", sample=Config.SAMPLE_DIM)

ObsData = create_cls(
    "ObsData",
    feature=None,
    legal_action=None,
    lstm_cell=None,
    lstm_hidden=None,
    hero_slots=None,
    collaboration_context=None,
    collaboration_legal_action=None,
    collaboration_target_ids=None,
    collaboration_position_candidates=None,
    collaboration_is_train=None,
    collaboration_policy_is_train=None,
)

# ActData needs to contain d_action and d_prob, used for visualization
# ActData 需要包含 d_action 和 d_prob, 用于可视化智能体预测概率
ActData = create_cls(
    "ActData",
    action=None,
    d_action=None,
    collaboration_action=None,
    prob=None,
    d_prob=None,
    value=None,
    lstm_cell=None,
    lstm_hidden=None,
)

CollaborationActData = create_cls(
    "CollaborationActData",
    action=None,
    d_action=None,
    prob=None,
    d_prob=None,
    value=None,
    weight=None,
)

CollaborationFrameData = create_cls(
    "CollaborationFrameData",
    frame_no=None,
    context=None,
    legal_action=None,
    action=None,
    reward=None,
    reward_sum=None,
    value=None,
    next_value=None,
    advantage=None,
    prob=None,
    is_train=None,
    sub_action=None,
)

FrameData = create_cls("FrameData", hero_frames=None, collaboration=None)

NONE_ACTION = {
    132: [0, 0, 0, 0, 0],
    141: [0, 0, 0, 0, 0],
    193: [0, 0, 0, 0, 0],
}
NONE_COL_ACTION = [0, 0, 0, 0]


def sample_process(collector):
    return collector.sample_process()


# Loop through camps, shuffling camps before each major loop
# 循环返回camps, 每次大循环前对camps进行shuffle
def _lineup_iterator_shuffle_cycle(camps):
    while True:
        random.shuffle(camps)
        for camp in camps:
            yield camp


# Specify single-side multi-agent lineups, looping through all pairwise combinations
# 指定单边多智能体阵容，两两组合循环
def lineup_iterator(official_model_lineups=None):
    camps = []
    for lineups in itertools.product(official_model_lineups, official_model_lineups):
        camp = []
        for lineup in lineups:
            camp.append(lineup)
        camps.append(camp)
    return _lineup_iterator_shuffle_cycle(camps)


# Create the sample for the current frame
# 创建当前帧的样本
def build_frame(agent, observation, rewards, collaboration_reward):
    frame_list = [None] * GameConfig.HERO_NUM
    obs_data, act_data = agent.obs_data, agent.act_data
    # A training chunk must start from the state used as input to its first frame.
    lstm_info = np.concatenate(
        [obs_data.lstm_cell.flatten(), obs_data.lstm_hidden.flatten()]
    ).reshape([-1])

    frame_state = observation["frame_state"]
    for hero_index in range(len(observation["heroes"])):
        frame_no = frame_state["frame_no"]
        hero_info = observation["heroes"][hero_index]
        hero_slot = obs_data.hero_slots[hero_index]
        is_train = False
        for hero_state in frame_state['hero_states']:  # 之训练存活的英雄
            if hero_state['runtime_id'] == hero_info['runtime_id']:
                is_train = hero_state['hp'] > 0
        prob, value, action = act_data[hero_index].prob, act_data[hero_index].value, act_data[hero_index].action

        legal_action = _update_legal_action(hero_info["legal_action"], action)

        frame = Frame(
            frame_no=frame_no,
            feature=obs_data.feature[obs_data.hero_slots[hero_index]],
            legal_action=legal_action,
            action=action,
            reward=rewards[hero_index],
            reward_sum=0,
            value=value.flatten()[0],
            next_value=0,
            advantage=0,
            prob=prob[0],
            sub_action=hero_info["sub_action_mask"][str(action[0])],
            lstm_info=lstm_info,
            is_train=is_train,
        )
        frame_list[hero_slot] = frame

    inactive_prob = np.concatenate(
        [np.full(size, 1.0 / size, dtype=np.float32) for size in Config.HERO_LABEL_SIZE_LIST]
    )
    for hero_slot in range(GameConfig.HERO_NUM):
        if frame_list[hero_slot] is not None:
            continue
        frame_list[hero_slot] = Frame(
            frame_no=frame_state["frame_no"],
            feature=obs_data.feature[hero_slot],
            legal_action=np.ones(sum(Config.HERO_LABEL_SIZE_LIST), dtype=np.float32),
            action=[0] * len(Config.HERO_LABEL_SIZE_LIST),
            reward=0.0,
            reward_sum=0,
            value=0.0,
            next_value=0,
            advantage=0,
            prob=inactive_prob,
            sub_action=[0] * len(Config.HERO_LABEL_SIZE_LIST),
            lstm_info=lstm_info,
            is_train=False,
        )

    collaboration_act_data = agent.collaboration_act_data
    collaboration = CollaborationFrameData(
        frame_no=frame_state["frame_no"],
        context=obs_data.collaboration_context,
        legal_action=np.concatenate(obs_data.collaboration_legal_action),
        action=collaboration_act_data.action,
        reward=collaboration_reward,
        reward_sum=0,
        value=float(np.asarray(collaboration_act_data.value).reshape(-1)[0]),
        next_value=0,
        advantage=0,
        prob=collaboration_act_data.prob,
        is_train=obs_data.collaboration_is_train,
        sub_action=collaboration_act_data.weight,
    )
    return FrameData(hero_frames=frame_list, collaboration=collaboration)


# Construct legal_action based on the actual action taken
# 根据实际采用的action，构建legal_action
def _update_legal_action(original_la, action):
    label_size = Config.HERO_LABEL_SIZE_LIST[0]
    target_size = Config.HERO_LABEL_SIZE_LIST[-1]
    original_la = np.array(original_la)

    fix_size = sum(Config.HERO_LABEL_SIZE_LIST[:-1])
    fix_part = original_la[:fix_size]

    # Perform a reshape operation and index
    # 进行 reshape 操作并索引
    target_la = original_la[fix_size : fix_size + label_size * target_size]
    target_la = target_la.reshape([label_size, target_size])[action[0]]

    return np.concatenate([fix_part, target_la], axis=0)


class FrameCollector:
    def __init__(self, num_agents):
        self.num_agents = num_agents
        self.hero_num = GameConfig.HERO_NUM
        self.sample_one_size = Config.sample_one_size
        self.collaboration_one_size = Config.collaboration_one_size
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.lstm_time_steps = Config.LSTM_TIME_STEPS

        self.rl_data_map = [collections.OrderedDict() for _ in range(num_agents)]
        self.m_replay_buffer = [[] for _ in range(num_agents)]

        # load config from config file
        # 加载配置项
        self.gamma = Config.GAMMA
        self.lamda = Config.LAMDA

    def reset(self, num_agents):
        self.num_agents = num_agents
        self.rl_data_map = [collections.OrderedDict() for _ in range(self.num_agents)]
        self.m_replay_buffer = [[] for _ in range(self.num_agents)]

    def save_frame(self, rl_data_info, agent_id):
        # samples must saved by frame_no order
        # 样本必须按帧号顺序保存
        if len(self.rl_data_map[agent_id]) > 0:
            last_key = list(self.rl_data_map[agent_id].keys())[-1]
            last_rl_data_info = self.rl_data_map[agent_id][last_key]
            for hero_index in range(self.hero_num):
                last_rl_data_info.hero_frames[hero_index].next_value = rl_data_info.hero_frames[hero_index].value
                last_rl_data_info.hero_frames[hero_index].reward = rl_data_info.hero_frames[hero_index].reward
            last_rl_data_info.collaboration.next_value = rl_data_info.collaboration.value
            last_rl_data_info.collaboration.reward = rl_data_info.collaboration.reward

        for hero_index in range(self.hero_num):
            rl_data_info.hero_frames[hero_index].reward = 0
        rl_data_info.collaboration.reward = 0

        self.rl_data_map[agent_id][rl_data_info.hero_frames[0].frame_no] = rl_data_info

    def save_last_frame(
        self,
        reward,
        agent_id,
        value_s=None,
        collaboration_reward=0.0,
        collaboration_value=0.0,
    ):
        if len(self.rl_data_map[agent_id]) > 0:
            if value_s is None:
                value_s = [0.0] * self.hero_num
            last_key = list(self.rl_data_map[agent_id].keys())[-1]
            last_rl_data_info = self.rl_data_map[agent_id][last_key]
            for hero_index in range(self.hero_num):
                last_rl_data_info.hero_frames[hero_index].next_value = value_s[hero_index]
                last_rl_data_info.hero_frames[hero_index].reward = reward[hero_index]
            last_rl_data_info.collaboration.next_value = collaboration_value
            last_rl_data_info.collaboration.reward = collaboration_reward

    def sample_process(self):
        self._calc_reward()
        self._format_data()
        return self.m_replay_buffer

    def _calc_reward(self):
        """
        Calculate cumulated reward and advantage with GAE.
        计算累积奖励和优势函数(GAE)。

        reward_sum: used for value loss
        advantage: used for policy loss
        V(s) here is a approximation of target network
        reward_sum: 用于值损失
        advantage: 用于策略损失
        V(s) 这里是目标网络的近似值
        """
        for i in range(self.num_agents):
            reversed_keys = list(self.rl_data_map[i].keys())
            reversed_keys.reverse()
            gae = [0.0] * self.hero_num
            index = 0
            for j in reversed_keys:
                index += 1
                rl_info = self.rl_data_map[i][j]
                for hero_idx in range(self.hero_num):
                    hero_info = rl_info.hero_frames[hero_idx]
                    delta = (
                        -hero_info.value + hero_info.reward + self.gamma * hero_info.next_value
                    )
                    gae[hero_idx] = gae[hero_idx] * self.gamma * self.lamda + delta
                    hero_info.advantage = gae[hero_idx]
                    hero_info.reward_sum = gae[hero_idx] + hero_info.value

            collaboration_gae = 0.0
            for j in reversed_keys:
                collaboration = self.rl_data_map[i][j].collaboration
                delta = (
                    -collaboration.value
                    + collaboration.reward
                    + self.gamma * collaboration.next_value
                )
                collaboration_gae = collaboration_gae * self.gamma * self.lamda + delta
                collaboration.advantage = collaboration_gae
                collaboration.reward_sum = collaboration_gae + collaboration.value

    # For every LSTM_TIME_STEPS samples, concatenate 1 LSTM state
    # 每LSTM_TIME_STEPS个样本，需要拼接1个lstm状态
    def _reshape_lstm_batch_sample(self, sample_batch, collaboration_batch, sample_lstm):
        sample = np.zeros([Config.SAMPLE_DIM])
        sample_one_size = sample_batch[0].shape[1]
        img_dim = int(np.prod(Config.feature_img_shape))
        feature_dim = Config.feature_shape[0]
        world_dim = feature_dim - img_dim
        feature_extra_size = sample_one_size - feature_dim
        idx = 0
        for frame in range(self.lstm_time_steps):
            sample[idx : idx + world_dim] = sample_batch[0][frame][img_dim:feature_dim]
            idx += world_dim
            for hero_idx in range(self.hero_num):
                sample[idx : idx + img_dim] = sample_batch[hero_idx][frame][:img_dim]
                idx += img_dim
                sample[idx : idx + feature_extra_size] = sample_batch[hero_idx][frame][feature_dim:sample_one_size]
                idx += feature_extra_size
            sample[idx : idx + self.collaboration_one_size] = collaboration_batch[frame]
            idx += self.collaboration_one_size
        sample_one_lstm = sample_lstm[0].shape[0]
        sample[idx : idx + sample_one_lstm] = sample_lstm[0]
        return SampleData(sample=sample.astype(np.float32))

    def _format_data(self):

        sample_one_size = self.sample_one_size
        sample_lstm_size = self.lstm_unit_size * 2

        for i in range(self.num_agents):
            sample_batch = np.zeros([self.hero_num, self.lstm_time_steps, sample_one_size])
            collaboration_batch = np.zeros([self.lstm_time_steps, self.collaboration_one_size])
            sample_lstm = np.zeros([self.hero_num, sample_lstm_size])
            cnt = 0
            index = 0
            frame_num = len(self.rl_data_map[i])
            for j in self.rl_data_map[i]:
                index += 1

                if (cnt > 0) and ((frame_num - index + 1) == self.lstm_time_steps):
                    cnt = 0

                rl_info = self.rl_data_map[i][j]
                for hero_idx in range(self.hero_num):
                    hero_info = rl_info.hero_frames[hero_idx]
                    if cnt == 0:
                        sample_lstm[hero_idx] = hero_info.lstm_info

                    idx, dlen = 0, 0
                    dlen = len(hero_info.feature)
                    sample_batch[hero_idx][cnt, idx : idx + dlen] = hero_info.feature
                    idx += dlen

                    dlen = len(hero_info.legal_action)

                    sample_batch[hero_idx][cnt, idx : idx + dlen] = hero_info.legal_action
                    idx += dlen

                    sample_batch[hero_idx][cnt, idx] = hero_info.reward_sum
                    idx += 1

                    sample_batch[hero_idx][cnt, idx] = hero_info.advantage
                    idx += 1

                    dlen = len(Config.HERO_LABEL_SIZE_LIST)
                    sample_batch[hero_idx][cnt, idx : idx + dlen] = hero_info.action
                    idx += dlen

                    dlen = len(hero_info.prob)
                    idx_end = idx + dlen
                    sample_batch[hero_idx][cnt, idx:idx_end] = hero_info.prob
                    idx += dlen

                    sample_batch[hero_idx][cnt, idx] = hero_info.is_train
                    idx += 1

                    dlen = len(Config.HERO_LABEL_SIZE_LIST)
                    sample_batch[hero_idx][cnt, idx : idx + dlen] = hero_info.sub_action
                    idx += dlen

                collaboration = rl_info.collaboration
                idx = 0
                for values in [
                    collaboration.context,
                    collaboration.legal_action,
                    [collaboration.reward_sum],
                    [collaboration.advantage],
                    collaboration.action,
                    collaboration.prob,
                    [collaboration.is_train],
                    collaboration.sub_action,
                ]:
                    dlen = len(values)
                    collaboration_batch[cnt, idx : idx + dlen] = values
                    idx += dlen

                cnt += 1
                if cnt == self.lstm_time_steps:
                    cnt = 0
                    sample = self._reshape_lstm_batch_sample(sample_batch, collaboration_batch, sample_lstm)
                    self.m_replay_buffer[i].append(sample)

    def _clip_reward(self, reward, max=100, min=-100):
        if reward > max:
            reward = max
        elif reward < min:
            reward = min
        return reward

    def __len__(self):
        return sum([len(agent_samples) for agent_samples in self.rl_data_map]) * GameConfig.HERO_NUM
