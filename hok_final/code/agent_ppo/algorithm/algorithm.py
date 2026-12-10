#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import torch
import numpy as np
import os
import time
from agent_ppo.conf.conf import GameConfig, Config


class Algorithm:
    def __init__(self, model, optimizer, device=None, logger=None, monitor=None):
        self.device = device
        self.model = model
        self.optimizer = optimizer
        self.parameters = [p for param_group in self.optimizer.param_groups for p in param_group["params"]]
        self.train_step = 0

        self.logger = logger
        self.monitor = monitor

        # config info
        # 配置信息
        self.hero_num = GameConfig.HERO_NUM
        self.data_split_shape = Config.DATA_SPLIT_SHAPE
        self.hero_data_split_shape = Config.HERO_DATA_SPLIT_SHAPE
        self.lstm_time_steps = Config.LSTM_TIME_STEPS
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.sample_one_size = Config.sample_one_size
        self.img_dim = int(np.prod(Config.feature_img_shape))
        self.feature_dim = Config.feature_shape[0]
        self.world_dim = self.feature_dim - self.img_dim
        self.feature_extra_size = self.sample_one_size - self.feature_dim
        self.hero_private_size = self.img_dim + self.feature_extra_size
        self.collaboration_one_size = Config.collaboration_one_size
        self.last_report_monitor_time = 0

    def format_data(self, datas):
        datas = datas.float()
        batch_size = datas.shape[0]
        sequence_data = torch.zeros(
            self.hero_num,
            batch_size,
            self.lstm_time_steps,
            self.sample_one_size,
            dtype=datas.dtype,
            device=datas.device,
        )
        collaboration_sequence_data = torch.zeros(
            batch_size,
            self.lstm_time_steps,
            self.collaboration_one_size,
            dtype=datas.dtype,
            device=datas.device,
        )
        idx = 0
        for frame in range(self.lstm_time_steps):
            world = datas[:, idx : idx + self.world_dim]
            idx += self.world_dim
            for hero_idx in range(self.hero_num):
                img = datas[:, idx : idx + self.img_dim]
                idx += self.img_dim
                extra = datas[:, idx : idx + self.feature_extra_size]
                idx += self.feature_extra_size
                sequence_data[hero_idx, :, frame, :self.feature_dim] = torch.cat([img, world], dim=-1)
                sequence_data[hero_idx, :, frame, self.feature_dim:] = extra
            collaboration_sequence_data[:, frame] = datas[:, idx : idx + self.collaboration_one_size]
            idx += self.collaboration_one_size

        lstm_info_size = self.lstm_unit_size * 2
        lstm_info = datas[:, idx : idx + lstm_info_size]
        lstm_cell_data = lstm_info[:, :self.lstm_unit_size]
        lstm_hidden_data = lstm_info[:, self.lstm_unit_size:]
        hero_data = sequence_data.split(self.hero_data_split_shape, dim=-1)
        collaboration_data = collaboration_sequence_data.split(
            Config.COLLABORATION_DATA_SPLIT_SHAPE, dim=-1
        )
        return hero_data, collaboration_data, lstm_cell_data, lstm_hidden_data

    def learn(self, list_sample_data):
        """
        list_sample_data: list[SampleData]
        SampleData对象列表
        """
        # Extract sample field from SampleData objects and stack into tensor
        # 从 SampleData 对象中提取 sample 字段并 stack 成 tensor
        _input_datas = torch.stack(
            [torch.as_tensor(sample.sample, dtype=torch.float32) for sample in list_sample_data]
        ).to(self.device)
        results = {}

        hero_data_list, collaboration_data, lstm_cell_data, lstm_hidden_data = self.format_data(_input_datas)

        self.model.set_train_mode()
        self.optimizer.zero_grad()

        rst_list = self.model(
            [hero_data_list[0], lstm_hidden_data, lstm_cell_data, collaboration_data[0]], False
        )
        total_loss, info_list = self.model.compute_loss(hero_data_list, collaboration_data, rst_list)

        results["total_loss"] = total_loss.item()

        # Back propagation
        # 反向传播
        total_loss.backward()

        if Config.USE_GRAD_CLIP:
            torch.nn.utils.clip_grad_norm_(self.parameters, Config.GRAD_CLIP_RANGE)

        # Optimizer update
        # 优化器更新
        self.optimizer.step()
        self.train_step += 1

        _info_list = []
        for info in info_list:
            if isinstance(info, list):
                _info = [i.item() for i in info]
            else:
                _info = info.mean().item()
            _info_list.append(_info)

        if self.monitor:
            now = time.time()
            if now - self.last_report_monitor_time >= 60:
                results["value_loss"] = round(_info_list[0], 2)
                results["policy_loss"] = round(_info_list[1], 2)
                results["entropy_loss"] = round(_info_list[2], 2)
                results["collaboration_value_loss"] = round(_info_list[3], 2)
                results["collaboration_policy_loss"] = round(_info_list[4], 2)
                results["collaboration_entropy_loss"] = round(_info_list[5], 2)
                self.monitor.put_data({os.getpid(): results})

                self.last_report_monitor_time = now
