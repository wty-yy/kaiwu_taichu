#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2025 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import torch

import torch.nn as nn
from torch.nn import ModuleDict
import torch.nn.functional as F

import numpy as np
from math import ceil, floor
from collections import OrderedDict
from typing import Dict, List, Tuple

from agent_ppo.conf.conf import Config, DimConfig, Args
from agent_ppo.feature.obs_decompressor import ObsDecompressor
from agent_ppo.model.sub_models import (
    HeroImageEncoder, HeroEncoder, MonsterEncoder, SoldierEncoder, OrganEncoder,
    BulletEncoder, GlobalFeatureEncoder, TeamFeatureMerger,
    LNLSTMFusionEncoder, PolicyValueHead, CollaborationHead
)


class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.single_lstm_unit_size = self.lstm_unit_size // 3  # 1024
        self.bypass_hidden_size = Config.BYPASS_HIDDEN_SIZE
        self.use_noisy_net = Config.USE_NOISY_NET
        self.lstm_time_steps = 1
        self.hero_label_size_list = Config.HERO_LABEL_SIZE_LIST

        self.img_feature_dim = int(DimConfig.DIM_OF_IMAGE[0])
        self.single_hero_feature_dim = int(DimConfig.DIM_OF_HERO_FRD[0])
        self.single_soldier_feature_dim = int(DimConfig.DIM_OF_SOLDIER_FRD[0])
        self.single_organ_feature_dim = int(DimConfig.DIM_OF_ORGAN_FRD[0])
        self.single_monster_feature_dim = int(DimConfig.DIM_OF_MONSTER[0])
        self.single_bullet_feature_dim = int(DimConfig.DIM_OF_BULLET_HERO[0])
        self.single_cake_feature_dim = int(Args.DIM_CAKE)
        self.global_feature_dim = int(DimConfig.DIM_OF_GLOBAL[0])

        self.all_hero_feature_dim = (
            int(np.sum(DimConfig.DIM_OF_HERO_FRD)) +
            int(np.sum(DimConfig.DIM_OF_HERO_EMY))
        )
        self.all_soldier_feature_dim = (
            int(np.sum(DimConfig.DIM_OF_SOLDIER_FRD)) +
            int(np.sum(DimConfig.DIM_OF_SOLDIER_EMY))
        )
        self.all_organ_feature_dim = (
            int(np.sum(DimConfig.DIM_OF_ORGAN_FRD)) +
            int(np.sum(DimConfig.DIM_OF_ORGAN_EMY))
        )
        self.all_monster_feature_dim = int(np.sum(DimConfig.DIM_OF_MONSTER))
        self.all_bullet_feature_dim = (
            int(np.sum(DimConfig.DIM_OF_BULLET_HERO)) +
            int(np.sum(DimConfig.DIM_OF_BULLET_ORGAN))
        )

        self.hero_num = Config.HERO_NUM
        self.min_policy = Config.MIN_POLICY
        self.clip_param = Config.CLIP_PARAM
        self.var_beta = Config.BETA_START
        self.obs_decompressor = ObsDecompressor()

        self.hero_image_encoder = HeroImageEncoder(in_channels=Config.feature_img_shape[-3])
        self.hero_encoder = HeroEncoder(hero_feat_dim=self.single_hero_feature_dim)
        self.monster_encoder = MonsterEncoder(monster_feat_dim=self.single_monster_feature_dim)
        self.soldier_encoder = SoldierEncoder(soldier_feat_dim=self.single_soldier_feature_dim)
        self.organ_encoder = OrganEncoder(organ_feat_dim=self.single_organ_feature_dim)
        self.bullet_encoder = BulletEncoder(bullet_feat_dim=self.single_bullet_feature_dim)
        self.global_feature_encoder = GlobalFeatureEncoder(location_feat_dim=self.single_cake_feature_dim)

        self.team_feature_merger = TeamFeatureMerger(total_input_dim=896, final_dim=512, pool_dim=128)
        self.lstm_fusion_encoder = LNLSTMFusionEncoder(
            input_dim=512,
            lstm_hidden_size=self.single_lstm_unit_size,
            bypass_hidden_size=self.bypass_hidden_size,
            bypass_pool_dim=64,
        )
        self.policy_value_head = PolicyValueHead(
            input_dim=self.single_lstm_unit_size+self.bypass_hidden_size,
            img_feature_size=256,
            action_dims=self.hero_label_size_list,
            target_entity_count=self.hero_label_size_list[-1],
            use_noisy_net=self.use_noisy_net
        )
        self.collaboration_head = CollaborationHead(
            input_dim=self.single_lstm_unit_size + self.bypass_hidden_size,
            context_dim=Config.COLLABORATION_CONTEXT_SIZE,
            target_count=Config.COLLABORATION_TARGET_SIZE,
            position_count=Config.COLLABORATION_POSITION_SIZE,
        )
        # self.to_scripted()

    def set_train_mode(self):
        self.lstm_time_steps = Config.LSTM_TIME_STEPS
        self.train()

    def set_eval_mode(self):
        self.lstm_time_steps = 1
        self.eval()

    def forward(self, data_list, inference=True):
        # (3, B, L, Config.feature_shape[0]), (B, D_lstm), (B, D_lstm)
        feature_vec, lstm_hidden_init, lstm_cell_init = data_list[:3]
        feature_vec = self.obs_decompressor.decompress(feature_vec)
        # print(f"{'='*30}{feature_vec.shape=}, {lstm_hidden_init.shape=}, {lstm_cell_init.shape=}{'='*30}")
        H, B, L = feature_vec.shape[:3]  # (3, B, L)
        if len(data_list) > 3:
            collaboration_context = data_list[3].reshape(B, L, Config.COLLABORATION_CONTEXT_SIZE)
        else:
            collaboration_context = torch.zeros(
                B,
                L,
                Config.COLLABORATION_CONTEXT_SIZE,
                dtype=feature_vec.dtype,
                device=feature_vec.device,
            )
            collaboration_context[..., 0] = 1.0
            collaboration_context[..., 3] = 1.0

        # 特征向量分割 (3, B*L, Config.feature_shape[0])
        feature_vec = feature_vec.reshape(H, B*L, -1)
        feature_vec_split_list = feature_vec.split(
            [
                self.img_feature_dim,
                self.all_hero_feature_dim,
                self.all_soldier_feature_dim,
                self.all_monster_feature_dim,
                self.all_organ_feature_dim,
                self.all_bullet_feature_dim,
                self.global_feature_dim,
            ], dim=-1
        )
        hero_vec_list = feature_vec_split_list[1].split(  # 英雄
            [
                int(np.sum(DimConfig.DIM_OF_HERO_FRD)),
                int(np.sum(DimConfig.DIM_OF_HERO_EMY)),
            ], dim=-1
        )
        soldier_vec_list = feature_vec_split_list[2].split(  # 小兵
            [
                int(np.sum(DimConfig.DIM_OF_SOLDIER_FRD)),
                int(np.sum(DimConfig.DIM_OF_SOLDIER_EMY)),
            ], dim=-1
        )
        monster_vec = feature_vec_split_list[3]  # 野怪
        organ_vec_list = feature_vec_split_list[4].split(  # 防御塔
            [
                int(np.sum(DimConfig.DIM_OF_ORGAN_FRD)),
                int(np.sum(DimConfig.DIM_OF_ORGAN_EMY)),
            ], dim=-1
        )
        bullet_vec_list = feature_vec_split_list[5].split(  # 子弹
            [
                int(np.sum(DimConfig.DIM_OF_BULLET_HERO)),
                int(np.sum(DimConfig.DIM_OF_BULLET_ORGAN)),
            ], dim=-1
        )

        img = feature_vec_split_list[0].reshape(H, B*L, *DimConfig.SHAPE_OF_IMAGE)  # 当前英雄的周围图像
        global_feature = feature_vec_split_list[6]  # 全局特征

        hero_frd = hero_vec_list[0]
        hero_emy = hero_vec_list[1]
        main_hero = torch.stack(  # (H, L, MAIN_HERO_DIM)
            [
                hero_frd[
                    hero_idx,
                    :,
                    hero_idx * self.single_hero_feature_dim : (hero_idx + 1) * self.single_hero_feature_dim,
                ]
                for hero_idx in range(H)
            ],
            dim=0,
        )
        soldier_frd = soldier_vec_list[0]
        soldier_emy = soldier_vec_list[1]
        monster = monster_vec
        organ_frd = organ_vec_list[0]
        organ_emy = organ_vec_list[1]
        bullet_hero = bullet_vec_list[0]
        bullet_organ = bullet_vec_list[1]

        # from pprint import pprint
        # def fn(x):
        #     ret = []
        #     if isinstance(x, (tuple, list)):
        #         for t in x:
        #             ret.append(t.shape)
        #     else:
        #         ret.append(x.shape)
        #     return ret, len(ret)
        # debug_data = {
        #     'img': fn(img),
        #     'global_feature': fn(global_feature),
        #     'main_hero': fn(main_hero),
        #     'hero_frd': fn(hero_frd),
        #     'hero_emy': fn(hero_emy),
        #     'soldier_frd': fn(soldier_frd),
        #     'soldier_emy': fn(soldier_emy),
        #     'monster': fn(monster),
        #     'organ_frd': fn(organ_frd),
        #     'organ_emy': fn(organ_emy),
        #     'bullet_hero': fn(bullet_hero),
        #     'bullet_organ': fn(bullet_organ),
        # }
        # print(f"{'='*30}[DEBUG] debug_data:{'='*30}")
        # pprint(debug_data)

        img_feature = self.hero_image_encoder(img)
        hero_emy_out, hero_frd_out, main_hero_out, hero_tar_embeds = self.hero_encoder(hero_emy, hero_frd, main_hero)
        monster_out, monster_tar_embeds = self.monster_encoder(monster)
        soldier_frd_out, soldier_emy_out, soldier_emy_tar_embeds = self.soldier_encoder(soldier_frd, soldier_emy)
        organ_frd_out, organ_emy_out, organ_emy_tar_embeds = self.organ_encoder(organ_frd, organ_emy)
        bullet_hero_out, bullet_organ_out = self.bullet_encoder(bullet_hero, bullet_organ)
        global_feature_out = self.global_feature_encoder(global_feature)

        # entities:                    8                  20                   10                      1
        tar_embeds = torch.cat([hero_tar_embeds, monster_tar_embeds, soldier_emy_tar_embeds, organ_emy_tar_embeds], dim=2)  # (H, B*L, 39, 32)
        collaboration_target_embeds = torch.cat(
            [
                hero_tar_embeds[:, :, :4],
                monster_tar_embeds,
                soldier_emy_tar_embeds,
                organ_emy_tar_embeds,
            ],
            dim=2,
        )
        merge_feature = torch.cat([  # (H, B*L, 896) 256+128*3+32+32*2+32*2+32*2+32=896
            img_feature,
            hero_emy_out, hero_frd_out, main_hero_out,
            monster_out,
            soldier_frd_out, soldier_emy_out,
            organ_frd_out, organ_emy_out,
            bullet_hero_out, bullet_organ_out,
            global_feature_out
        ],  dim=-1)

        # 同队信息共享 [H, B*L, 512]
        shared_merge_feature = self.team_feature_merger(merge_feature)
        lstm_inputs = shared_merge_feature.reshape(H, B, L, 512)
        # (H, B, L, 1024), (B, H*1024), (B, H*1024)
        lstm_outputs, lstm_hidden_init, lstm_cell_init = self.lstm_fusion_encoder(lstm_inputs, lstm_hidden_init, lstm_cell_init)

        ai_slot_weights = collaboration_context[..., :H]
        ai_lstm = torch.sum(
            lstm_outputs.permute(1, 2, 0, 3) * ai_slot_weights.unsqueeze(-1),
            dim=2,
        )
        collaboration_target_embeds = collaboration_target_embeds.reshape(
            H, B, L, Config.COLLABORATION_TARGET_SIZE, 32
        ).permute(1, 2, 0, 3, 4)
        ai_target_embeds = torch.sum(
            collaboration_target_embeds * ai_slot_weights.unsqueeze(-1).unsqueeze(-1),
            dim=2,
        )
        collaboration_logits, collaboration_value = self.collaboration_head(
            ai_lstm, collaboration_context, ai_target_embeds
        )

        # [(H, B, L, 1)], [(H, B, L, 13), (H, B, L, 25), (H, B, L, 42), (H, B, L, 42), (H, B, L, 39)]
        value_list, logits_list = self.policy_value_head(lstm_outputs, img_feature, tar_embeds)

        rst_list = [
            logits_list,            # list or (3, B, L, 161)
            value_list,             # list or (3, B, L, 1)
            lstm_cell_init,         # (B, D_lstm)
            lstm_hidden_init,       # (B, D_lstm)
            collaboration_logits,
            collaboration_value,
        ]

        if inference:
            rst_list[0] = torch.cat(logits_list, dim=-1)
            rst_list[1] = torch.cat(value_list, dim=-1)
            rst_list[4] = torch.cat(collaboration_logits, dim=-1)
            
        return rst_list

    def compute_loss(self, data_list, collaboration_data, rst_list):
        hero_data = data_list

        label_list = rst_list[0]
        val_list = rst_list[1]  # 1种输出头

        label_task_count = len(self.hero_label_size_list)
        hero_legal_action_flag_list = hero_data[1 : (1 + label_task_count)]
        hero_reward = hero_data[(1 + label_task_count)]  # (..., 1)
        hero_advantage = hero_data[(2 + label_task_count)]
        hero_action_list = hero_data[(3 + label_task_count) : (3 + label_task_count * 2)]
        hero_probability_list = hero_data[(3 + label_task_count * 2) : (3 + label_task_count * 3)]
        hero_frame_is_train = hero_data[(3 + label_task_count * 3)]
        hero_weight_list = hero_data[(4 + label_task_count * 3) : (4 + label_task_count * 4)]
        hero_fc_label_result = label_list
        hero_value_result = torch.cat(val_list, dim=-1)  # (..., 1)
        hero_label_size_list = self.hero_label_size_list

        _hero_legal_action_flag_list = hero_legal_action_flag_list
        _hero_reward = hero_reward  # (..., 1)
        _hero_advantage = hero_advantage.squeeze(-1)
        _hero_action_list = [item.squeeze(-1) for item in hero_action_list]
        _hero_probability_list = hero_probability_list
        _hero_frame_is_train = hero_frame_is_train.squeeze(-1)
        _hero_weight_list = [item.squeeze(-1) for item in hero_weight_list]
        _hero_fc_label_result = hero_fc_label_result
        _hero_value_result = hero_value_result  # (..., 1)
        _hero_label_size_list = hero_label_size_list

        train_frame_count = _hero_frame_is_train.sum(dim=tuple(range(1, _hero_frame_is_train.ndim)))
        train_frame_count = torch.clamp(train_frame_count, min=1.0)

        value_cost = torch.square((_hero_reward - _hero_value_result)) * _hero_frame_is_train.unsqueeze(-1)  # (3, B, L, 1), (3, B, L, 1), (3, B, L, 1)
        value_cost = 0.5 * value_cost.sum(dim=tuple(range(1, value_cost.ndim))) / train_frame_count  # shpae=(3,)

        label_probability_list = []

        policy_cost = torch.zeros((), dtype=_hero_value_result.dtype, device=_hero_value_result.device)
        boundary = torch.tensor(1e20, dtype=_hero_value_result.dtype, device=_hero_value_result.device)
        for task_index, _ in enumerate(_hero_label_size_list):
            one_hot_actions = nn.functional.one_hot(
                _hero_action_list[task_index].long(),
                _hero_label_size_list[task_index],
            )
            legal_action_flag_list_max_mask = (1 - _hero_legal_action_flag_list[task_index]) * boundary
            label_logits_subtract_max = torch.clamp(
                _hero_fc_label_result[task_index]
                - torch.max(
                    _hero_fc_label_result[task_index] - legal_action_flag_list_max_mask,
                    dim=-1,
                    keepdim=True,
                ).values,
                -boundary,
                1,
            )

            label_exp_logits = (
                _hero_legal_action_flag_list[task_index] * torch.exp(label_logits_subtract_max) + self.min_policy
            )
            label_sum_exp_logits = label_exp_logits.sum(-1, keepdim=True)

            label_probability = 1.0 * label_exp_logits / label_sum_exp_logits
            label_probability_list.append(label_probability)

            policy_p = (one_hot_actions * label_probability).sum(-1)
            policy_log_p = torch.log(policy_p)
            old_policy_p = (one_hot_actions * _hero_probability_list[task_index]).sum(-1)
            old_policy_log_p = torch.log(old_policy_p)
            final_log_p = policy_log_p - old_policy_log_p
            ratio = torch.exp(final_log_p)
            clip_ratio = ratio.clamp(0.0, 3.0)

            surr1 = clip_ratio * _hero_advantage
            surr2 = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param) * _hero_advantage
            tmp_a = torch.minimum(surr1, surr2) * (_hero_weight_list[task_index].float()) * _hero_frame_is_train

            tmp_b = (_hero_weight_list[task_index].float()) * _hero_frame_is_train

            policy_cost = policy_cost - torch.sum(tmp_a, dim=tuple(range(1, tmp_a.ndim))) / torch.clamp(
                torch.sum(tmp_b, dim=tuple(range(1, tmp_b.ndim))), min=1.0
            )

        entropy_cost = torch.zeros((), dtype=_hero_value_result.dtype, device=_hero_value_result.device)
        for task_index, _ in enumerate(_hero_label_size_list):
            temp_entropy_loss = -torch.sum(
                label_probability_list[task_index]
                * _hero_legal_action_flag_list[task_index]
                * torch.log(label_probability_list[task_index]),
                dim=-1,
            )
            temp_entropy_loss = -torch.sum(
                (temp_entropy_loss * _hero_weight_list[task_index].float() * _hero_frame_is_train),
                dim=tuple(range(1, _hero_frame_is_train.ndim)),
            ) / torch.clamp(
                torch.sum(
                    _hero_weight_list[task_index].float() * _hero_frame_is_train,
                    dim=tuple(range(1, _hero_frame_is_train.ndim)),
                ),
                min=1.0,
            )
            entropy_cost = entropy_cost + temp_entropy_loss

        collaboration_value_cost, collaboration_policy_cost, collaboration_entropy_cost = (
            self._compute_collaboration_loss(collaboration_data, rst_list[4], rst_list[5])
        )
        total_loss = (value_cost + policy_cost + self.var_beta * entropy_cost).sum()
        total_loss = total_loss + collaboration_value_cost + collaboration_policy_cost
        total_loss = total_loss + self.var_beta * collaboration_entropy_cost

        return total_loss, [
            value_cost,
            policy_cost,
            entropy_cost,
            collaboration_value_cost,
            collaboration_policy_cost,
            collaboration_entropy_cost,
        ]

    def _compute_collaboration_loss(self, data, logits_list, value_result):
        task_count = len(Config.COLLABORATION_LABEL_SIZE_LIST)
        legal_action_list = data[1 : 1 + task_count]
        reward = data[1 + task_count]
        advantage = data[2 + task_count].squeeze(-1)
        action_list = [item.squeeze(-1) for item in data[3 + task_count : 3 + task_count * 2]]
        probability_list = data[3 + task_count * 2 : 3 + task_count * 3]
        frame_is_train = data[3 + task_count * 3].squeeze(-1)
        weight_list = [item.squeeze(-1) for item in data[4 + task_count * 3 : 4 + task_count * 4]]

        train_frame_count = torch.clamp(frame_is_train.sum(), min=1.0)
        value_cost = 0.5 * torch.sum(
            torch.square(reward - value_result) * frame_is_train.unsqueeze(-1)
        ) / train_frame_count

        policy_cost = torch.zeros((), dtype=value_result.dtype, device=value_result.device)
        entropy_cost = torch.zeros((), dtype=value_result.dtype, device=value_result.device)
        boundary = torch.tensor(1e20, dtype=value_result.dtype, device=value_result.device)

        for task_index, task_size in enumerate(Config.COLLABORATION_LABEL_SIZE_LIST):
            legal_action = legal_action_list[task_index]
            logits = logits_list[task_index]
            one_hot_action = nn.functional.one_hot(action_list[task_index].long(), task_size)
            max_mask = (1 - legal_action) * boundary
            logits = torch.clamp(
                logits - torch.max(logits - max_mask, dim=-1, keepdim=True).values,
                -boundary,
                1,
            )
            exp_logits = legal_action * torch.exp(logits) + self.min_policy
            probability = exp_logits / exp_logits.sum(dim=-1, keepdim=True)

            policy_p = torch.sum(one_hot_action * probability, dim=-1)
            old_policy_p = torch.sum(one_hot_action * probability_list[task_index], dim=-1)
            ratio = torch.exp(torch.log(policy_p) - torch.log(old_policy_p))
            clip_ratio = ratio.clamp(0.0, 3.0)
            surr1 = clip_ratio * advantage
            surr2 = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param) * advantage
            train_weight = weight_list[task_index].float() * frame_is_train
            policy_cost = policy_cost - torch.sum(torch.minimum(surr1, surr2) * train_weight) / torch.clamp(
                train_weight.sum(), min=1.0
            )

            entropy = -torch.sum(probability * legal_action * torch.log(probability), dim=-1)
            entropy_cost = entropy_cost - torch.sum(entropy * train_weight) / torch.clamp(
                train_weight.sum(), min=1.0
            )

        return value_cost, policy_cost, entropy_cost

    def to_scripted(self, device='cpu'):
        """
        将关键的子模块转换为TorchScript等效版本以进行加速。
        此方法会就地修改模型。为了获得最佳性能，请在加载完权重后、推理前调用。

        Args:
            device (str): 用于创建示例张量和放置模型的设备。

        Returns:
            torch.nn.Module: 经过脚本化处理的模型自身。
        """
        self.to(device)
        self.eval()

        print("开始将子模块转换为 TorchScript...")
        
        try:
            H, BL = 3, 1
            dummy_img = torch.randn(H, BL, *DimConfig.SHAPE_OF_IMAGE, device=device)
            self.hero_image_encoder = torch.jit.trace(self.hero_image_encoder, (dummy_img,))
            print("  - hero_image_encoder [Traced]")

            dummy_monster = torch.randn(H, BL, self.all_hero_feature_dim, device=device)
            self.hero_encoder = torch.jit.script(self.hero_encoder)
            print("  - hero_encoder [Scripted]")

            dummy_monster = torch.randn(H, BL, self.all_monster_feature_dim, device=device)
            self.monster_encoder = torch.jit.trace(self.monster_encoder, (dummy_monster,))
            print("  - monster_encoder [Traced]")

            dummy_frd_soldier = torch.randn(H, BL, int(np.sum(DimConfig.DIM_OF_SOLDIER_FRD)), device=device)
            dummy_emy_soldier = torch.randn(H, BL, int(np.sum(DimConfig.DIM_OF_SOLDIER_EMY)), device=device)
            self.soldier_encoder = torch.jit.trace(self.soldier_encoder, (dummy_frd_soldier, dummy_emy_soldier))
            print("  - soldier_encoder [Traced]")
            
        except Exception as e:
            print(f"追踪过程中出现错误: {e}")
            print("请检查模块的forward方法和示例输入的维度。")
            return self

        try:
            self.lstm_fusion_encoder = torch.jit.script(self.lstm_fusion_encoder)
            print("  - lstm_fusion_encoder [Scripted]")

            self.policy_value_head = torch.jit.script(self.policy_value_head)
            print("  - policy_value_head [Scripted]")

            self.collaboration_head = torch.jit.script(self.collaboration_head)
            print("  - collaboration_head [Scripted]")

        except Exception as e:
            print(f"脚本化过程中出现错误: {e}")
            print("请检查模块代码是否使用了TorchScript不支持的Python特性。")
            return self

        print("TorchScript 加速完成！")
        return self


if __name__ == '__main__':
    model = Model()

    # --- Start: Added Parameter Counting Logic ---
    
    # 1. Simple Total Parameter Count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"{'='*30} Model Parameter Summary {'='*30}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"{'='*80}")

    # 2. (Optional) Detailed Breakdown by Sub-Module
    print(f"\n{'='*30} Detailed Breakdown {'='*30}")
    total_params_check = 0
    for name, sub_model in model.named_children():
        sub_params = sum(p.numel() for p in sub_model.parameters() if p.requires_grad)
        total_params_check += sub_params
        print(f"{name:<25}: {sub_params:10,} parameters")
    print(f"{'-'*60}")
    print(f"{'Total Calculated':<25}: {total_params_check:10,} parameters")
    print(f"{'='*80}\n")
    
    # --- End: Added Parameter Counting Logic ---

    # model.set_train_mode()
    model.set_eval_mode()
    H, B, L = 3, 128, model.lstm_time_steps
    x = torch.zeros((H, B, L, Config.feature_shape[0]))
    lstm_hidden, lstm_cell = torch.zeros((B, Config.LSTM_UNIT_SIZE)), torch.zeros((B, Config.LSTM_UNIT_SIZE))
    data_list = [x, lstm_hidden, lstm_cell]

    import time
    for _ in range(5):
        model(data_list, inference=True)
    start_time = time.time()
    for _ in range(10):
        y = model(data_list, inference=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"No script time used: {(time.time() - start_time) / 10} sec")

    model.to_scripted()
    for _ in range(5):
        model(data_list, inference=True)
    start_time = time.time()
    for _ in range(10):
        y = model(data_list, inference=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"With script time used: {(time.time() - start_time) / 10} sec")

    print(y[0].shape, y[1].shape, y[2].shape, y[3].shape)
    
    torch.save(model.state_dict(), 'test_model.pkl')
    # torch.onnx.export(model, data_list, './onnx_model.onnx')
