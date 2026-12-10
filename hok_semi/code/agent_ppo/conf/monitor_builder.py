#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


from kaiwudrl.common.monitor.monitor_config_builder import MonitorConfigBuilder


def build_monitor():
    """
    # This function is used to create monitoring panel configurations for custom indicators.
    # 该函数用于创建自定义指标的监控面板配置。
    """
    monitor = MonitorConfigBuilder()

    config_dict = (
        monitor.title("智能决策1v1")
        .add_group(
            group_name="评估奖励",
            group_name_en="eval_reward",
        )
        .add_panel(
            name="累积回报",
            name_en="eval_reward",
            type="line",
        )
        .add_metric(
            metrics_name="eval_reward",
            expr="round(avg(eval_reward{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="血量奖励分量",
            name_en="eval_hp_point_weight",
            type="line",
        )
        .add_metric(
            metrics_name="eval_hp_point_weight",
            expr="round(avg(eval_hp_point_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="防御塔血量奖励分量",
            name_en="eval_tower_hp_point_weight",
            type="line",
        )
        .add_metric(
            metrics_name="eval_tower_hp_point_weight",
            expr="round(avg(eval_tower_hp_point_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="金币奖励分量",
            name_en="eval_money_weight",
            type="line",
        )
        .add_metric(
            metrics_name="eval_money_weight",
            expr="round(avg(eval_money_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="经验奖励分量",
            name_en="eval_exp_weight",
            type="line",
        )
        .add_metric(
            metrics_name="eval_exp_weight",
            expr="round(avg(eval_exp_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="蓝量奖励分量",
            name_en="eval_ep_rate_weight",
            type="line",
        )
        .add_metric(
            metrics_name="eval_ep_rate_weight",
            expr="round(avg(eval_ep_rate_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="死亡奖励分量",
            name_en="eval_death_weight",
            type="line",
        )
        .add_metric(
            metrics_name="eval_death_weight",
            expr="round(avg(eval_death_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="击杀奖励分量",
            name_en="eval_kill_weight",
            type="line",
        )
        .add_metric(
            metrics_name="eval_kill_weight",
            expr="round(avg(eval_kill_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="补刀奖励分量",
            name_en="eval_last_hit_weight",
            type="line",
        )
        .add_metric(
            metrics_name="eval_last_hit_weight",
            expr="round(avg(eval_last_hit_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="前进奖励分量",
            name_en="eval_forward_weight",
            type="line",
        )
        .add_metric(
            metrics_name="eval_forward_weight",
            expr="round(avg(eval_forward_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="召唤师技能过远惩罚分量",
            name_en="eval_summoner_skill_out_of_range_weight",
            type="line",
        )
        .add_metric(
            metrics_name="eval_summoner_skill_out_of_range_weight",
            expr="round(avg(eval_summoner_skill_out_of_range_weight{}), 0.01)",
        )
        .end_panel()
        .end_group()
        .add_group(
            group_name="训练奖励",
            group_name_en="train_reward",
        )
        .add_panel(
            name="累积回报",
            name_en="train_reward",
            type="line",
        )
        .add_metric(
            metrics_name="train_reward",
            expr="round(avg(train_reward{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="血量奖励分量",
            name_en="train_hp_point_weight",
            type="line",
        )
        .add_metric(
            metrics_name="train_hp_point_weight",
            expr="round(avg(train_hp_point_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="防御塔血量奖励分量",
            name_en="train_tower_hp_point_weight",
            type="line",
        )
        .add_metric(
            metrics_name="train_tower_hp_point_weight",
            expr="round(avg(train_tower_hp_point_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="金币奖励分量",
            name_en="train_money_weight",
            type="line",
        )
        .add_metric(
            metrics_name="train_money_weight",
            expr="round(avg(train_money_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="经验奖励分量",
            name_en="train_exp_weight",
            type="line",
        )
        .add_metric(
            metrics_name="train_exp_weight",
            expr="round(avg(train_exp_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="蓝量奖励分量",
            name_en="train_ep_rate_weight",
            type="line",
        )
        .add_metric(
            metrics_name="train_ep_rate_weight",
            expr="round(avg(train_ep_rate_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="死亡奖励分量",
            name_en="train_death_weight",
            type="line",
        )
        .add_metric(
            metrics_name="train_death_weight",
            expr="round(avg(train_death_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="击杀奖励分量",
            name_en="train_kill_weight",
            type="line",
        )
        .add_metric(
            metrics_name="train_kill_weight",
            expr="round(avg(train_kill_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="补刀奖励分量",
            name_en="train_last_hit_weight",
            type="line",
        )
        .add_metric(
            metrics_name="train_last_hit_weight",
            expr="round(avg(train_last_hit_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="前进奖励分量",
            name_en="train_forward_weight",
            type="line",
        )
        .add_metric(
            metrics_name="train_forward_weight",
            expr="round(avg(train_forward_weight{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="召唤师技能过远惩罚分量",
            name_en="train_summoner_skill_out_of_range_weight",
            type="line",
        )
        .add_metric(
            metrics_name="train_summoner_skill_out_of_range_weight",
            expr="round(avg(train_summoner_skill_out_of_range_weight{}), 0.01)",
        )
        .end_panel()
        .end_group()
        .add_group(
            group_name="算法指标",
            group_name_en="algorithm",
        )
        .add_panel(
            name="总损失",
            name_en="total_loss",
            type="line",
        )
        .add_metric(
            metrics_name="total_loss",
            expr="round(avg(total_loss{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="价值损失",
            name_en="value_loss",
            type="line",
        )
        .add_metric(
            metrics_name="value_loss",
            expr="round(avg(value_loss{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="策略损失",
            name_en="policy_loss",
            type="line",
        )
        .add_metric(
            metrics_name="policy_loss",
            expr="round(avg(policy_loss{}), 0.01)",
        )
        .end_panel()
        .add_panel(
            name="熵损失",
            name_en="entropy_loss",
            type="line",
        )
        .add_metric(
            metrics_name="entropy_loss",
            expr="round(avg(entropy_loss{}), 0.01)",
        )
        .end_panel()
        .end_group()
        .build()
    )
    return config_dict
