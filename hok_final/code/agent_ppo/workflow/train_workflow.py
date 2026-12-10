#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import os
import time
import random
import numpy as np
from agent_ppo.feature.definition import (
    sample_process,
    build_frame,
    FrameCollector,
    NONE_ACTION,
    NONE_COL_ACTION,
    lineup_iterator,
)
from agent_ppo.conf.conf import GameConfig
# from tools.env_conf_manager import EnvConfManager
from agent_ppo.workflow.env_conf_manager import EnvConfManager
from tools.model_pool_utils import get_valid_model_pool
from tools.metrics_utils import get_training_metrics
from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery

from agent_ppo.debug.debug_agent import DebugAgent
from agent_ppo.feature.unpack_state_dict import Info
from agent_ppo.feature.reward_manager import RewardManager
from agent_ppo.feature.official_metrics import extract_official_hero_metrics


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    # Whether the agent is training, corresponding to do_learns
    # 智能体是否进行训练
    do_learns = [True, True]
    last_save_model_time = time.time()

    # Create environment configuration manager instance
    # 创建对局配置管理器实例
    env_conf_manager = EnvConfManager(
        config_path="agent_ppo/conf/train_env_conf.toml",
        logger=logger,
    )

    # Create EpisodeRunner instance
    # 创建 EpisodeRunner 实例
    episode_runner = EpisodeRunner(
        env=envs[0],
        agents=agents,
        logger=logger,
        monitor=monitor,
        env_conf_manager=env_conf_manager,
    )

    while True:
        # Run episodes and collect data
        # 运行对局并收集数据
        for g_data in episode_runner.run_episodes():
            for index, (d_learn, agent) in enumerate(zip(do_learns, agents)):
                if d_learn and len(g_data[index]) > 0:
                    # The learner trains in a while true loop, here learn actually sends samples
                    # learner 采用 while true 训练，此处 learn 实际为发送样本
                    agent.send_sample_data(g_data[index])
            g_data.clear()

            now = time.time()
            if now - last_save_model_time > GameConfig.MODEL_SAVE_INTERVAL:
                agents[0].save_model()
                last_save_model_time = now


class EpisodeRunner:
    def __init__(self, env, agents, logger, monitor, env_conf_manager):
        self.env = env
        self.agents = agents
        self.agent_num = len(agents)
        self.logger = logger
        self.monitor = monitor
        self.env_conf_manager = env_conf_manager
        self.lineup_iterator = lineup_iterator([132, 141, 193])
        self.frame_collector = FrameCollector(self.agent_num)
        self.reward_manager = RewardManager()
        self.episode_cnt = 0
        if GameConfig.debug_agent:
            print(f"{'='*30}Start DEBUG Agent{'='*30}")
            self.debug_agents = [DebugAgent(), DebugAgent()]
            self.debug_info = [Info(), Info()]

    def run_episodes(self):
        # Single environment process
        # 单局流程
        while True:
            if GameConfig.debug_agent and self.episode_cnt == GameConfig.debug_max_run_episodes:
                print(f"{'='*30}Finish DEBUG Agent{'='*30}")
                exit()
            # Retrieving training metrics
            # 获取训练中的指标
            if self.episode_cnt % 10 == 0:
                training_metrics = get_training_metrics(self.logger)

            # Update environment configuration
            # Can use a list of length 2 to pass in the lineup id of the current game
            # 更新对局配置, 可以用长度为2的列表传入当前对局的官方智能体id
            official_lineup_ids = next(self.lineup_iterator)
            usr_conf, is_eval, monitor_side = self.env_conf_manager.update_config(official_lineup_ids)

            # Start a new environment
            # 启动新对局，返回初始环境状态
            env_obs = self.env.reset(usr_conf=usr_conf)
            # Disaster recovery
            # 容灾
            if handle_disaster_recovery(env_obs, self.logger):
                break
            observation = env_obs["observation"]
            extra_info = env_obs["extra_info"]

            # DEBUG
            self.try_save_frame(observation)

            # Reset agents
            # 重置智能体
            self.reset_agents(observation)

            # Reset additional rewards and process the initial frame.
            # 重置额外奖励并处理初始帧。
            self.reward_manager.reset()
            self._update_reward_manager(observation, monitor_side)

            # Reset environment frame collector
            # 重置环境帧收集器
            self.frame_collector.reset(num_agents=self.agent_num)

            # Game variables
            # 对局变量
            self.episode_cnt += 1
            frame_no = 0
            total_reward_dicts = [{} for _ in range(self.agent_num)]

            is_train_test = os.environ.get("is_train_test", "False").lower() == "true"
            self.logger.info(f"Episode {self.episode_cnt} start, usr_conf is {usr_conf}")

            # Reward initialization
            # 回报初始化
            for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                if do_sample:
                    for hero_info in observation[str(i)]["heroes"]:
                        total_reward_dicts[i][hero_info["config_id"]] = hero_info["reward"][-1]

            while True:
                # Initialize the default actions. If the agent does not make a decision, env.step uses the default action.
                # 初始化默认的actions，如果智能体不进行决策，则env.step使用默认action
                hero_actions = []
                collaboration_actions = []
                is_send = False

                if GameConfig.debug_agent:
                    for i in range(2):
                        self.debug_info[i].update(observation[str(i)])
                        hero_action, collaboration_action = self.debug_agents[i].act(self.debug_info[i])
                        hero_actions.append(hero_action)
                        collaboration_actions.append(collaboration_action)
                else:
                    for i, (do_predict, do_sample, agent) in enumerate(zip(self.do_predicts, self.do_samples, self.agents)):
                        if do_predict:
                            if not is_eval:
                                hero_action, collaboration_action = agent.predict(observation[str(i)])
                            else:
                                hero_action, collaboration_action = agent.exploit(observation[str(i)])
                            hero_actions.append(hero_action)
                            collaboration_actions.append(collaboration_action)

                            # Only sample when do_sample=True and is_eval=False
                            # 评估对局数据不采样，不是训练中最新模型产生的数据不采样
                            if not is_eval and do_sample:
                                rewards, slot_rewards, collaboration_reward = self._rewards_by_slot(
                                    observation[str(i)], i
                                )
                                if len(self.frame_collector) >= GameConfig.SEND_SAMPLE_NUM:
                                    slot_values = [0.0] * GameConfig.HERO_NUM
                                    for hero_index, hero_slot in enumerate(agent.obs_data.hero_slots):
                                        slot_values[hero_slot] = agent.act_data[hero_index].value
                                    self.frame_collector.save_last_frame(
                                        agent_id=i,
                                        reward=slot_rewards,
                                        value_s=slot_values,
                                        collaboration_reward=collaboration_reward,
                                        collaboration_value=agent.collaboration_act_data.value,
                                    )
                                    is_send = True
                                else:
                                    frame = build_frame(
                                        agent,
                                        observation[str(i)],
                                        rewards,
                                        collaboration_reward,
                                    )
                                    self.frame_collector.save_frame(frame, agent_id=i)
                        else:
                            hero_actions.append(NONE_ACTION)
                            collaboration_actions.append(NONE_COL_ACTION)

                # Step forward
                # 推进环境到下一帧，得到新的状态
                env_reward, env_obs = self.env.step([hero_actions, collaboration_actions])
                # Disaster recovery
                # 容灾
                if handle_disaster_recovery(env_obs, self.logger):
                    break

                frame_no = env_obs["frame_no"]
                observation = env_obs["observation"]
                extra_info = env_obs["extra_info"]
                terminated = env_obs["terminated"]
                truncated = env_obs["truncated"]

                self._update_reward_manager(observation, monitor_side)

                # DEBUG
                self.try_save_frame(observation)

                # Reward generation
                # 计算回报，作为当前环境状态observation的一部分
                for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                    if do_sample:
                        for hero_info in observation[str(i)]["heroes"]:
                            total_reward_dicts[i][hero_info["config_id"]] += hero_info["reward"][-1]

                # Normal end or timeout exit, run train_test will exit early
                # 正常结束或超时退出，运行train_test时会提前退出
                is_gameover = terminated or truncated or (is_train_test and frame_no >= GameConfig.debug_total_frames)
                if is_gameover or is_send:
                    if is_gameover:
                        self.logger.info(
                            f"episode_{self.episode_cnt} terminated in fno_{frame_no}, truncated:{truncated}, eval:{is_eval}, reward_sum:{total_reward_dicts[monitor_side]}"
                        )
                        self._report_official_metrics(
                            observation[str(monitor_side)],
                            official_lineup_ids[monitor_side],
                            monitor_side,
                            is_eval,
                        )

                        if is_eval:
                            total_reward = sum(total_reward_dicts[monitor_side].values()) / len(
                                total_reward_dicts[monitor_side]
                            )
                            if self.monitor:
                                monitor_data = {"reward": total_reward}
                                self.monitor.put_data({os.getpid(): monitor_data})
                        elif not is_send:
                            # Reward for saving the last state of the environment
                            # 保存环境最后状态的reward
                            for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                                if not is_eval and do_sample:
                                    rewards, slot_rewards, collaboration_reward = self._rewards_by_slot(
                                        observation[str(i)], i
                                    )
                                    self.frame_collector.save_last_frame(
                                        agent_id=i,
                                        reward=slot_rewards,
                                        collaboration_reward=collaboration_reward,
                                    )

                    # Sample process
                    # 进行样本处理，准备训练
                    if len(self.frame_collector) > 0 and not is_eval:
                        list_agents_samples = sample_process(self.frame_collector)
                        self.logger.info(
                            f"is_gameover({is_gameover}), is_send({is_send}), len(frame_collector) is {len(self.frame_collector)}"
                        )
                        yield list_agents_samples
                        self.frame_collector.reset(num_agents=self.agent_num)

                    if is_gameover:
                        break

    def _rewards_by_slot(self, observation, agent_id):
        official_rewards = []
        rewards = []
        slot_rewards = [0.0] * GameConfig.HERO_NUM
        for hero_info in observation["heroes"]:
            hero_slot = GameConfig.HERO_CONFIG_IDS.index(hero_info["config_id"])
            official_reward = hero_info["reward"][-1]
            reward = float(
                official_reward + self.reward_manager.extra_rewards[agent_id, hero_slot]
            )
            official_rewards.append(official_reward)
            rewards.append(reward)
            slot_rewards[hero_slot] = reward
        ai_slot = self.reward_manager.ai_slots[agent_id]
        collaboration_extra_reward = (
            self.reward_manager.extra_rewards[agent_id, ai_slot] if ai_slot is not None else 0.0
        )
        collaboration_reward = float(np.mean(official_rewards) + collaboration_extra_reward)
        return rewards, slot_rewards, collaboration_reward

    def _update_reward_manager(self, observation, monitor_side):
        self.reward_manager.update(observation)
        event = self.reward_manager.baojun_event
        if event is None:
            return

        frame_no = observation["0"]["frame_state"]["frame_no"]
        slot_rewards = event["slot_rewards"].tolist()
        monitor_camp = self.reward_manager.infos[monitor_side].player_camp
        monitor_ai_slot = self.reward_manager.ai_slots[monitor_side]
        monitor_ai_reward = float(
            event["slot_rewards"][monitor_side, monitor_ai_slot]
            if monitor_ai_slot is not None
            else 0.0
        )
        monitor_team_reward = float(event["slot_rewards"][monitor_side].sum())
        monitor_kill_count = self.reward_manager.kill_baojun_count[monitor_camp]
        self.logger.info(
            f"episode_{self.episode_cnt} frame_{frame_no} kill_baojun_reward, "
            f"monitor_camp:{monitor_camp + 1}, killer_camp:{event['killer_camp'] + 1}, "
            f"kill_count:{event['kill_count']}, team_reward:{event['team_reward']}, "
            f"monitor_ai_reward:{monitor_ai_reward}, monitor_team_reward:{monitor_team_reward}, "
            f"slot_rewards:{slot_rewards}"
        )
        if self.monitor:
            self.monitor.put_data(
                {
                    os.getpid(): {
                        "kill_baojun_reward": monitor_ai_reward,
                        "kill_baojun_team_reward": monitor_team_reward,
                        "kill_baojun_count": monitor_kill_count,
                    }
                }
            )

    def _report_official_metrics(self, observation, hero_config_id, monitor_side, is_eval):
        metrics = extract_official_hero_metrics(observation, hero_config_id)
        if metrics is None:
            self.logger.warning(
                f"episode_{self.episode_cnt} official terminal metrics missing, "
                f"monitor_side:{monitor_side}, hero_config_id:{hero_config_id}"
            )
            return

        self.logger.info(
            f"episode_{self.episode_cnt} official terminal metrics, "
            f"monitor_side:{monitor_side}, hero_config_id:{hero_config_id}, "
            f"is_eval:{is_eval}, source:frame_state.hero_states, metrics:{metrics}"
        )
        if self.monitor and not is_eval:
            self.monitor.put_data({os.getpid(): metrics})

    def reset_agents(self, observation):
        opponent_agent = self.env_conf_manager.get_opponent_agent()
        monitor_side = self.env_conf_manager.get_monitor_side()
        is_train_test = os.environ.get("is_train_test", "False").lower() == "true"

        # The 'do_predicts' specifies which agents are to perform model predictions.
        # do_predicts 指定哪些智能体要进行模型预测
        # The 'do_samples' specifies which agents are to perform training sampling.
        # do_samples 指定哪些智能体要进行训练采样
        self.do_predicts = [True, True]
        self.do_samples = [True, True]

        # Load model according to the configuration
        # 根据对局配置加载模型
        for i, agent in enumerate(self.agents):
            # Report the latest model in the training camp to the monitor
            # 训练中最新模型所在阵营上报监控
            if i == monitor_side:
                # monitor_side uses the latest model
                # monitor_side 使用最新模型
                agent.load_model(id="latest")
            else:
                if opponent_agent == "common_ai":
                    # common_ai does not need to load a model, no need to predict
                    # 如果对手是 common_ai 则不需要加载模型, 也不需要进行预测
                    self.do_predicts[i] = False
                    self.do_samples[i] = False
                elif opponent_agent == "selfplay":
                    # Training model, "latest" - latest model, "random" - random model from the model pool
                    # 加载训练过的模型，可以选择最新模型，也可以选择随机模型 "latest" - 最新模型, "random" - 模型池中随机模型
                    agent.load_model(id="latest")
                else:
                    # Opponent model, model_id is checked from kaiwu.json
                    # 选择kaiwu.json中设置的对手模型, model_id 即 opponent_agent，必须设置正确否则报错
                    eval_candidate_model = get_valid_model_pool(self.logger)
                    if int(opponent_agent) not in eval_candidate_model:
                        raise Exception(f"opponent_agent model_id {opponent_agent} not in {eval_candidate_model}")
                    else:
                        if is_train_test:
                            # Run train_test, cannot get opponent agent, so replace with latest model
                            # 运行 train_test 时, 无法获取到对手模型，因此将替换为最新模型
                            self.logger.info(f"Run train_test, cannot get opponent agent, so replace with latest model")
                            agent.load_model(id="latest")
                        else:
                            agent.load_opponent_agent(id=opponent_agent)
                        self.do_samples[i] = False
            # Reset agent
            # 重置agent
            if self.do_predicts[i]:
                agent.reset(observation[str(i)])

    def try_save_frame(self, obs):
        from pathlib import Path
        from agent_ppo.utils.display_iterable_struct import save_json, too_simplify_iter, simplify_iter
        # test unpack state dict
        # from agent_ppo.feature.unpack_state_dict import info
        # print(f"{'='*30}[debug] {len(obs['0']['heroes'])=}, {len(obs['1']['heroes'])=}{'='*30}")
        # info = info(obs['0'])
        # info = info(obs['1'])
        frame_no = obs['0']['frame_state']['frame_no']
        if GameConfig.debug_frame and frame_no <= GameConfig.debug_max_save_frame_no:
            # print(f"{'='*30}[debug] save frame{frame_no} {'='*30}")
            path_frames = Path(__file__).parents[1] / "debug/frames"
            path_frames.mkdir(exist_ok=True, parents=True)
            save_json(obs, path_frames / f"{frame_no}.json")
            simplify_iter(obs, path_frames / f"sim_{frame_no}.json")
            # 因为too simplify iter不再对list进行展开, 而这次obs一开始就是list, 所以转为dict就能继续展开
            too_simplify_iter({0: obs['0'], 1: obs['1']}, path_frames / f"too_sim_{frame_no}.json")
