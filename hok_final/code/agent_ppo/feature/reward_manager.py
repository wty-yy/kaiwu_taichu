#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""Additional rewards derived from frame events."""

import numpy as np

from agent_ppo.conf.conf import GameConfig
from agent_ppo.feature.unpack_state_dict import Info


class RewardManager:
    """Calculate additional team rewards from frame-level game events."""

    BAOJUN_CONFIG_ID = 122

    def __init__(self):
        """Initialize state unpackers and episode reward state."""
        self.infos = [Info(), Info()]
        self.reset()

    def reset(self):
        """Reset accumulated event counts and current-frame rewards."""
        for info in self.infos:
            info.reset()
        self.extra_rewards = np.zeros((2, GameConfig.HERO_NUM), dtype=np.float32)
        self.kill_baojun_count = [0, 0]
        self.ai_slots = [None, None]
        self.baojun_event = None

    def update(self, observations):
        """Calculate per-slot extra rewards for the current frame.

        Args:
            observations: Observations for both camps, keyed by agent index.

        Returns:
            A `(2, HERO_NUM)` array containing each hero slot's extra reward.
        """
        self.extra_rewards.fill(0)
        self.baojun_event = None
        side_observations = [observations[str(i)] for i in range(2)]
        if any(not observation["heroes"] for observation in side_observations):
            return self.extra_rewards

        for side, observation in enumerate(side_observations):
            self.infos[side].update(observation)
            ai_heroes = self.infos[side].heroes_our.ai
            self.ai_slots[side] = (
                GameConfig.HERO_CONFIG_IDS.index(ai_heroes[0].info.config_id) if ai_heroes else None
            )

        baojun_deaths = [self._find_baojun_death(info) for info in self.infos]
        baojun_death = next((death for death in baojun_deaths if death is not None), None)
        if baojun_death is None:
            return self.extra_rewards

        killer_camp = baojun_death.killer.camp
        self.kill_baojun_count[killer_camp] += 1
        reward_scale = 0.5 if self.kill_baojun_count[killer_camp] > 3 else 1.0
        team_reward = GameConfig.KILL_BAOJUN_TOTAL_REWARD * reward_scale

        for side, info in enumerate(self.infos):
            heroes = info.heroes_our.all
            slots = [GameConfig.HERO_CONFIG_IDS.index(hero.info.config_id) for hero in heroes]
            if info.player_camp != killer_camp:
                self.extra_rewards[side, slots] = -team_reward / len(slots)
                continue

            side_death = baojun_deaths[side] or baojun_death
            hurt_summary = side_death.death.hurt_summary
            hurts = np.asarray(
                [hurt_summary.id2hurt.get(hero.info.id, 0) for hero in heroes],
                dtype=np.float32,
            )
            hurt_total = float(hurts.sum())
            if hurt_total > 0:
                self.extra_rewards[side, slots] = team_reward * hurts / hurt_total

        self.baojun_event = {
            "killer_camp": killer_camp,
            "kill_count": self.kill_baojun_count[killer_camp],
            "team_reward": team_reward,
            "slot_rewards": self.extra_rewards.copy(),
        }

        return self.extra_rewards

    def _find_baojun_death(self, info):
        """Find the Baojun death event in one camp's unpacked frame.

        Args:
            info: Unpacked observation for one camp.

        Returns:
            The Baojun death event, or `None` when Baojun did not die this frame.
        """
        return next(
            (death for death in info.deads.monsters if death.death.config_id == self.BAOJUN_CONFIG_ID),
            None,
        )
