#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""Episode metrics for the official AI hero."""


OFFICIAL_METRIC_FIELDS = {
    "official_kill": "kill_cnt",
    "official_death": "dead_cnt",
    "official_assist": "assist_cnt",
    "official_gold_income": "money_cnt",
    "official_damage_dealt": "total_hurt",
    "official_damage_taken": "total_be_hurt_by_hero",
}


def extract_official_hero_metrics(observation, hero_config_id):
    """Extract terminal metrics for the official hero from frame_state."""
    heroes = observation["heroes"]
    if not heroes:
        return None

    camp = heroes[0]["camp"]
    hero_state = next(
        (
            state
            for state in observation["frame_state"]["hero_states"]
            if state["camp"] == camp and state["config_id"] == hero_config_id
        ),
        None,
    )
    if hero_state is None:
        return None

    return {
        metric_name: float(hero_state[state_field])
        for metric_name, state_field in OFFICIAL_METRIC_FIELDS.items()
    }
