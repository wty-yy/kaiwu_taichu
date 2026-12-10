import torch

from agent_ppo.conf.conf import Args, Config, DimConfig


class ObsDecompressor:
    UNSEEN_PADDING = 100000

    def __init__(self):
        self.img_dim = int(DimConfig.DIM_OF_IMAGE[0])

    def decompress(self, feature_vec):
        H, B, L = feature_vec.shape[:3]
        T = B * L
        img = feature_vec[..., :self.img_dim].reshape(H, T, self.img_dim)
        raw_world = feature_vec[0, ..., self.img_dim:].reshape(T, Args.RAW_DIM_ALL)
        main_pos = self._main_positions(raw_world)
        expanded_world = self._expand_world(raw_world, main_pos)
        return torch.cat([img, expanded_world], dim=-1).reshape(H, B, L, Config.expanded_feature_shape[0])

    def _main_positions(self, raw_world):
        raw_heroes = raw_world[:, :Args.RAW_DIM_HEROES].reshape(-1, 3, Args.RAW_DIM_HERO)
        pos_start = Args.RAW_DIM_HERO - Args.RAW_DIM_DISTANCE
        return raw_heroes[:, :, pos_start : pos_start + Args.RAW_DIM_DISTANCE].permute(1, 0, 2)

    def _expand_world(self, raw_world, main_pos):
        idx = 0
        raw_heroes_our = raw_world[:, idx : idx + Args.RAW_DIM_HEROES].reshape(-1, 3, Args.RAW_DIM_HERO)
        idx += Args.RAW_DIM_HEROES
        raw_heroes_enemy = raw_world[:, idx : idx + Args.RAW_DIM_HEROES].reshape(-1, 3, Args.RAW_DIM_HERO)
        idx += Args.RAW_DIM_HEROES
        raw_soldiers_our = raw_world[:, idx : idx + Args.RAW_DIM_SOLDIERS].reshape(
            -1, Args.SOLDIER_MAX_NUM, Args.RAW_DIM_SOLDIER
        )
        idx += Args.RAW_DIM_SOLDIERS
        raw_soldiers_enemy = raw_world[:, idx : idx + Args.RAW_DIM_SOLDIERS].reshape(
            -1, Args.SOLDIER_MAX_NUM, Args.RAW_DIM_SOLDIER
        )
        idx += Args.RAW_DIM_SOLDIERS
        raw_monsters = raw_world[:, idx : idx + Args.RAW_DIM_MONSTERS].reshape(-1, 24, Args.RAW_DIM_MONSTER)
        idx += Args.RAW_DIM_MONSTERS
        raw_organs_our = raw_world[:, idx : idx + Args.RAW_DIM_ORGANS].reshape(-1, 3, Args.RAW_DIM_ORGAN)
        idx += Args.RAW_DIM_ORGANS
        raw_organs_enemy = raw_world[:, idx : idx + Args.RAW_DIM_ORGANS].reshape(-1, 3, Args.RAW_DIM_ORGAN)
        idx += Args.RAW_DIM_ORGANS
        raw_bullet_hero = raw_world[:, idx : idx + Args.BULLET_HERO_MAX * Args.RAW_DIM_BULLET].reshape(
            -1, Args.BULLET_HERO_MAX, Args.RAW_DIM_BULLET
        )
        idx += Args.BULLET_HERO_MAX * Args.RAW_DIM_BULLET
        raw_bullet_organ = raw_world[:, idx : idx + Args.BULLET_ORGAN_MAX * Args.RAW_DIM_BULLET].reshape(
            -1, Args.BULLET_ORGAN_MAX, Args.RAW_DIM_BULLET
        )
        idx += Args.BULLET_ORGAN_MAX * Args.RAW_DIM_BULLET
        raw_global = raw_world[:, idx : idx + Args.RAW_DIM_GLOBAL]

        return torch.cat(
            [
                self._expand_entity(raw_heroes_our, Args.RAW_DIM_HERO, Args.RAW_DIM_UNIT, main_pos),
                self._expand_entity(raw_heroes_enemy, Args.RAW_DIM_HERO, Args.RAW_DIM_UNIT, main_pos),
                self._expand_entity(raw_soldiers_our, Args.RAW_DIM_SOLDIER, Args.RAW_DIM_UNIT, main_pos),
                self._expand_entity(raw_soldiers_enemy, Args.RAW_DIM_SOLDIER, Args.RAW_DIM_UNIT, main_pos),
                self._expand_entity(raw_monsters, Args.RAW_DIM_MONSTER, Args.RAW_DIM_UNIT, main_pos),
                self._expand_organs(raw_organs_our, main_pos),
                self._expand_organs(raw_organs_enemy, main_pos),
                self._expand_bullets(raw_bullet_hero, main_pos),
                self._expand_bullets(raw_bullet_organ, main_pos),
                self._expand_global(raw_global, main_pos),
            ],
            dim=-1,
        )

    def _expand_entity(self, raw, raw_dim, raw_unit_dim, main_pos):
        non_unit_dim = raw_dim - raw_unit_dim
        non_unit = raw[..., :non_unit_dim].unsqueeze(0).expand(main_pos.shape[0], -1, -1, -1)
        unit = self._expand_unit(raw[..., non_unit_dim:], main_pos)
        return torch.cat([non_unit, unit], dim=-1).reshape(main_pos.shape[0], raw.shape[0], -1)

    def _expand_unit(self, raw_unit, main_pos):
        base = raw_unit[..., :-Args.RAW_DIM_DISTANCE].unsqueeze(0).expand(main_pos.shape[0], -1, -1, -1)
        pos = raw_unit[..., -Args.RAW_DIM_DISTANCE:].unsqueeze(0).expand(main_pos.shape[0], -1, -1, -1)
        pos_feature = self._expand_position(pos, main_pos.unsqueeze(2))
        return torch.cat([base, pos_feature], dim=-1)

    def _expand_position(self, pos, main_pos):
        calc_dtype = torch.float64
        out = torch.zeros(*pos.shape[:-1], Args.DIM_DISTANCE, dtype=calc_dtype, device=pos.device)
        p = pos.to(calc_dtype)
        main = main_pos.to(calc_dtype)
        unseen = pos[..., 0] == self.UNSEEN_PADDING

        unit_size = Args.RELATIVE_DISTANCE_UNIT_SIZE
        max_size = Args.RELATIVE_DISTANCE_MAX_SIZE
        max_idx = max_size / unit_size / 2
        rpos_dim = int(2 * max_idx + 1)
        for i in range(2):
            raw_val = (p[..., i] - main[..., i]) / unit_size
            clipped_val = torch.clamp(raw_val, -max_idx, max_idx) + max_idx
            floor_idx = torch.floor(clipped_val).long()
            ceil_idx = torch.ceil(clipped_val).long()
            fraction = clipped_val - floor_idx.to(calc_dtype)
            out.scatter_(-1, (ceil_idx + i * rpos_dim).unsqueeze(-1), fraction.unsqueeze(-1))
            out.scatter_(-1, (floor_idx + i * rpos_dim).unsqueeze(-1), (1.0 - fraction).unsqueeze(-1))

        x_dis = torch.clamp(torch.linalg.vector_norm(p - main, dim=-1) / (max_size / 2), 0, 1)
        out[..., 2 * rpos_dim] = torch.clamp((p[..., 0] - main[..., 0]) / (max_size / 2), -1, 1)
        out[..., 2 * rpos_dim + 1] = torch.clamp((p[..., 1] - main[..., 1]) / (max_size / 2), -1, 1)
        out[..., 2 * rpos_dim + 2] = x_dis

        unit_size = Args.WHOLE_DISTANCE_UNIT_SIZE
        max_size = Args.WHOLE_DISTANCE_MAX_SIZE
        wpos_dim = int(max_size / unit_size)
        wpos_start = 2 * rpos_dim + 3
        for i in range(2):
            raw_val = (p[..., i] + max_size / 2) / unit_size
            clipped_val = torch.clamp(raw_val, 0, wpos_dim - 1)
            floor_idx = torch.floor(clipped_val).long()
            ceil_idx = torch.ceil(clipped_val).long()
            fraction = clipped_val - floor_idx.to(calc_dtype)
            offset = wpos_start + i * wpos_dim
            out.scatter_(-1, (ceil_idx + offset).unsqueeze(-1), fraction.unsqueeze(-1))
            out.scatter_(-1, (floor_idx + offset).unsqueeze(-1), (1.0 - fraction).unsqueeze(-1))

        out[..., -2] = torch.clamp(p[..., 0] / (max_size / 2), -1, 1)
        out[..., -1] = torch.clamp(p[..., 1] / (max_size / 2), -1, 1)
        out = torch.where(unseen.unsqueeze(-1), torch.zeros_like(out), out)
        return out.to(pos.dtype)

    def _expand_organs(self, raw, main_pos):
        outputs = []
        non_unit_dim = Args.RAW_DIM_ORGAN - Args.RAW_DIM_UNIT
        pos = raw[..., -Args.RAW_DIM_DISTANCE:]
        hp_ratio = raw[..., non_unit_dim + 1]
        unseen = pos[..., 0] == self.UNSEEN_PADDING
        for hero_idx in range(main_pos.shape[0]):
            dist = torch.linalg.vector_norm(pos - main_pos[hero_idx].unsqueeze(1), dim=-1)
            key = torch.where(unseen, torch.full_like(dist, 1e20), dist)
            key = key + (hp_ratio == 0).to(key.dtype) * 1e10
            order = torch.argsort(key, dim=1)
            raw_sorted = raw.gather(1, order.unsqueeze(-1).expand(-1, -1, raw.shape[-1]))
            expanded = self._expand_organ_no_sort(raw_sorted, main_pos[hero_idx : hero_idx + 1])[0]
            outputs.append(expanded.reshape(raw.shape[0], -1))
        return torch.stack(outputs, dim=0)

    def _expand_organ_no_sort(self, raw, main_pos):
        non_unit_dim = Args.RAW_DIM_ORGAN - Args.RAW_DIM_UNIT
        expanded = torch.cat(
            [
                raw[..., :non_unit_dim].unsqueeze(0),
                self._expand_unit(raw[..., non_unit_dim:], main_pos),
            ],
            dim=-1,
        )
        hp_ratio = raw[..., non_unit_dim + 1]
        head = expanded[..., :Args.DIM_ORGAN_TYPE]
        tail = torch.where(
            (hp_ratio == 0).unsqueeze(0).unsqueeze(-1),
            torch.zeros_like(expanded[..., Args.DIM_ORGAN_TYPE:]),
            expanded[..., Args.DIM_ORGAN_TYPE:],
        )
        return torch.cat([head, tail], dim=-1)

    def _expand_bullets(self, raw, main_pos):
        outputs = []
        pos = raw[..., -Args.RAW_DIM_DISTANCE:]
        unseen = pos[..., 0] == self.UNSEEN_PADDING
        for hero_idx in range(main_pos.shape[0]):
            dist = torch.linalg.vector_norm(pos - main_pos[hero_idx].unsqueeze(1), dim=-1)
            key = torch.where(unseen, torch.full_like(dist, 1e20), dist)
            order = torch.argsort(key, dim=1)
            raw_sorted = raw.gather(1, order.unsqueeze(-1).expand(-1, -1, raw.shape[-1]))
            non_pos = raw_sorted[..., :-Args.RAW_DIM_DISTANCE].unsqueeze(0)
            pos_feature = self._expand_position(
                raw_sorted[..., -Args.RAW_DIM_DISTANCE:].unsqueeze(0),
                main_pos[hero_idx : hero_idx + 1].unsqueeze(2),
            )
            outputs.append(torch.cat([non_pos, pos_feature], dim=-1)[0].reshape(raw.shape[0], -1))
        return torch.stack(outputs, dim=0)

    def _expand_global(self, raw_global, main_pos):
        raw_cakes = raw_global[:, : 5 * Args.RAW_DIM_CAKE].reshape(-1, 5, Args.RAW_DIM_CAKE)
        cake_base = raw_cakes[..., :2].unsqueeze(0).expand(main_pos.shape[0], -1, -1, -1)
        cake_pos = raw_cakes[..., 2:].unsqueeze(0).expand(main_pos.shape[0], -1, -1, -1)
        cakes = torch.cat([cake_base, self._expand_position(cake_pos, main_pos.unsqueeze(2))], dim=-1).reshape(
            main_pos.shape[0], raw_global.shape[0], -1
        )
        kd_time = raw_global[:, 5 * Args.RAW_DIM_CAKE :].unsqueeze(0).expand(main_pos.shape[0], -1, -1)
        return torch.cat([cakes, kd_time], dim=-1)
