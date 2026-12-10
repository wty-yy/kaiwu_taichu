import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple
from agent_ppo.model.customed_rnn import script_lnlstm
from typing import Literal

class HeroImageEncoderChannelAttn(nn.Module):
    """
    简化版：处理 [hero_num, batch_size, C, H, W] 格式的英雄图像特征。
    假设 batch_size 和 lstm_len 维度已在模型外部合并。
    """
    def __init__(self, in_channels=6, fc1_units=3):
        super().__init__()
        
        # 特征提取层
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=32, kernel_size=3, stride=1, padding='valid')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding='valid')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        
        # 通道注意力机制层
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.att_mlp = MLP([in_channels, fc1_units, in_channels], 'hero_image_att_mlp', non_linearity_last=False)
        
    def forward(self, feature_imgs):
        """
        Args:
            feature_imgs (torch.Tensor): 图像特征 [hero_num, batch_size, C, H, W]
        Returns:
            torch.Tensor: 编码后特征 [hero_num, batch_size, feature_dim]
        """
        hero_num, batch_size, C, H, W = feature_imgs.shape
        
        # [H, B, C, H, W] -> [H * B, C, H, W]
        input_reshaped = feature_imgs.reshape(hero_num * batch_size, C, H, W)

        # 通道注意力机制
        # N = hero_num * batch_size
        channel_att = self.global_pool(input_reshaped)
        channel_att = channel_att.reshape(channel_att.size(0), -1)  # [H * B, C]
        
        channel_att = self.att_mlp(channel_att)
        channel_att = torch.sigmoid(channel_att)
        channel_att = channel_att.unsqueeze(-1).unsqueeze(-1)  # [H * B, C, 1, 1]
        
        input_with_att = input_reshaped + input_reshaped * channel_att
        
        # 卷积特征提取
        x = F.relu(self.conv1(input_with_att))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = self.flatten(x)  # [N, 128]

        # [H * B, feature_dim] -> [H, B, feature_dim]
        output_vectors = x.reshape(hero_num, batch_size, -1)
        return output_vectors

class HeroImageEncoder(nn.Module):
    def __init__(self, in_channels: int = 6, **kwargs):
        super().__init__()
        
        # --- 注意力层 ---
        self.channel_att = ChannelAttention2D((17, 17), 6, [4, 4], 'img_chan_att')
        
        # --- 卷积层 ---
        # 使用 nn.Sequential 动态构建网络
        self.conv_layers = nn.Sequential()
        
        # 定义网络参数
        kernel_size_list = [(5, 5), (3, 3), (3, 3)]
        # 输入通道为 in_channels，后续通道为 32, 16, 16
        channel_list = [in_channels, 32, 16, 16]

        for i, kernel_size in enumerate(kernel_size_list):
            is_last_layer = (i == len(kernel_size_list) - 1)
            
            # 创建卷积层
            conv_layer = nn.Conv2d(
                in_channels=channel_list[i],
                out_channels=channel_list[i + 1],
                kernel_size=kernel_size,
                padding='same'
            )
            nn.init.orthogonal_(conv_layer.weight)
            nn.init.zeros_(conv_layer.bias)
            
            self.conv_layers.add_module(f"img_feat_conv{i + 1}", conv_layer)

            # 只有非最后一层才添加 ReLU 和 MaxPool
            if not is_last_layer:
                self.conv_layers.add_module(f"img_feat_relu{i + 1}", nn.ReLU())
                self.conv_layers.add_module(f"img_feat_maxpool{i + 1}", nn.MaxPool2d(kernel_size=2, stride=2))
        
        # --- 展平层 ---
        self.flatten = nn.Flatten(start_dim=1)

    def forward(self, feature_imgs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature_imgs (torch.Tensor): 图像特征 [H, B, C, H, W]
        Returns:
            torch.Tensor: 编码后特征 [H, B, 256]
        """
        H, B, C, H_img, W_img = feature_imgs.shape
        
        # 1. 合并 H 和 B 维度以进行批处理
        # [H, B, C, H, W] -> [H * B, C, H, W]
        input_reshaped = feature_imgs.reshape(H * B, C, H_img, W_img)
        
        # 2. 通过通道注意力层
        x = self.channel_att(input_reshaped)
        
        # 3. 通过卷积层
        x = self.conv_layers(x)
        
        # 4. 展平特征
        flatten_img_feature = self.flatten(x)
        
        # 5. 还原 H 和 B 维度
        # [H * B, 256] -> [H, B, 256]
        output_vectors = flatten_img_feature.reshape(H, B, -1)
        
        return output_vectors

def test_hero_image_encoder():
    # 假设参数
    hero_num = 3
    batch_size_merged = 40 
    input_channels = 6
    img_height = 17
    img_width = 17

    # 创建测试数据
    dummy_feature_imgs = torch.randn(hero_num, batch_size_merged, input_channels, img_height, img_width)
    
    # 实例化并运行模型
    model = HeroImageEncoder(in_channels=input_channels)
    output_vectors = model(dummy_feature_imgs)
    
    # 验证输出
    print("输入张量形状:", dummy_feature_imgs.shape)
    print("输出张量形状:", output_vectors.shape)
    assert output_vectors.shape == (hero_num, batch_size_merged, 256)

class HeroEncoder(nn.Module):
    """处理全部英雄特征"""
    def __init__(self, hero_feat_dim: int):
        super().__init__()
        self.key_dim = 32
        
        self.shared_hero_mlp = MLP([hero_feat_dim, 512, 256], 'shared_hero_mlp', non_linearity_last=True)
        self.emy_hero_mlp = MLP([256, 128], 'emy_hero_mlp', non_linearity_last=True)
        self.frd_hero_mlp = MLP([256, 128], 'frd_hero_mlp', non_linearity_last=True)
        self.main_hero_mlp = MLP([hero_feat_dim, 512, 256, 128], 'main_hero_mlp', non_linearity_last=True)

    def forward(
        self,
        emy_hero_fts: torch.Tensor,
        frd_hero_fts: torch.Tensor,
        main_hero_fts: torch.Tensor,
        num_enemies: int = 3,
        num_friends: int = 3
    ):
        hero_num, batch_size, _ = emy_hero_fts.shape
        device = emy_hero_fts.device

        # --- 处理敌方英雄 ---
        feat_dim_per_emy = emy_hero_fts.shape[2] // num_enemies
        x_emy = emy_hero_fts.reshape(hero_num, batch_size, num_enemies, feat_dim_per_emy)
        x_reshaped_emy = x_emy.reshape(-1, feat_dim_per_emy)
        
        processed_x_emy = self.emy_hero_mlp(self.shared_hero_mlp(x_reshaped_emy))
        processed_x_emy = processed_x_emy.reshape(hero_num, batch_size, num_enemies, -1)
        
        emy_keys = processed_x_emy[..., -self.key_dim:]
        emy_hero_out, _ = torch.max(processed_x_emy, dim=2)

        # --- 处理友方英雄 ---
        feat_dim_per_frd = frd_hero_fts.shape[2] // num_friends
        x_frd = frd_hero_fts.reshape(hero_num, batch_size, num_friends, feat_dim_per_frd)
        x_reshaped_frd = x_frd.reshape(-1, feat_dim_per_frd)
        
        processed_x_frd = self.frd_hero_mlp(self.shared_hero_mlp(x_reshaped_frd))
        processed_x_frd = processed_x_frd.reshape(hero_num, batch_size, num_friends, -1)
        
        frd_keys = processed_x_frd[..., -self.key_dim:]
        frd_hero_out, _ = torch.max(processed_x_frd, dim=2)

        # --- 处理主英雄 ---
        main_hero_out = self.main_hero_mlp(main_hero_fts)
        main_keys = main_hero_out[..., -self.key_dim:].unsqueeze(2)
        
        # 组装 Embeddings
        none_target = torch.full((hero_num, batch_size, 1, self.key_dim), 0.1, device=device)
        tar_embeds = torch.cat([none_target, emy_keys, frd_keys, main_keys], dim=2)
        
        return emy_hero_out, frd_hero_out, main_hero_out, tar_embeds

def test_hero_encoder():
    hero_num = 3
    batch_size_merged = 40 
    num_enemies = 3
    num_friends = 3
    hero_feat_dim = 381
    
    emy_hero_fts = torch.randn(hero_num, batch_size_merged, num_enemies * hero_feat_dim)
    frd_hero_fts = torch.randn(hero_num, batch_size_merged, num_friends * hero_feat_dim)
    main_hero_fts = torch.randn(hero_num, batch_size_merged, hero_feat_dim)
    
    model = HeroEncoder(hero_feat_dim=hero_feat_dim)
    emy_out, frd_out, main_out, tar_embeds = model(
        emy_hero_fts, frd_hero_fts, main_hero_fts, num_enemies, num_friends
    )
    
    print("输入 main_hero_fts 形状:", main_hero_fts.shape)
    print("-" * 30)
    print("敌方英雄池化后特征形状:", emy_out.shape)  # 预期: [3, 40, 128]
    print("友方英雄池化后特征形状:", frd_out.shape)  # 预期: [3, 40, 128]
    print("主英雄处理后特征形状:  ", main_out.shape)  # 预期: [3, 40, 128]
    
    # 1(None) + 3(敌) + 3(友) + 1(自己) = 8 个目标
    print("目标Embeddings张量形状:", tar_embeds.shape)  # 预期: [3, 40, 8, 32]


class MonsterEncoder(nn.Module):
    """
    处理野怪特征, 支持将初始的24个实体根据指定索引合并为20个, 并严格保证顺序。
    输入格式为 [hero_num, batch_size, total_feature_dim]
    """
    def __init__(self, monster_feat_dim: int):
        super().__init__()
        self.num_initial_monsters = 24
        self.final_feature_dim = 32

        self.monster_mlp = MLP([monster_feat_dim, 128, 64, self.final_feature_dim], 'monster_mlp', non_linearity_last=True)

    def _merge_entities_in_order(self, entity_features: torch.Tensor):
        """
        使用 max-pooling 合并指定的实体对，并严格保证输出顺序。
        
        合并逻辑:
        - 0-5: 保持不变
        - 6: max(6, 7)
        - 7: max(8, 9)
        - 8: max(10, 11)
        - 9: max(12, 13)
        - 10-19: 对应原始的 14-23
        
        Args:
            entity_features (torch.Tensor): 形状为 [N, 24, D]
        Returns:
            torch.Tensor: 形状为 [N, 20, D]
        """
        head = entity_features[:, 0:6, :]
        tail = entity_features[:, 14:, :]
        
        merged_pair1, _ = torch.max(entity_features[:, [6, 7], :], dim=1, keepdim=True)
        merged_pair2, _ = torch.max(entity_features[:, [8, 9], :], dim=1, keepdim=True)
        merged_pair3, _ = torch.max(entity_features[:, [10, 11], :], dim=1, keepdim=True)
        merged_pair4, _ = torch.max(entity_features[:, [12, 13], :], dim=1, keepdim=True)
        
        return torch.cat([
            head,          # 0-5 (6个)
            merged_pair1,  # 6   (1个)
            merged_pair2,  # 7   (1个)
            merged_pair3,  # 8   (1个)
            merged_pair4,  # 9   (1个)
            tail           # 10-19 (10个)
        ], dim=1)

    def forward(self, monster_fts: torch.Tensor):
        """
        Args:
            monster_fts (torch.Tensor): 野怪特征，形状 [H, B, 24 * D_monster]
        """
        H, B, D_total = monster_fts.shape
        D_per_monster = D_total // self.num_initial_monsters
        
        x = monster_fts.reshape(H, B, self.num_initial_monsters, D_per_monster)
        processed_x = self.monster_mlp(x.reshape(-1, D_per_monster))
        embeddings = processed_x.reshape(H * B, self.num_initial_monsters, self.final_feature_dim)  # (H * B, 24, 32)
        embeddings = self._merge_entities_in_order(embeddings)  # (H * B, 20, 32)
        pooled_output, _ = torch.max(embeddings, dim=1)  # (H * B, 32)

        final_output = pooled_output.reshape(H, B, self.final_feature_dim)
        embeddings = embeddings.reshape(H, B, 20, self.final_feature_dim)
        
        return final_output, embeddings

def test_monster_encoder():
    """测试 MonsterEncoder 的合并功能和维度，并验证顺序"""
    hero_num = 3
    batch_size = 4
    num_initial_monsters = 24
    num_final_monsters = 20
    monster_feat_dim = 10 # 使用小维度以方便调试

    model = MonsterEncoder(monster_feat_dim=monster_feat_dim)
    
    # 创建一个可辨识的输入张量，每个实体的值都不同
    # [H, B, 24*10]
    monster_fts = torch.arange(hero_num * batch_size * num_initial_monsters * monster_feat_dim, dtype=torch.float32).reshape(
        hero_num, batch_size, num_initial_monsters * monster_feat_dim
    )
    
    final_output, embeddings_for_tar = model(monster_fts)

    print("输入张量形状:", monster_fts.shape)
    print("-" * 30)
    print("池化后最终输出形状:", final_output.shape)
    print("用于tar_list的Embeddings形状:", embeddings_for_tar.shape)
    
    assert final_output.shape == (hero_num, batch_size, 32)
    assert embeddings_for_tar.shape == (hero_num, batch_size, num_final_monsters, 32)
  
    print("测试通过! ✅")


class SoldierEncoder(nn.Module):
    """主模块，分别处理我方和敌方小兵的特征。"""
    def __init__(self, soldier_feat_dim: int):
        super().__init__()
        self.num_soldiers = 10
        self.final_feature_dim = 32
        self.shared_soldier_mlp = MLP([soldier_feat_dim, 128, 64], 'shared_soldier_mlp', non_linearity_last=True)
        self.frd_soldier_mlp = MLP([64, self.final_feature_dim], 'frd_soldier_mlp', non_linearity_last=True)
        self.emy_soldier_mlp = MLP([64, self.final_feature_dim], 'emy_soldier_mlp', non_linearity_last=True)
    
    def forward(self, frd_soldier_fts: torch.Tensor, emy_soldier_fts: torch.Tensor):
        # --- 处理友方小兵 ---
        H, B, D_total_frd = frd_soldier_fts.shape
        D_per_soldier_frd = D_total_frd // self.num_soldiers
        x_frd = frd_soldier_fts.reshape(H, B, self.num_soldiers, D_per_soldier_frd)
        processed_x_frd = self.frd_soldier_mlp(self.shared_soldier_mlp(x_frd))
        frd_embeddings = processed_x_frd.reshape(H, B, self.num_soldiers, self.final_feature_dim)
        frd_final_output, _ = torch.max(frd_embeddings, dim=2)
        
        # --- 处理敌方小兵 ---
        H, B, D_total_emy = emy_soldier_fts.shape
        D_per_soldier_emy = D_total_emy // self.num_soldiers
        x_emy = emy_soldier_fts.reshape(H, B, self.num_soldiers, D_per_soldier_emy)
        processed_x_emy = self.emy_soldier_mlp(self.shared_soldier_mlp(x_emy))
        emy_embeddings_for_tar_list = processed_x_emy.reshape(H, B, self.num_soldiers, self.final_feature_dim)
        emy_final_output, _ = torch.max(emy_embeddings_for_tar_list, dim=2)
        
        return frd_final_output, emy_final_output, emy_embeddings_for_tar_list

def test_soldier_encoder():
    """测试 SoldierEncoder 类的功能和维度"""
    hero_num = 3
    batch_size = 40  # 已经合并了 lstm_len
    num_soldiers = 10
    soldier_feat_dim = 100 # 假设每个小兵的特征维度

    # 实例化主模型
    model = SoldierEncoder(soldier_feat_dim=soldier_feat_dim)
    
    # 构造输入张量
    frd_fts = torch.randn(hero_num, batch_size, num_soldiers * soldier_feat_dim)
    emy_fts = torch.randn(hero_num, batch_size, num_soldiers * soldier_feat_dim)

    # 执行前向传播
    frd_out, emy_out, emy_embeds = model(frd_fts, emy_fts)

    # 打印和验证形状
    print("输入张量形状:", frd_fts.shape)
    print("-" * 30)
    print("我方小兵聚合输出形状:", frd_out.shape)
    print("敌方小兵聚合输出形状:", emy_out.shape)
    print("敌方小兵Embeddings (用于tar_list) 形状:", emy_embeds.shape)
    
    assert frd_out.shape == (hero_num, batch_size, 32)
    assert emy_out.shape == (hero_num, batch_size, 32)
    assert emy_embeds.shape == (hero_num, batch_size, num_soldiers, 32)
    print("\n测试通过! ✅")


class OrganEncoder(nn.Module):
    """主模块，包含用于我方和敌方防御塔的独立编码器。"""
    def __init__(self, organ_feat_dim: int):
        super().__init__()
        self.num_organs = 3
        self.final_feature_dim = 32
        self.shared_organ_mlp = MLP([organ_feat_dim, 128, 64], 'shared_organ_mlp', non_linearity_last=True)
        self.frd_organ_mlp = MLP([64, self.final_feature_dim], 'frd_organ_mlp', non_linearity_last=True)
        self.emy_organ_mlp = MLP([64, self.final_feature_dim], 'emy_organ_mlp', non_linearity_last=True)

    def forward(self, frd_organ_fts: torch.Tensor, emy_organ_fts: torch.Tensor):
        # --- 处理友方防御塔 ---
        H, B, D_total_frd = frd_organ_fts.shape
        D_per_organ_frd = D_total_frd // self.num_organs
        x_frd = frd_organ_fts.reshape(H, B, self.num_organs, D_per_organ_frd)
        frd_embeddings = self.frd_organ_mlp(self.shared_organ_mlp(x_frd))
        frd_final_output, _ = torch.max(frd_embeddings, dim=2)

        # --- 处理敌方防御塔 ---
        H, B, D_total_emy = emy_organ_fts.shape
        D_per_organ_emy = D_total_emy // self.num_organs
        x_emy = emy_organ_fts.reshape(H, B, self.num_organs, D_per_organ_emy)
        emy_embeddings = self.emy_organ_mlp(self.shared_organ_mlp(x_emy))
        emy_final_output, _ = torch.max(emy_embeddings, dim=2)
        emy_target_embedding = emy_embeddings[:, :, :1, :]

        return frd_final_output, emy_final_output, emy_target_embedding

def test_organ_encoder():
    """测试 OrganEncoder 类的功能和维度正确性"""
    hero_num = 3
    batch_size = 40  # 代表已合并的 B * L
    num_organs = 3
    organ_feat_dim = 120 # 每个防御塔的示例特征维度

    # 实例化主模型
    model = OrganEncoder(organ_feat_dim=organ_feat_dim)
    
    # 创建虚拟输入张量
    frd_fts = torch.randn(hero_num, batch_size, num_organs * organ_feat_dim)
    emy_fts = torch.randn(hero_num, batch_size, num_organs * organ_feat_dim)

    # 执行前向传播
    frd_out, emy_out, emy_target = model(frd_fts, emy_fts)

    # 打印并验证输出形状
    print("输入张量形状:", frd_fts.shape)
    print("-" * 30)
    print("我方防御塔输出形状:", frd_out.shape)
    print("敌方防御塔输出形状:", emy_out.shape)
    print("敌方防御塔目标 Embedding 形状:", emy_target.shape)
    
    # 断言以确保形状正确
    assert frd_out.shape == (hero_num, batch_size, 32)
    assert emy_out.shape == (hero_num, batch_size, 32)
    assert emy_target.shape == (hero_num, batch_size, 1, 32)
    print("\n测试通过! ✅")


class BulletEncoder(nn.Module):
    """主模块，包含用于处理来自英雄和防御塔的飞行物的独立编码器。"""
    def __init__(self, bullet_feat_dim: int, num_hero_bullets: int = 15, num_organ_bullets: int = 5):
        super().__init__()
        self.num_hero_bullets = num_hero_bullets
        self.num_organ_bullets = num_organ_bullets
        self.final_feature_dim = 32
        self.shared_bullet_mlp = MLP([bullet_feat_dim, 128, 64], 'shared_bullet_mlp', non_linearity_last=True)
        self.hero_bullet_mlp = MLP([64, self.final_feature_dim], 'hero_bullet_mlp', non_linearity_last=True)
        self.organ_bullet_mlp = MLP([64, self.final_feature_dim], 'organ_bullet_mlp', non_linearity_last=True)

    def forward(self, bullet_hero_fts: torch.Tensor, bullet_organ_fts: torch.Tensor):
        # --- 处理英雄飞行物 ---
        H, B, D_total_hero = bullet_hero_fts.shape
        D_per_bullet_hero = D_total_hero // self.num_hero_bullets
        x_hero = bullet_hero_fts.reshape(H, B, self.num_hero_bullets, D_per_bullet_hero)
        hero_embeddings = self.hero_bullet_mlp(self.shared_bullet_mlp(x_hero))
        hero_bullet_output, _ = torch.max(hero_embeddings, dim=2)

        # --- 处理防御塔飞行物 ---
        H, B, D_total_organ = bullet_organ_fts.shape
        D_per_bullet_organ = D_total_organ // self.num_organ_bullets
        x_organ = bullet_organ_fts.reshape(H, B, self.num_organ_bullets, D_per_bullet_organ)
        organ_embeddings = self.organ_bullet_mlp(self.shared_bullet_mlp(x_organ))
        organ_bullet_output, _ = torch.max(organ_embeddings, dim=2)
        
        return hero_bullet_output, organ_bullet_output


def test_bullet_encoder():
    """测试 BulletEncoder 类的功能和维度正确性"""
    hero_num = 3
    batch_size = 40
    bullet_feat_dim = 90 # 每个飞行物的示例特征维度
    num_hero_bullets = 15
    num_organ_bullets = 5

    # 实例化主模型
    model = BulletEncoder(
        bullet_feat_dim=bullet_feat_dim, 
        num_hero_bullets=num_hero_bullets, 
        num_organ_bullets=num_organ_bullets
    )
    
    # 创建虚拟输入张量
    hero_bullets_fts = torch.randn(hero_num, batch_size, num_hero_bullets * bullet_feat_dim)
    organ_bullets_fts = torch.randn(hero_num, batch_size, num_organ_bullets * bullet_feat_dim)

    # 执行前向传播
    hero_bullet_out, organ_bullet_out = model(hero_bullets_fts, organ_bullets_fts)

    # 打印并验证输出形状
    print("英雄飞行物输入形状:", hero_bullets_fts.shape)
    print("防御塔飞行物输入形状:", organ_bullets_fts.shape)
    print("-" * 30)
    print("英雄飞行物输出形状:", hero_bullet_out.shape)
    print("防御塔飞行物输出形状:", organ_bullet_out.shape)
    
    # 断言以确保形状正确
    assert hero_bullet_out.shape == (hero_num, batch_size, 32)
    assert organ_bullet_out.shape == (hero_num, batch_size, 32)
    print("\n测试通过! ✅")


class GlobalFeatureEncoder(nn.Module):
    """
    处理全局特征, 包括血包、buff、总KD和游戏时间
    """
    def __init__(self, location_feat_dim: int = 119, num_location_entities: int = 5):
        super().__init__()
        self.location_feat_dim = location_feat_dim
        self.num_location_entities = num_location_entities
        self.final_feature_dim = 32
        
        # 用于处理每个位置实体（血包/buff）的 MLP
        self.location_entity_mlp = MLP([location_feat_dim, 128, 64, self.final_feature_dim], 'location_entity_mlp', non_linearity_last=True)

        # 用于融合所有全局信息的 MLP
        # 输入维度: 32 (来自实体) + 2 (KD) + 1 (时间) = 35
        combined_feature_dim = self.final_feature_dim + 2 + 1
        self.fusion_mlp = MLP([combined_feature_dim, self.final_feature_dim], 'global_fusion_mlp', non_linearity_last=True)
    
    def forward(self, global_fts: torch.Tensor) -> torch.Tensor:
        """
        Args:
            global_fts (torch.Tensor): 完整的全局特征，形状 [H, B, 598]。
        
        Returns:
            torch.Tensor: 最终处理后的全局特征，形状 [H, B, 32]。
        """
        H, B, _ = global_fts.shape
        
        # --- 1. 从输入中切分出不同部分的特征 ---
        # 5个位置实体特征 (5 * 119 = 595)
        location_fts_flat = global_fts[:, :, :595]
        # 总 KD 特征
        kd_fts = global_fts[:, :, 595:597]
        # 总游戏时间特征
        time_fts = global_fts[:, :, 597:]

        x = location_fts_flat.reshape(H, B, self.num_location_entities, self.location_feat_dim)
        location_embeddings = self.location_entity_mlp(x) # -> [H, B, 5, 32]
        pooled_location_feature, _ = torch.max(location_embeddings, dim=2) # -> [H, B, 32]

        combined_features = torch.cat([pooled_location_feature, kd_fts, time_fts], dim=2) # -> [H, B, 35]
        final_output = self.fusion_mlp(combined_features) # -> [H, B, 32]
        
        return final_output

def test_global_feature_encoder():
    """测试 GlobalFeatureEncoder 类的功能和维度正确性"""
    hero_num = 3
    batch_size = 40
    total_global_dim = 598

    # 实例化模型
    model = GlobalFeatureEncoder()
    
    # 创建虚拟输入张量
    global_fts = torch.randn(hero_num, batch_size, total_global_dim)

    # 执行前向传播
    final_output = model(global_fts)

    # 打印并验证输出形状
    print("输入全局特征形状:", global_fts.shape)
    print("-" * 30)
    print("最终输出全局特征形状:", final_output.shape)
    
    # 断言以确保形状正确
    assert final_output.shape == (hero_num, batch_size, 32)
    print("\n测试通过! ✅")


class TeamFeatureMerger(nn.Module):
    """
    融合所有单位的特征, 并对前128维执行跨英雄(团队)最大池化。
    """
    def __init__(self, total_input_dim: int, final_dim: int = 512, pool_dim: int = 128):
        super().__init__()
        self.final_dim = final_dim
        self.pool_dim = pool_dim
        
        # 用于初始融合的 Dense 层
        self.merge_mlp = MLP([total_input_dim, final_dim], 'merge_dense', non_linearity_last=True)
    
    def forward(self, merged_fts: torch.Tensor) -> torch.Tensor:
        """
        Args:
            merged_fts (torch.Tensor): 合并后的 [H, B, D]。
        
        Returns:
            torch.Tensor: 经过团队信息共享后最终的特征张量，形状 [H, B, 512]。
        """
        # 1. 通过 Dense 层进行编码
        unit_fts = self.merge_mlp(merged_fts) # -> [H, B, 512]
        
        H, B, _ = unit_fts.shape
        
        # 2. 切分特征为“共享部分”和“个性化部分”
        features_to_pool = unit_fts[:, :, :self.pool_dim]   # -> [H, B, 128]
        features_to_keep = unit_fts[:, :, self.pool_dim:]   # -> [H, B, 384]
        
        # 3. 在英雄维度（dim=0）上执行最大池化，创建团队共享特征
        # keepdim=True 使得输出形状为 [1, B, 128]，便于后续广播
        pooled_features, _ = torch.max(features_to_pool, dim=0, keepdim=True)  # [1, B, 128]
        
        # 4. 将团队共享特征广播/分发给每个英雄
        # [1, B, 128] -> [H, B, 128]
        replicated_features = pooled_features.expand(H, -1, -1)
        
        # 5. 重组特征：将共享特征与个性化特征拼接
        final_fts = torch.cat([replicated_features, features_to_keep], dim=2) # -> [H, B, 512]
        
        return final_fts

def test_team_feature_merger():
    """测试 TeamFeatureMerger 类的功能"""
    hero_num = 3
    batch_size = 4
    
    # 假设有5个不同维度的输入特征
    ft1 = torch.randn(hero_num, batch_size, 128)
    ft2 = torch.randn(hero_num, batch_size, 128)
    ft3 = torch.randn(hero_num, batch_size, 32)
    ft4 = torch.randn(hero_num, batch_size, 32)
    ft5 = torch.randn(hero_num, batch_size, 64)
    
    feature_list = [ft1, ft2, ft3, ft4, ft5]
    merge_feature = torch.cat(feature_list, dim=2)
    total_input_dim = sum(f.shape[2] for f in feature_list) # 128+128+32+32+64 = 384
    
    # 实例化模型
    model = TeamFeatureMerger(total_input_dim=total_input_dim, final_dim=512, pool_dim=128)
    
    # 执行前向传播
    output_fts = model(merge_feature)

    print("输出张量形状:", output_fts.shape)
    assert output_fts.shape == (hero_num, batch_size, 512)
    
    # --- 验证核心逻辑 ---
    # 检查所有英雄的前128维特征是否完全相同
    first_hero_pooled_part = output_fts[0, :, :128]
    second_hero_pooled_part = output_fts[1, :, :128]
    third_hero_pooled_part = output_fts[2, :, :128]
    
    # 检查英雄0和英雄1的前128维是否相等
    is_shared_part_equal = torch.allclose(first_hero_pooled_part, second_hero_pooled_part)
    print(f"英雄0和1的前128维是否相同: {is_shared_part_equal}")
    assert is_shared_part_equal

    # 检查所有英雄的后384维特征是否不相同（理论上）
    first_hero_kept_part = output_fts[0, :, 128:]
    second_hero_kept_part = output_fts[1, :, 128:]
    
    is_kept_part_different = not torch.allclose(first_hero_kept_part, second_hero_kept_part)
    print(f"英雄0和1的后384维是否不同: {is_kept_part_different}")
    assert is_kept_part_different
    
    print("\n测试通过! ✅ 团队信息共享逻辑正确。")


class LNLSTMFusionEncoder(nn.Module):
    """
    一个融合了 LSTM 和并行 MLP 旁路的编码器。
    """
    def __init__(
        self,
        input_dim: int = 512,
        lstm_hidden_size: int = 1024,
        bypass_hidden_size: int = 256,
        bypass_pool_dim: int = 64,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.lstm_hidden_size = lstm_hidden_size
        self.bypass_hidden_size = bypass_hidden_size
        self.bypass_pool_dim = bypass_pool_dim  # bypass的共享特征

        self.lnlstm = script_lnlstm(
            input_size=input_dim,
            hidden_size=lstm_hidden_size,
            num_layers=1,
            batch_first=False,
        )
        self.mlp_bypass = MLP([input_dim, bypass_hidden_size], "bypass", non_linearity_last=True)
        
    def forward(self, features: torch.Tensor, h_init_flat: torch.Tensor, c_init_flat: torch.Tensor):
        """
        Args:
            features (torch.Tensor): 融合后的特征，形状 [H, B, L, 512]。
            h_init_flat (torch.Tensor): LSTM 的初始隐状态，形状 [B, H * D_lstm]。
            c_init_flat (torch.Tensor): LSTM 的初始细胞状态，形状 [B, H * D_lstm]。

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - final_feature: 最终融合后的特征序列，形状 [H, B, L, D_lstm]。
                - h_n_flat: LSTM 的最终隐状态，形状 [B, H * D_lstm]。
                - c_n_flat: LSTM 的最终细胞状态，形状 [B, H * D_lstm]。
        """
        H, B, L, _ = features.shape
        
        # --- 1. 准备输入：将扁平化状态转换为 LSTM 需要的格式 ---
        # [B, H*D] -> [B, H, D] -> [H, B, D] -> [H*B, D]
        h_0_reshaped = h_init_flat.reshape(B, H, self.lstm_hidden_size).permute(1, 0, 2).reshape(H * B, self.lstm_hidden_size)
        c_0_reshaped = c_init_flat.reshape(B, H, self.lstm_hidden_size).permute(1, 0, 2).reshape(H * B, self.lstm_hidden_size)
        
        # lstm_input = features.reshape(H * B, L, self.input_dim)  # batch fist
        # 为 LSTM 准备输入特征 [H, B, L, 512] -> [L, H*B, 512]
        lstm_input = features.permute(2, 0, 1, 3).reshape(L, H * B, self.input_dim)
        
        # --- 2. 核心计算 ---
        lstm_state = [(h_0_reshaped, c_0_reshaped)]
        lstm_output, final_states = self.lnlstm(lstm_input, lstm_state)
        h_n, c_n = final_states[0]
        
        # MLP 旁路路径
        bypass_feature = self.mlp_bypass(features)
        # 旁路特征共享及重组
        features_to_pool = bypass_feature[..., :self.bypass_pool_dim]   # -> [H, B, L, 64]
        features_to_keep = bypass_feature[..., self.bypass_pool_dim:]   # -> [H, B, L, 192]
        pooled_features, _ = torch.max(features_to_pool, dim=0, keepdim=True)  # [1, B, L, 64]
        replicated_features = pooled_features.expand(H, -1, -1, -1)
        bypass_feature = torch.cat([replicated_features, features_to_keep], dim=-1) # -> [H, B, L, 256]
        
        # 融合
        # lstm_feature = lstm_output.reshape(H, B, L, self.lstm_hidden_size)  # batch first
        lstm_feature = lstm_output.reshape(L, H, B, self.lstm_hidden_size).permute(1, 2, 0, 3)
        combined_feature = torch.cat([lstm_feature, bypass_feature], dim=-1)
        
        # h_n 的原始形状为 [1, H*B, D]
        # [H*B, D] -> [H*B, D] -> [H, B, D] -> [B, H, D] -> [B, H*D]
        h_n_flat = h_n.reshape(H, B, self.lstm_hidden_size).permute(1, 0, 2).reshape(B, H * self.lstm_hidden_size)
        c_n_flat = c_n.reshape(H, B, self.lstm_hidden_size).permute(1, 0, 2).reshape(B, H * self.lstm_hidden_size)
        
        return combined_feature, h_n_flat, c_n_flat

def test_lnlstm_fusion_encoder():
    """测试 LSTMFusionEncoder (扁平化状态版) 的功能和维度正确性"""
    hero_num = 3
    batch_size = 4
    seq_len = 10
    feature_dim = 512
    lstm_size = 256
    bypass_hidden_size = 64

    model = LNLSTMFusionEncoder(input_dim=feature_dim, lstm_hidden_size=lstm_size, bypass_hidden_size=bypass_hidden_size)
    
    # 创建符合新格式的虚拟输入张量
    shared_features = torch.randn(hero_num, batch_size, seq_len, feature_dim)
    # 初始状态采用 [B, H * D_lstm] 的扁平化格式
    h_init_flat = torch.randn(batch_size, hero_num * lstm_size)
    c_init_flat = torch.randn(batch_size, hero_num * lstm_size)

    # 执行前向传播
    final_ft, h_out_flat, c_out_flat = model(shared_features, h_init_flat, c_init_flat)

    # 打印并验证输出形状
    print("输入 Features 形状:", shared_features.shape)
    print("输入 h_0_flat 形状:", h_init_flat.shape)
    print("-" * 30)
    print("最终输出特征形状:", final_ft.shape)
    print("输出 h_n_flat 形状:", h_out_flat.shape)
    print("输出 c_n_flat 形状:", c_out_flat.shape)
    
    # 断言以确保形状正确
    assert final_ft.shape == (hero_num, batch_size, seq_len, lstm_size + bypass_hidden_size)
    assert h_out_flat.shape == (batch_size, hero_num * lstm_size)
    assert c_out_flat.shape == (batch_size, hero_num * lstm_size)
    print("\n测试通过! ✅")


class NoisyLinear(nn.Module):
    """
    实现了 Factorised Gaussian Noise 的 Noisy Linear Layer: https://arxiv.org/pdf/1706.10295。
    在 .train() 模式下激活噪声，在 .eval() 模式下关闭噪声。
    """
    def __init__(self, in_features: int, out_features: int, sigma_init: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init

        # 均值参数 (mu)，这些是模型主要学习的权重
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        
        # 标准差参数 (sigma)，用于控制噪声的大小，也是可学习的
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        
        # 注册噪声的 buffer，它们不参与梯度更新，但属于模型状态
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))

        self.reset_parameters()
        self.sample_noise()

    def reset_parameters(self):
        """权重初始化"""
        mu_range = 1.0 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        
        self.weight_sigma.data.fill_(self.sigma_init / math.sqrt(self.in_features))
        self.bias_sigma.data.fill_(self.sigma_init / math.sqrt(self.out_features))

    def _factorised_noise(self, size):
        """生成 Factorised Gaussian noise"""
        x = torch.randn(size)
        return x.sign().mul(x.abs().sqrt())

    def sample_noise(self):
        """采样新的噪声"""
        p_noise = self._factorised_noise((self.in_features, 1))
        q_noise = self._factorised_noise((1, self.out_features))
        self.weight_epsilon.copy_((p_noise @ q_noise).T)
        self.bias_epsilon.copy_(self._factorised_noise(self.out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            self.sample_noise()
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
            return F.linear(x, weight, bias)
        else:
            return F.linear(x, self.weight_mu, self.bias_mu)

class CollaborationHead(nn.Module):
    def __init__(self, input_dim, context_dim, target_count, position_count):
        super().__init__()
        self.input_dim = input_dim
        self.context_dim = context_dim
        self.target_count = target_count
        self.position_count = position_count

        self.shared = MLP([input_dim + context_dim, 256], "collaboration_shared", non_linearity_last=True)
        self.type_head = MLP([256, 64, 4], "collaboration_type", non_linearity_last=False)
        self.position_head = MLP(
            [256, 128, position_count], "collaboration_position", non_linearity_last=False
        )
        self.target_key = make_fc_layer(32, 32)
        self.target_query = make_fc_layer(256, 32)
        self.value_head = MLP([256, 64, 1], "collaboration_value", non_linearity_last=False)

    def forward(self, ai_lstm, context, target_embeddings):
        B, L, _ = ai_lstm.shape
        shared = self.shared(torch.cat([ai_lstm, context], dim=-1).reshape(B * L, -1))

        type_logits = self.type_head(shared).reshape(B, L, 4)
        position_logits = self.position_head(shared).reshape(B, L, self.position_count)

        keys = self.target_key(target_embeddings.reshape(B * L, self.target_count, 32))
        query = self.target_query(shared)
        target_logits = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1).reshape(B, L, self.target_count)
        value = self.value_head(shared).reshape(B, L, 1)
        return [type_logits, target_logits, position_logits], value


class PolicyValueHead(nn.Module):
    """
    策略与价值网络头，接收 LSTM 输出并计算动作 logits 和价值。
    """
    def __init__(
        self,
        input_dim: int,
        img_feature_size: int,
        action_dims: list,
        target_entity_count: int = 39,
        use_noisy_net: bool = False
    ):
        super().__init__()
        self.input_dim = input_dim  # 1024 + 256
        self.img_feature_size = img_feature_size  # 256
        self.action_dims = action_dims[:4]  # [13, 25, 42, 42, 39] 不包含最后的target维度
        self.target_entity_count = target_entity_count
        self.use_noisy_net = use_noisy_net

        # --- 价值头 (Single-Head Value) ---
        self.shared_value_dense = MLP([input_dim, 128], 'shared_value', non_linearity_last=True)
        self.value_head = MLP([128, 64, 1], 'value', non_linearity_last=False)

        # --- 动作头 (Action Heads) ---
        # 前5个动作头使用 NoisyLinear
        self.action_heads = nn.ModuleList()
        for i, dim in enumerate(self.action_dims):
            # 移动和技能偏移量这3个头，需要拼接图像特征
            in_dim = input_dim + img_feature_size if i in [1, 2, 3] else input_dim
            mlp = nn.Sequential(make_fc_layer(in_dim, 64), nn.ReLU())
            self.action_heads.append(mlp)
            if self.use_noisy_net:
                mlp.add_module(f'noisy_action_head{i}', NoisyLinear(64, dim))
            else:
                mlp.add_module(f'action_head{i}', make_fc_layer(64, dim))
        
        # --- 目标选择注意力 (Target Attention) ---
        self.attention_key_dense = make_fc_layer(32, 32)
        self.attention_query_dense = make_fc_layer(input_dim, 32)
        # 用于调节 query 的门控
        self.button_gate_dense = make_fc_layer(self.action_dims[0], 32)

    def forward(self, lstm_outputs: torch.Tensor, img_feature: torch.Tensor, tar_embeds: torch.Tensor):
        H, B, L, _ = lstm_outputs.shape
        N = H * B * L # 合并所有批次维度
        
        # --- 预处理：合并 H, B, L 维度 ---
        # [H, B, L, D] -> [N, D]
        lstm_flat = lstm_outputs.reshape(N, self.input_dim)
        img_flat = img_feature.reshape(N, self.img_feature_size)
        # [H, B, L, 39, 32] -> [N, 39, 32]
        tar_embeds_flat = tar_embeds.reshape(N, self.target_entity_count, 32)

        # --- 1. 价值头计算 ---
        value_feature = self.shared_value_dense(lstm_flat)
        values_list = [self.value_head(value_feature).reshape(H, B, L, 1)]

        # --- 2. 动作头计算 (除目标外) ---
        action_logits = []
        for i, head in enumerate(self.action_heads):
            if i in [1, 2, 3]: # 移动, 技能偏移X, 技能偏移Z
                input_feature = torch.cat([lstm_flat, img_flat], dim=1)
            else:
                input_feature = lstm_flat
            
            logit = head(input_feature)
            action_logits.append(logit)
        
        # --- 3. 目标选择注意力计算 ---
        # Key: 来自所有实体 [N, 39, 32]
        keys = self.attention_key_dense(tar_embeds_flat)
        # Query: 来自 LSTM 输出 [N, 32]
        query = self.attention_query_dense(lstm_flat)
        
        # Gate: 用 button 动作的输出对 query 进行门控
        button_logits = action_logits[0] # 第一个动作是 button
        button_gate = torch.sigmoid(self.button_gate_dense(button_logits))
        gated_query = query * button_gate
        
        # 计算注意力分数
        # keys: [N, 39, 32], gated_query: [N, 32, 1]
        attention_scores = torch.bmm(keys, gated_query.unsqueeze(-1)) # -> [N, 39, 1]
        target_logit = attention_scores.squeeze(-1) # -> [N, 39]
        action_logits.append(target_logit)
        
        # --- 4. 还原动作 logits 的形状 ---
        final_action_logits_list = []
        for i, logit in enumerate(action_logits):
            action_dim = self.target_entity_count if i == len(self.action_dims) else self.action_dims[i]
            final_action_logits_list.append(logit.reshape(H, B, L, action_dim))

        return values_list, final_action_logits_list

def test_policy_value_head():
    hero_num = 3
    batch_size = 4
    seq_len = 10
    lstm_size = 1024
    img_feature_size = 128
    action_dims = [13, 25, 42, 42] # 前4个维度的动作，不包括target
    target_entity_count = 39
    use_noisy_net = False
    
    model = PolicyValueHead(
        input_dim=lstm_size,
        img_feature_size=img_feature_size,
        action_dims=action_dims,
        target_entity_count=target_entity_count,
        use_noisy_net=use_noisy_net
    )
    
    # 创建虚拟输入
    lstm_outputs = torch.randn(hero_num, batch_size, seq_len, lstm_size)
    img_feature = torch.randn(hero_num, batch_size, seq_len, img_feature_size)
    tar_embeds = torch.randn(hero_num, batch_size, seq_len, target_entity_count, 32)

    # --- 验证 Noisy Layer 的开关功能 ---
    print("--- 验证 Noisy Layer 开关 ---")
    # 训练模式
    model.train()
    _, logits_train1 = model(lstm_outputs, img_feature, tar_embeds)
    _, logits_train2 = model(lstm_outputs, img_feature, tar_embeds)
    # 两次输出应该因为噪声而不同
    is_different_in_train = not torch.allclose(logits_train1[0], logits_train2[0])
    print(f"训练模式下，两次输出是否不同: {is_different_in_train}")
    assert not use_noisy_net or is_different_in_train
    
    # 评估模式
    model.eval()
    _, logits_eval1 = model(lstm_outputs, img_feature, tar_embeds)
    _, logits_eval2 = model(lstm_outputs, img_feature, tar_embeds)
    # 两次输出应该因为关闭噪声而相同
    is_same_in_eval = torch.allclose(logits_eval1[0], logits_eval2[0])
    print(f"评估模式下，两次输出是否相同: {is_same_in_eval}")
    assert is_same_in_eval
    
    # --- 验证输出形状 ---
    print("\n--- 验证输出形状 ---")
    value_list, final_logits = model(lstm_outputs, img_feature, tar_embeds)
    
    for i, value in enumerate(value_list):
        print(f"  价值 {i}: {value.shape}")
        assert value.shape == (hero_num, batch_size, seq_len, 1)
    
    print("动作 Logits 输出形状列表:")
    expected_action_dims = action_dims + [target_entity_count]
    for i, logit in enumerate(final_logits):
        print(f"  动作 {i}: {logit.shape}")
        assert logit.shape == (hero_num, batch_size, seq_len, expected_action_dims[i])
        
    print("\n测试通过! ✅")


#######################
## Utility functions ##
#######################

def make_fc_layer(in_features: int, out_features: int):
    """
    Wrapper function to create and initialize a linear layer

    Args:
        in_features (int): ``in_features``
        out_features (int): ``out_features``

    Returns:
        nn.Linear: the initialized linear layer
    """
    """
    包装函数，用于创建和初始化一个线性层

    参数:
        in_features (int): ``in_features``
        out_features (int): ``out_features``

    返回:
        nn.Linear: 初始化的线性层
    """
    fc_layer = nn.Linear(in_features, out_features)

    # initialize weight and bias
    nn.init.orthogonal_(fc_layer.weight)
    nn.init.zeros_(fc_layer.bias)

    return fc_layer

class MLP(nn.Module):
    def __init__(
        self,
        fc_feat_dim_list: List[int],
        name: str,
        non_linearity: nn.Module = nn.ReLU,
        non_linearity_last: bool = False,
    ):
        """
        Create a MLP object

        Args:
            fc_feat_dim_list (List[int]): ``in_features`` of the first linear layer followed by
                ``out_features`` of each linear layer
            name (str): human-friendly name, serving as prefix of each comprising layers
            non_linearity (nn.Module, optional): the activation function to use. Defaults to nn.ReLU.
            non_linearity_last (bool, optional): whether to append a activation function in the end.
                Defaults to False.
        """
        """
        创建一个 MLP 对象

        参数:
            fc_feat_dim_list (List[int]): 第一个线性层的 ``in_features``，后续每个线性层的 ``out_features``
            name (str): 便于识别的名称，作为每个组成层的前缀
            non_linearity (nn.Module, 可选): 要使用的激活函数。默认为 nn.ReLU。
            non_linearity_last (bool, 可选): 是否在最后附加一个激活函数。默认为 False。
        """
        super(MLP, self).__init__()
        self.fc_layers = nn.Sequential()
        for i in range(len(fc_feat_dim_list) - 1):
            fc_layer = make_fc_layer(fc_feat_dim_list[i], fc_feat_dim_list[i + 1])
            self.fc_layers.add_module("{0}_fc{1}".format(name, i + 1), fc_layer)
            if i + 1 < len(fc_feat_dim_list) - 1 or non_linearity_last:
                self.fc_layers.add_module("{0}_non_linear{1}".format(name, i + 1), non_linearity())

    def forward(self, data):
        return self.fc_layers(data)

class ChannelAttention2D(nn.Module):
    def __init__(self, shape_2d, in_channels, inner_att_unit_list, name):
        super(ChannelAttention2D, self).__init__()
        self.attention_mlp = MLP([in_channels,]+inner_att_unit_list+[in_channels,], '{}_att_mlp'.format(name))
        self.att_sigmoid = nn.Sigmoid()
        self.shape_2d = shape_2d

    # input: (batchsize, in_channels, shape_2d[0], shape_2d[1])
    def forward(self, x):
        scale = x.mean(dim=(-2,-1)) # avg on shape_2d dim
        scale = self.attention_mlp(scale)
        scale = self.att_sigmoid(scale)
        scale = scale.unsqueeze(-1).unsqueeze(-1).repeat((1,1,self.shape_2d[0],self.shape_2d[1]))
        out = x + torch.multiply(x,scale)
        return out

if __name__ == '__main__':
    # test_hero_image_encoder()
    test_hero_encoder()
    test_monster_encoder()
    test_soldier_encoder()
    test_organ_encoder()
    test_bullet_encoder()
    # test_global_feature_encoder()
    # test_team_feature_merger()
    test_lnlstm_fusion_encoder()
    # test_policy_value_head()
