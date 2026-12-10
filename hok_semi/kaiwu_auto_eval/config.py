import os
from typing import Dict, Set

""" 用户名相关 """
user_email = os.getenv("KAIWU_USER_EMAIL", "")
user_password = os.getenv("KAIWU_USER_PASSWORD", "")

""" 自动评估 """
# 评估界面, 注意需要给出stage后面完整的编号
base_url = "https://tencentarena.com/p/competition/stage/444/7581/11425"  # 2026王者复赛1v1（西部区域赛决赛）
# 评估界面的标题, 用于判断是否进入评估界面
eval_page_title = "智能体决策挑战-1v1"
# 一个包含已处理模型名称的集合，用于避免重复评估
add_model_set: Set[str] = set()
# 之前预训练的总时长 (格式例如79h20min50s)
previous_train_time = {
    "v1_2_1": "54h22min",
    "v1_2_2": "127h6min",
    "v1_2_6": "176h39min",
    "v1_2_8": "221h59min",
    "v1_2_9": "272h36min",
    "v1_2_10": "378h17min26s",
    "v1_2_11": "454h5min5s",
    "v1_2_12": "505h32min",
    "v1_2_15": "406h58min",
    "v1_3": "52h52min",
    "v1_4": "97h52min",
    "v1_5": "170h3min",
    "v1_6": "250h47min33s",
    "v1_7": "351h47min"
}
# 存储待评估的对手模型及其在任务名称中的缩写
eval_model_dict: Dict[str, str] = {
    # '90245': '90k',
    # '150877': '151k',
    # '203214': '203k',
    # '318607': '319k',
    # '421060': '421k',
    # '435387': '435k',
    # '580517': '581k',
    # '659920': '660k',
    # '753337': '753k',
    # '799513': '800k',
    # 'baseline7': 'b7',
    # "v1_2_1_33384": 33384,
    # "v1_3_55608": "55608",
    # 'v1_4_92529': '92529',
    # "官方-baseline3":'b3',
    # 'v1_5_131256': '131256',
    "官方-baseline5":'b5',
}
# 对战的回合数 (最大为5)
battle_rounds = 8
# 最大同时运行的评估任务数，运行中的评估数 <= 此值时可以开启新的评估
max_running_evals = 2
# 节省模式：开启后，新训练模型提交到模型管理后，会先等待上一个评估任务耗时 * 倍率，再开启新评估
save_mode_enabled = False
# 节省模式等待倍率
save_mode_wait_multiplier = 0.5
# 获取评估结果胜率时，读取的最大页数
max_eval_pages = 10
