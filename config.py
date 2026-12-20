import os
import math

# ============================================================
# CARLA 连接
# ============================================================
CARLA_HOST = 'localhost'
CARLA_PORT = 2000
CARLA_TIMEOUT = 10.0

# ============================================================
# 数据采集
# ============================================================
WARMUP_SECONDS = 5.0
TOTAL_SAMPLES = 40000
NUM_VEHICLES = 65
NUM_PEDESTRIANS = 20

SYNC_CONFIG = {
    'synchronous_mode': True,
    'fixed_delta_seconds': 0.05  # 20 FPS
}

SAMPLING_CONFIG = {
    'sample_every_frames': 40,   # 保留以兼容旧代码；Triplet 模式下实际使用 TRIPLET_CONFIG
}

# ============================================================
# Triplet 采集配置（三联帧连续性保障）
# ============================================================
TRIPLET_CONFIG = {
    # 每隔多少个 CARLA 帧触发一次候选帧（10帧 × 0.05s = 0.5s，即 5 Hz 采样）
    'candidate_every_frames': 10,
    # Rolling buffer 最大缓存帧数
    'buffer_size': 4,
    # 三联帧大小（t-1, t, t+1）
    'triplet_size': 3,
    # 基准帧（t-1）的车辆 actor_id 至少有多少比例出现在后续帧中才通过验证
    'overlap_threshold': 0.75,
    # 基准帧中至少存在多少辆车才触发 overlap 校验（0 = 纯静态场景也通过）
    'min_vehicles': 1,
    # 验证通过后从 buffer 中 popleft 的次数（1 = 最大帧密度，相邻 triplet 共享 1 帧）
    'slide_after_commit': 1,
    # 是否同时验证步行者的连续性
    'validate_pedestrians': False,
    # 连续丢弃多少个候选帧后强制清空 buffer（防止在高动态路口永久卡住）
    'max_skip_before_reset': 20,
    # 感知延迟补偿偏移量（单位：帧）。由于渲染延迟，传感器图像通常滞后于物理位置。
    # V9: 尝试 0 偏移以实现几何-语义完全同帧对齐。
    # V10: 回归物理现实，通常渲染延迟为 1-2 帧。
    'alignment_offset': 1,
}

# ============================================================
# 相机配置（相对自车坐标系）
# ============================================================
CAMERA_CONFIG = {
    'front': {
        'location': (2.5, 0.0, 1.8),
        'rotation': (0.0, 0.0, 0.0),
        'fov': 110.0
    },
    'left': {
        'location': (0.0, -1.5, 1.8),
        'rotation': (0.0, -90.0, 0.0),
        'fov': 110.0
    },
    'right': {
        'location': (0.0, 1.5, 1.8),
        'rotation': (0.0, 90.0, 0.0),
        'fov': 110.0
    },
    'rear': {
        'location': (-2.0, 0.0, 1.8),
        'rotation': (0.0, 180.0, 0.0),
        'fov': 110.0
    }
}

# 原始相机图像尺寸（dataset 投影网格用，避免依赖每次 imread 读 shape）
ORIG_IMG_WIDTH = 768
ORIG_IMG_HEIGHT = 512

# ============================================================
# BEV 配置（256×256, ±20m, ~0.156m/px）
# ============================================================
BEV_CONFIG = {
    'width': 256,
    'height': 256,
    'resolution': 0.156,  # 40m / 256
    'range_x': 20.0,
    'range_y': 20.0
}

# ============================================================
# 风险场配置
# ============================================================
RISK_CONFIG = {
    # 衰减 & 核函数
    'lambda_decay': 9.0,
    'gaussian_sigma_m': 4.8,
    'gaussian_weight': 0.7,
    'yukawa_weight': 0.3,
    # 速度 / 方向
    'speed_alpha': 0.08,
    'direction_beta': 0.15,
    'direction_elongation': 0.5,
    # 类型权重
    'type_weights': {
        'pedestrian': 1.5,
        'bicycle': 1.8,
        'vehicle': 2.0,
        'truck': 3.0
    },
    # 尺寸权重
    'size_weight_max': 2.5,
    'size_weight_base': 8.0,
    # 后处理
    'gaussian_sigma': 1.0,
    'min_risk_threshold': 0.001,
    # 动态风险归一化（c 越大饱和越缓，保留中间梯度；soft_cap 限制辐射顶值，仅本体可达 1.0）
    'dynamic_norm_mode': 'rational',
    'dynamic_saturation_c': 5.0,
    'dynamic_saturation_k': 0.7,
    'dynamic_soft_cap': 0.95,
    # 类人感知加权
    'ttc_tau': 3.0,
    'v_close_alpha': 0.15,
    'risk_p_norm': 4.0,
    'occlusion_opacity_default': 0.8,
    'forward_priority_weight': 1.25,
    'approaching_weight': 1.2,
    # --- Phase 4: Ego-centric Dynamic Risk Parameters ---
    'k_r': 2.2,                   # V21.6: 进一步收紧核心高位区，确保 0.95 核心不臃肿
    'k_theta': 1.2,               # 相对运动方向敏感度
    'k_m': 0.05,                  # 质量影响系数
    'rho_1': 0.5,                 # 自车质量贡献比
    'rho_2': 0.3,                 # 自车速度贡献比
    'k_v': 0.3,                   # 速度指数
    'k_c': 0.5,                   # 基线常数
    'ellipse_axis_scale': 0.40,   # V21.6: 适度收紧整体比例，配合 k_r 强化核心区压缩
    
    # --- V21: VK-SRF (物理屏蔽与形态演变) ---
    'shielding_factor_dynamic': 0.4,  # 被动态物体遮挡时的直接风险削弱系数
    'radial_attenuation_per_layer': 0.18, # V21.5: 提升层级衰减，拉开前后差距
    'distance_decay_gamma': 0.035,    # V21.6: 提升距离衰减，收紧远端辐射场
    'gap_anisotropy_deg': 3.0,        # V21.6: 降低偏转角度，减少近距离遮挡时的“溅射”不自然感
    'body_mask_min_vis': 0.05,        # 触发本体 1.0 风险的最小可见度门槛
    
    # 方向辐射控制
    'dir_concentration': 2.5,    # von-Mises 集中度 (越大射束越窄，后向衰减越强)
    'receding_threshold': -0.2,    # 远离物体的相对速度阈值 (低于此值风险极低)
    'occlusion_dist_weight': 0.5, # 遮挡随距离衰减的权重
    # 两轮车 OBB 最小物理尺寸（CARLA bbox 仅包车体核心，此处补足车把/座垫等直觉长度）
    'body_mask_two_wheeler_min_half_length_m': 0.75,  # 半长 ≥ 0.75 m → 总长 ≥ 1.5 m
    'body_mask_two_wheeler_min_half_width_m': 0.30,  # 半宽 ≥ 0.30 m → 总宽 ≥ 0.6 m
}

# ============================================================
# 可见性检测配置
# ============================================================
VISIBILITY_CONFIG = {
    'use_bev_detection': True,
    'use_instance_verification': True,  # 启用基于相机实例分割的验证
    'max_distance': 60.0,
    # 射线追踪 (BEV fallback)
    'raycast_blocking_threshold': 5,
    'raycast_sample_interval': 2,
    
    # --- 智能遮挡 V10: 身份桥接与几何对齐 ---
    'hard_occlusion_threshold': 0.18,  # V21.3: 上调门槛以过滤碎碎信号
    'hard_occlusion_threshold_bicycle': 0.07,  # 两轮车/骨架目标进入 PARTIAL 的低阈值
    'full_visible_threshold': 0.5,
    'alignment_offset': 1,             # GPU 渲染延迟：通常为 1 帧
    
    # 物理几何约束
    'z_clip_min': 0.1,
    'min_valid_corners': 2,
    'roi_shrink_factor': 0.05,
    'visibility_filling_factor': 0.8,
    
    # 身份确认 (Identity Bridge)
    'id_mapping_threshold': 0.1,      # 目标像素占 ROI 至少 10% 视为初步确认
    'semantic_match_weight': 0.7,      # 语义符合但 ID 不符时的惩罚系数
    'id_mapping_memory_frames': 20,    # 映射关系在证据微弱时保留的帧数
    
    # 类别感知的物理填充率 (解决骨架物体/小目标分数偏低问题)
    'category_filling_factors': {
        'vehicle': 0.8,
        'truck': 0.9,
        'pedestrian': 0.3,
        'bicycle': 0.2,
        'motorcycle': 0.25,
        'default': 0.5
    },
    
    # V12: 背景语义预过滤 (Cityscapes 标签集)
    # 0:Road, 1:Sidewalk, 2:Building, 3:Wall, 4:Fence, 5:Pole, 6:TrafficLight, 
    # 7:TrafficSign, 8:Vegetation, 9:Terrain, 10:Sky
    'background_semantic_ids': (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
    # V13: 时序韧性与受卫补偿 (Guarded Resilience)
    'neighborhood_radius_max': 12,     # 邻域聚合最大半径 (像素)
    'neighborhood_radius_min': 5,      # 邻域聚合最小半径 (针对远距离物体)
    'roi_padding_max': 4,              # 近场 ROI 扩张像素
    'temporal_lock_frames': 5,         # 时序锁最大维持帧数
    'temporal_lock_decay': 0.75,       # 时序锁每帧衰减系数
    'bev_fallback_weight_threshold': 0.15, # 当相机权重低于此值时触发 BEV 补充
    'bev_fallback_max_vis': 0.4,       # BEV 补充证据的最高分值 (封死在 PARTIAL)
    
    # V14: 物理锁定与最大可见度优先 (Max-Visibility & Physics Lock)
    'visible_threshold_bicycle': 0.25, # 自行车标记为 VISIBLE 的更宽松门槛
    'velocity_padding_factor': 0.15,   # 速度感知的 ROI 扩张系数 (px per m/s)
    'body_risk_lock_enable': True,     # 强制本体风险不衰减
    'physics_aided_cleaning': True,    # 启用物理 OBB 强刷静态层
    
    # V18: 深度严谨身份与家族细化 (Rigorous Identity & Depth)
    'near_field_clamped_weight': 0.7,    # 近场权重上限 (防止无视方位角)
    'near_field_radius': 8.0,            # 近场几何保底半径 (V18: 5.0->8.0)
    'azimuth_min_match_weight': 0.1,     # 相机归属保底权重 (解决 NONE/MATCH)
    'forced_eviction_frames': 2,         # 零证据强制重映射阈值
    'overlap_blacklist_iou': 0.1,        # 遮挡黑名单的 ROI 重叠阈值
    'instant_remap_ratio': 0.5,          # 强证据瞬时重映射阈值 (无需等待迟滞)
    'remapping_hysteresis_frames': 3,    # 身份确认迟滞帧数

    # 语义共生家族 (解决自残与误伤)
    'semantic_groups': {
        'group_4w': (14, 15, 16, 17),       # 四轮车 (Car, Truck, Bus, Train) - 内部不共生
        'group_human': (12, 13, 18, 19),    # 人力/二轮共生组 (Ped, Rider, Moto, Bike) - 内部共生豁免
    },

    'azimuth_gate_enable': True,
    'azimuth_sigma_deg': 60.0,         # 增加归属模糊度，靠证据决胜
    'azimuth_min_weight': 0.05,
    
    'semantic_boost_enable': True,
    'visibility_vehicle_semantic_ids': (10, 13, 14, 15, 16, 17, 18, 19),
    'visibility_pedestrian_semantic_ids': (11, 12),
    'debug_log_per_camera': False,
    'use_ema_for_decision': False,
    # V20.4: 两轮车弱语义启动与分母收紧
    'skeleton_score_roi_scale': 1.0,          # 两轮车评分 ROI 缩放（降低 expected_pixels）
    'skeleton_bootstrap_min_px': 8,           # 语义弱时实例自启动最小像素
    'skeleton_bootstrap_center_dist_px': 25,  # V20.5: 放宽中心距以增强 bootstrap 鲁棒性
    'skeleton_bootstrap_confirm_frames': 2,   # 语义弱实例转正式映射的确认帧数
}

# ============================================================
# 静态风险配置
# ============================================================
STATIC_RISK_CONFIG = {
    'enable': True,
    # 距离衰减阈值（米）
    'decay_thresholds': {
        'building': 10.0,             # V21.6: 缩小静态建筑衰减，腾出安全区空间
        'obstacle': 10.0,
        'sidewalk': 0.6,              # V21.6: 适度放宽以提升稳定性
        'traffic_island': 0.6,        # V21.6: 适度放宽以提升稳定性
    },
    'radiation_decay': 2.5,
    # 时序平滑 (EMA)
    'ema_alpha': 0.4,                 # (已废弃) 
    'static_hysteresis_frames': 0,    # V21.11: 彻底关闭无补偿的滞后记忆，确保零幻觉，底线是保护可行驶区域
    'debug_static_island_guard': True, # 输出交通岛是否被 pure_road 覆盖的调试信息
    'static_persistence_max': 5,      # V21.7: 静态语义持久化最大计分
    'static_persistence_threshold': 3,# V21.7: 触发保护的持久化分数门槛
    'static_road_gap_persistence_max': 5,      # V21.8: 道路缺口(Gap)持久化最大计分
    'static_road_gap_persistence_threshold': 2,# V21.8: 触发缺口保护的计分门槛
    # 硬约束
    'hard_constraints': {
        'curb': 1.0,
        'building': 1.0,
        'island': 1.0,
    },
    # 路权修复 & 感知边界
    'enable_map_refinement': True,
    'aerial_labels': {6, 7, 12},
    'drivable_corridor_width': 4.0,
    'outer_boundary_risk': 1.0,
    'soft_cap': 0.8,
    'sidewalk_soft_min': 0.6,
    'sidewalk_soft_max': 0.8,
    'corridor_soft_min': 0.3,
    'corridor_soft_max': 0.6,
    # BEV 调试
    'save_bev_debug_images': False,
    'bev_debug_image_dir': './debug_bev',
    'debug_image_save_interval': 10,
    # 高度过滤
    'height_filter_threshold': 2.5,
    'bev_camera_height_m': 200.0,
    'enable_smoothing': True,
    # B1 路权先验（膨胀核，奇数）
    'road_prior_dilate_kernel': 7,
    'sidewalk_prior_dilate_kernel': 7,
    'height_filter_kernel': 5,
    'height_filter_dilate_kernel': 3,
    # 小面积悬空过滤（Pole/TrafficLight/TrafficSign 连通域面积低于此值视为投影，改为 Road）
    'aerial_min_area_px': 15,
}

# ============================================================
# BEV 过滤配置
# ============================================================
BEV_FILTER_CONFIG = {
    'object_clarification': {
        'min_area_ratio': 0.05,
        'roadline_min_area': 5,
    },
    'grid_line_filter': {
        'min_area': 10,
        'max_width': 50,
        'max_height': 50,
        'min_horizontal_lines': 3,
        'min_vertical_lines': 3,
        'density_threshold': 0.3,
    },
    'lane_marking_filter': {
        'min_area': 10,
        'max_area': 500,
        'aspect_ratio_threshold': 1.5,
        'thickness_threshold': 0.2,
        'min_area_for_arrow': 400,
    },
    'building_fill': {
        'static_obstacle_labels': {3, 4, 5, 20, 28},
    },
    'road_processing': {
        'morphology_kernel_size': (15, 15),
        'morphology_iterations': 2,
        'min_area_ratio': 0.01,
    },
    'traffic_island': {
        'min_area': 100,
        'max_area': 10000,
        'min_aspect_ratio': 1.5,
        'min_circularity': 0.5,
        'min_surrounded_ratio': 0.7,
    },
    'boundary_extraction': {
        'boundary_width': 4,
        'smoothing_kernel': (3, 3),
    },
}

# ============================================================
# 调试开关
# ============================================================
DEBUG_VISIBILITY = {
    'enable': False,                   # 是否生成可见性调试信息
    'show_text': True,                # 是否在调试图中显示具体数值
    'save_debug_images': False,        # 必须设为 True 以在独立目录保存调试图
    'base_dir': './debug_visibility', # 独立保存路径
}

# ============================================================
# debug_fusion：风险场 + BEV 语义叠加可视化（./debug_fusion，见 debug_utils.visualize_risk_fusion）
# ============================================================
DEBUG_FUSION = {
    'enable': False,
    # RiskFieldModel 内部计数器每 N 次 calculate_risk_field 保存一张（降低 IO）
    'every_n_calls': 5,
}

# ============================================================
# 数据保存
# ============================================================
DATA_SAVE_CONFIG = {
    'base_dir': './carla_dataset',
    'image_format': 'png',
    'calib_format': 'txt',
    'risk_format': 'npy',
}


# ============================================================
# 目录初始化
# ============================================================
def create_directory_structure():
    base_dir = DATA_SAVE_CONFIG['base_dir']
    for dir_name in ['image_front', 'image_left', 'image_right', 'image_rear',
                     'calib', 'data', 'heatmap', 'triplet_meta']:
        os.makedirs(os.path.join(base_dir, dir_name), exist_ok=True)
    if STATIC_RISK_CONFIG.get('save_bev_debug_images', False):
        os.makedirs(STATIC_RISK_CONFIG['bev_debug_image_dir'], exist_ok=True)
    if DEBUG_FUSION.get('enable'):
        os.makedirs('./debug_fusion', exist_ok=True)
    if DEBUG_VISIBILITY.get('enable'):
        os.makedirs(DEBUG_VISIBILITY['base_dir'], exist_ok=True)


create_directory_structure()
