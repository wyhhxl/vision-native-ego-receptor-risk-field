"""
Unified static risk generator with distance-based decay.
"""
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from config import BEV_CONFIG, STATIC_RISK_CONFIG


class StaticRiskGenerator:
    """Compute static risk field from cleaned BEV semantic frame."""

    def __init__(self, bev_config=None, static_config=None):
        self.bev_config = bev_config or BEV_CONFIG
        self.static_config = static_config or STATIC_RISK_CONFIG
        self.height = self.bev_config['height']
        self.width = self.bev_config['width']
        self.resolution = self.bev_config['resolution']
        self._cos_theta = None  # 用于把“沿射线深度”转成“垂直高度”

        decay_cfg = self.static_config.get('decay_thresholds', {})
        self.decay_thresholds = {
            'building': decay_cfg.get('building', 1.0),
            'sidewalk': decay_cfg.get('sidewalk', 0.3),
            'traffic_island': decay_cfg.get('traffic_island', 0.3),
        }

        self.hard_constraints = self.static_config.get('hard_constraints', {})

        # Semantic labels
        self.LABEL_ROAD = 1
        self.LABEL_SIDEWALK = 2
        self.LABEL_BUILDINGS = {3, 4, 5, 20, 28}  # Building, Wall, Fence, Static, GuardRail
        # 扩展静态障碍物类别（不包括植物，已卸载）
        self.STATIC_OBSTACLES = {
            10: 'terrain',     # Terrain（草丛、地形）
            3: 'building',     # Building
            4: 'wall',         # Wall
            5: 'fence',        # Fence
            20: 'static',      # Static
            28: 'guardrail',   # GuardRail
        }

    def compute(self, semantic_frame, road_mask, sidewalk_mask,
                road_boundary, sidewalk_inner, sidewalk_outer,
                traffic_islands, dynamic_objects_mask=None,
                depth_frame=None):
        """
        生成静态先验约束场（Hard/Soft拆分的单通道表达）：
        - 走廊外（距道路 > drivable_corridor_width）：硬约束 = 1.0（不可通行边界）
        - 走廊内（0~drivable_corridor_width）：强软约束带 = [0, soft_cap]（路缘/人行区联通过渡）
        - 建筑/墙/护栏/安全岛/静态障碍本体：硬约束 = 1.0
        返回单通道 static_risk，其中值域只包含：
        - 1.0：硬约束区域（可直接分解得到 S_hard）
        - [0, soft_cap]：软静态约束（可分解得到 S_soft）
        """
        # 注意：B1 版本已经在 StaticRiskProcessor 中完成“高度过滤 + 路权修复”，并且会在修复后重新生成 road_mask。
        # 因此这里不再对语义/道路掩码做二次修复，避免出现“语义改了但 road_mask 没改”的不一致。
        road_bool = road_mask.astype(bool)
        height, width = self.height, self.width
        res = float(self.resolution)

        # 到道路的欧氏距离（米）；道路像素距离为0
        dist_to_road = distance_transform_edt(~road_bool) * res

        d_limit = float(self.static_config.get('drivable_corridor_width', 4.0))
        soft_cap = float(self.static_config.get('soft_cap', 0.65))

        # -----------------------------
        # 1) 软静态：走廊内强软约束带（0~d_limit）
        # 需求：
        # - 越偏离道路风险越高（随 dist_to_road 单调递增）
        # - 人行区(Sidewalk)固定在 [0.6, 0.8]，并且边界应清晰可辨
        # - 非人行区走廊带使用较低范围，避免吞噬动态对比度
        # -----------------------------
        s_soft = np.zeros((height, width), dtype=np.float32)
        if d_limit > 1e-6:
            t = np.clip(dist_to_road / d_limit, 0.0, 1.0).astype(np.float32)
            smooth = t * t * (3.0 - 2.0 * t)  # smoothstep
            band = (~road_bool) & (dist_to_road > 0.0) & (dist_to_road <= d_limit)
            sidewalk_bool = sidewalk_mask.astype(bool) if sidewalk_mask is not None else np.zeros_like(road_bool)

            sw_min = float(self.static_config.get('sidewalk_soft_min', 0.6))
            sw_max = float(self.static_config.get('sidewalk_soft_max', 0.8))
            co_min = float(self.static_config.get('corridor_soft_min', 0.3))
            co_max = float(self.static_config.get('corridor_soft_max', 0.6))

            # 安全兜底：保持单调且在 [0,1]
            sw_min, sw_max = max(0.0, min(sw_min, 1.0)), max(0.0, min(sw_max, 1.0))
            co_min, co_max = max(0.0, min(co_min, 1.0)), max(0.0, min(co_max, 1.0))
            if sw_max < sw_min:
                sw_min, sw_max = sw_max, sw_min
            if co_max < co_min:
                co_min, co_max = co_max, co_min

            # 人行区：d≈0 -> sw_min；d≈d_limit -> sw_max
            sw_band = band & sidewalk_bool
            if np.any(sw_band):
                s_soft[sw_band] = sw_min + (sw_max - sw_min) * smooth[sw_band]

            # 非人行区走廊带：d≈0 -> co_min；d≈d_limit -> co_max
            co_band = band & (~sidewalk_bool)
            if np.any(co_band):
                s_soft[co_band] = co_min + (co_max - co_min) * smooth[co_band]

            # 最后再做一次 cap（用于融合一致性）
            if soft_cap > 0:
                s_soft = np.minimum(s_soft, soft_cap).astype(np.float32)

        # -----------------------------
        # 2) 硬约束：障碍本体 + 走廊外不可通行边界
        # -----------------------------
        hard_mask = np.zeros((height, width), dtype=bool)

        # 2.1 建筑/墙/围栏/静态物/护栏（本体硬约束）
        building_labels = {3, 4, 5, 20, 28}
        hard_mask |= np.isin(semantic_frame, list(building_labels))

        # 2.2 交通安全岛本体（填充内部）
        island_bool = np.zeros((height, width), dtype=bool)
        if traffic_islands is not None:
            island_uint8 = (traffic_islands > 0).astype(np.uint8) * 255
            contours, _ = cv2.findContours(island_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) > 0:
                island_fill = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(island_fill, contours, 1)
                island_bool = island_fill.astype(bool)
                hard_mask |= island_bool
            else:
                hard_mask |= (traffic_islands > 0)
                island_bool = (traffic_islands > 0)

        # 2.3 静态障碍物（Terrain等）保持硬约束，避免草地/地形被当作可通行
        hard_mask |= (semantic_frame == 10)  # Terrain

        # 2.4 走廊外不可通行边界（你的选择：>4m 直接 hard=1）
        hard_mask |= ((~road_bool) & (dist_to_road > d_limit))

        # 2.5 动态对象掩码不纳入静态 hard：
        # dynamic_objects_mask 来自“按语义标签移除动态像素”，在少数帧可能因语义噪声被放大，
        # 会导致静态 hard 出现大块污染。动态本体应由动态风险 D 表达。

        # 硬约束区域不再叠加软风险（避免双计）
        s_soft[hard_mask] = 0.0

        # 道路内部：强制为0（防止路面纹理/边缘噪声引入静态底座）
        pure_road = cv2.erode(road_bool.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3).astype(bool)
        s_soft[pure_road] = 0.0
        # 关键修复：即使像素被上游清理成 Road，也不应抹掉交通岛硬约束
        road_clear_mask = pure_road & (~island_bool)
        hard_mask[road_clear_mask] = False

        if self.static_config.get('debug_static_island_guard', False):
            island_px = int(np.count_nonzero(island_bool))
            overlap_px = int(np.count_nonzero(pure_road & island_bool))
            print(f"[StaticRisk-Guard] island_px={island_px} overlap_with_pure_road={overlap_px}")

        static_risk = np.maximum(s_soft, hard_mask.astype(np.float32))
        static_risk = np.clip(static_risk, 0.0, 1.0).astype(np.float32)
        return static_risk

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------
    def _compute_building_risk(self, semantic_frame, road_bool):
        building_mask = np.isin(semantic_frame, list(self.LABEL_BUILDINGS)).astype(np.uint8)
        if np.count_nonzero(building_mask) == 0:
            return np.zeros((self.height, self.width), dtype=np.float32)

        distance = distance_transform_edt(building_mask == 0) * self.resolution
        threshold = self.decay_thresholds.get('building', 40.0)  # 更新为40m
        # 从0m-40m对应的风险从1.0衰减到0.3
        building_risk = self._gaussian_decay(distance, threshold, min_risk=0.3)
        building_value = max(1.0, self.hard_constraints.get('building', 1.0))
        building_risk[building_mask > 0] = building_value
        building_risk[road_bool] = 0.0
        return building_risk

    def _compute_other_static_obstacles(self, semantic_frame, road_bool):
        """统一处理其他静态障碍物（草丛植被Terrain等，排除树木和建筑物）"""
        static_risk = np.zeros((self.height, self.width), dtype=np.float32)
        
        # 排除已处理的类别：建筑物(3,4,5,20,28)
        processed_labels = {3, 4, 5, 20, 28}
        
        # 处理其他静态障碍物
        for label_id, obstacle_type in self.STATIC_OBSTACLES.items():
            if label_id in processed_labels:
                continue  # 跳过已处理的类别
            
            obstacle_mask = (semantic_frame == label_id).astype(np.uint8)
            if np.count_nonzero(obstacle_mask) == 0:
                continue
            
            # 使用统一的障碍物衰减阈值
            threshold = self.decay_thresholds.get('obstacle', 40.0)  # 更新为40m
            distance = distance_transform_edt(obstacle_mask == 0) * self.resolution
            # 从0m-40m对应的风险从1.0衰减到0.3
            risk = self._gaussian_decay(distance, threshold, min_risk=0.3)
            
            # 本体硬约束
            risk[obstacle_mask > 0] = 1.0
            
            # 确保不辐射到可行驶车道
            risk[road_bool] = 0.0
            
            static_risk = np.maximum(static_risk, risk)
            
            if np.count_nonzero(obstacle_mask) > 0:
                print(f"  [静态障碍物-{obstacle_type}] 处理 {np.sum(obstacle_mask)} 像素，衰减阈值{threshold}m")
        
        return static_risk

    def _compute_island_risk(self, traffic_islands):
        if traffic_islands is None or np.count_nonzero(traffic_islands) == 0:
            return np.zeros((self.height, self.width), dtype=np.float32), None

        # 确保安全岛内部被完整填充
        island_mask_uint8 = (traffic_islands > 0).astype(np.uint8) * 255
        
        # 如果掩码只有边界，使用fillPoly填充内部
        # 检测轮廓并填充
        contours, _ = cv2.findContours(island_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            # 创建填充掩码（填充内部）
            filled_mask = np.zeros_like(island_mask_uint8)
            cv2.fillPoly(filled_mask, contours, 255)
            island_mask = filled_mask.astype(bool)
        else:
            island_mask = island_mask_uint8.astype(bool)
        
        # 关键修复：安全岛内部全部填充为1.0高风险（硬约束）
        # 先创建风险场，内部全部设为1.0
        island_risk = np.zeros((self.height, self.width), dtype=np.float32)
        island_value = max(1.0, self.hard_constraints.get('island', 1.0))
        island_risk[island_mask] = island_value  # 内部全部填充为1.0
        
        # 只在安全岛外部使用距离衰减（内部已经是1.0，不需要衰减）
        # 计算外部距离变换
        distance = distance_transform_edt(~island_mask) * self.resolution
        threshold = self.decay_thresholds.get('traffic_island', 0.3)
        external_risk = self._gaussian_decay(distance, threshold)
        
        # 只在外部区域应用衰减风险（内部保持1.0）
        external_mask = ~island_mask
        island_risk[external_mask] = np.maximum(island_risk[external_mask], external_risk[external_mask])
        
        return island_risk, island_mask

    def _compute_sidewalk_risk(self, sidewalk_bool, sidewalk_inner, sidewalk_outer):
        if sidewalk_bool is None or np.count_nonzero(sidewalk_bool) == 0:
            return np.zeros((self.height, self.width), dtype=np.float32)

        threshold = self.decay_thresholds.get('sidewalk', 0.3)
        sidewalk_risk = np.zeros((self.height, self.width), dtype=np.float32)

        if sidewalk_inner is not None and np.count_nonzero(sidewalk_inner) > 0:
            risk_inner = self._edge_decay(sidewalk_inner, sidewalk_bool, threshold)
            sidewalk_risk = np.maximum(sidewalk_risk, risk_inner)

        if sidewalk_outer is not None and np.count_nonzero(sidewalk_outer) > 0:
            risk_outer = self._edge_decay(sidewalk_outer, sidewalk_bool, threshold)
            sidewalk_risk = np.maximum(sidewalk_risk, risk_outer)

        sidewalk_risk[~sidewalk_bool] = 0.0
        return sidewalk_risk

    def _edge_decay(self, edge_mask, target_area_bool, threshold):
        edge_bool = edge_mask.astype(bool)
        if np.count_nonzero(edge_bool) == 0:
            return np.zeros((self.height, self.width), dtype=np.float32)

        distance = distance_transform_edt(~edge_bool) * self.resolution
        risk = self._gaussian_decay(distance, threshold)
        risk[~target_area_bool] = 0.0
        return risk

    @staticmethod
    def _filter_components(mask, min_area):
        mask = (mask > 0).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(mask)
        if num_labels <= 1:
            return mask
        filtered = np.zeros_like(mask)
        for label in range(1, num_labels):
            area = np.sum(labels == label)
            if area >= min_area:
                filtered[labels == label] = 1
        return filtered

    @staticmethod
    def _gaussian_decay(distance, threshold, min_risk=0.0):
        """
        高斯衰减函数
        
        Args:
            distance: 距离数组
            threshold: 衰减阈值（米）
            min_risk: 最小风险值（在threshold处的风险值，默认0.0）
        
        Returns:
            risk: 风险值数组，从1.0衰减到min_risk
        """
        if threshold <= 0:
            return np.zeros_like(distance, dtype=np.float32)
        
        # 使用线性插值：从0m到threshold，风险从1.0衰减到min_risk
        # risk = 1.0 - (1.0 - min_risk) * (distance / threshold)
        # 但为了更平滑，使用改进的衰减函数
        # 使用指数衰减，但确保在threshold处为min_risk
        sigma = max(threshold / 2.0, 1e-3)
        # 基础高斯衰减：从1.0衰减到接近0
        gaussian_risk = np.exp(-0.5 * (distance / sigma) ** 2)
        # 线性插值：从1.0衰减到min_risk
        linear_risk = 1.0 - (1.0 - min_risk) * np.clip(distance / threshold, 0.0, 1.0)
        # 混合：使用高斯衰减的平滑特性，但确保在threshold处为min_risk
        # 在近距离使用高斯衰减，在远距离使用线性衰减
        blend_factor = np.clip(distance / (threshold * 0.5), 0.0, 1.0)  # 在threshold/2处开始混合
        risk = (1.0 - blend_factor) * gaussian_risk + blend_factor * linear_risk
        
        # 确保在threshold处为min_risk，超过threshold为0
        risk[distance > threshold] = 0.0
        risk[distance <= 0] = 1.0  # 距离为0时风险为1.0
        
        return risk.astype(np.float32)
