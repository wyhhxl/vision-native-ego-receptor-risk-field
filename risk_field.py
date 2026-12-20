import numpy as np
import math
import os
from scipy.ndimage import gaussian_filter
from config import BEV_CONFIG, RISK_CONFIG, STATIC_RISK_CONFIG, CAMERA_CONFIG, VISIBILITY_CONFIG, DEBUG_FUSION, DATA_SAVE_CONFIG
from coordinate_utils import CoordinateConverter


class RiskFieldModel:
    def __init__(self):
        self.bev_config = BEV_CONFIG
        self.risk_config = RISK_CONFIG
        self.static_config = STATIC_RISK_CONFIG
        self.camera_config = CAMERA_CONFIG
        self.frame_counter = 0

        # ActorRegistry (lazily initialised by the caller via set_actor_registry)
        self._actor_registry = None

        # Phase 4: Ego dimensions for elliptical boundary (half-length, half-width in metres)
        self._ego_half_length = 2.0
        self._ego_half_width = 1.0
        self._ego_mass = 1500.0
        # Category -> default mass (kg) for ξ_AM
        self._mass_by_category = {
            'pedestrian': 70.0,
            'bicycle': 100.0,
            'vehicle': 1500.0,
            'truck': 5000.0,
        }

        # 网格初始化
        self.x_range = np.linspace(-self.bev_config['range_x'], self.bev_config['range_x'], self.bev_config['width'])
        self.y_range = np.linspace(self.bev_config['range_y'], -self.bev_config['range_y'], self.bev_config['height'])
        self.X, self.Y = np.meshgrid(self.x_range, self.y_range)

        # FOV 视野掩码
        self.fov_mask = CoordinateConverter.get_camera_fov_mask(self.bev_config, self.camera_config)

    def set_actor_registry(self, registry):
        """Attach an ActorRegistry so the risk field can use OBB body masks."""
        self._actor_registry = registry

    def set_ego_dimensions(self, half_length_m, half_width_m, mass_kg=None):
        """Phase 4: Set ego vehicle half-length, half-width (m) and optional mass (kg) for elliptical d_e0 and ξ_AM."""
        self._ego_half_length = max(0.5, float(half_length_m))
        self._ego_half_width = max(0.3, float(half_width_m))
        if mass_kg is not None:
            self._ego_mass = max(100.0, float(mass_kg))

    # ------------------------------------------------------------------
    # 综合风险场
    # ------------------------------------------------------------------
    def calculate_risk_field(self, objects_data, static_risk=None, bev_semantic=None,
                             visibility_mask=None, ego_velocity=None):
        """计算综合风险场：动态场 + 静态场 (V21.5: Compact Defense 紧凑防御版)"""
        # 1. 视野遮挡过滤与权重计算
        filtered_objects = []
        body_objects = [] # 专门用于本体 1.0 渲染，绝对不衰减
        
        shield_factor = float(self.risk_config.get('shielding_factor_dynamic', 0.4))
        body_min_vis = float(self.risk_config.get('body_mask_min_vis', 0.05))

        if objects_data:
            id_to_obj = {obj['actor_id']: obj for obj in objects_data}
            for obj in objects_data:
                x_ego, y_ego, _ = obj['location']
                px, py = CoordinateConverter.ego_to_bev_indices_safe(x_ego, y_ego, self.bev_config)
                if obj.get('is_purged', False): continue
                
                vis_state = obj.get('visibility_state', 'none')
                use_ema = bool(VISIBILITY_CONFIG.get('use_ema_for_decision', False))
                vis_score = obj.get('visibility_ema', 1.0) if use_ema else obj.get('visibility_raw', 1.0)
                
                # V21.1: 风险真值“净化”
                if vis_state in ['hidden', 'none']: continue
                if obj.get('is_ghost', False): continue
                if vis_score < body_min_vis: continue

                # C. 物理遮挡链权重 (仅用于辐射场)
                v_shield = 1.0
                occ_id = obj.get('occluded_by_id')
                if occ_id is not None and occ_id in id_to_obj:
                    v_shield = shield_factor
                
                high = float(VISIBILITY_CONFIG.get('full_visible_threshold', 0.5))
                is_bike = ('bicycle' in obj.get('type_id', '') or obj.get('type') == 'bicycle')
                if is_bike: high = float(VISIBILITY_CONFIG.get('visible_threshold_bicycle', 0.25))

                v_weight = 1.0 if (vis_state == 'visible' or vis_score >= high) else max(0.0, vis_score / high)
                obj['visibility_weight'] = v_weight * v_shield
                
                # 记录有效对象
                if visibility_mask is None or (px is not None and visibility_mask[py, px]):
                    filtered_objects.append(obj)
                    body_objects.append(obj)
        
        # 2. 动态辐射风险场 (V21.3 同时返回动态软顶图以拉开层次)
        dynamic_risk, soft_cap_map = self._calculate_dynamic_risk_field_v213(filtered_objects, ego_velocity)

        # 3. 动态归一化
        d_raw = np.maximum(dynamic_risk, 0.0)
        c = max(float(self.risk_config.get('dynamic_saturation_c', 4.0)), 1e-6)
        dynamic_norm = d_raw / (d_raw + c)
        dynamic_norm = np.clip(dynamic_norm, 0.0, 1.0)
        
        # 3.1 应用动态辐射软顶 (实现层次化：被挡的车更“暗”)
        dynamic_norm = np.minimum(dynamic_norm, soft_cap_map)
        
        # 3.2 【核心红线】车辆本体强制锁定 1.0 (绝对主权，覆盖任何衰减)
        d_body = self._compute_dynamic_body_mask(body_objects)
        if d_body is not None:
            dynamic_norm = np.maximum(dynamic_norm, d_body)
            dynamic_norm = np.clip(dynamic_norm, 0.0, 1.0)

        # 4. 静态/动态融合

        # 4. 静态/动态融合（概率并集）
        #    静态场仅在 FOV 内生效，避免 FOV 外大片硬约束形成斑块污染
        risk_field = dynamic_norm.copy()
        if self.static_config.get('enable', True) and static_risk is not None:
            soft_cap = max(float(self.static_config.get('soft_cap', 0.65)), 1e-6)
            fov_float = self.fov_mask.astype(np.float32) if hasattr(self, 'fov_mask') else np.ones_like(static_risk, dtype=np.float32)
            static_in_fov = static_risk * fov_float
            s_hard = (static_in_fov >= 0.999)
            s_soft = np.clip(static_in_fov, 0.0, soft_cap)
            s_soft[s_hard] = 0.0
            r_soft = 1.0 - (1.0 - dynamic_norm) * (1.0 - s_soft)
            risk_field = np.maximum(s_hard.astype(np.float32), r_soft)
            risk_field = np.clip(risk_field, 0.0, 1.0)

        # 5. 截断 & 硬约束保持（仅 FOV 内静态硬约束写 1.0）
        risk_field = np.clip(risk_field, 0.0, 1.0)
        if self.static_config.get('enable', True) and static_risk is not None and hasattr(self, 'fov_mask'):
            static_in_fov = static_risk * self.fov_mask.astype(np.float32)
            risk_field[static_in_fov >= 0.999] = 1.0

        # 6. debug_fusion：融合热力图 + 道路轮廓（config.DEBUG_FUSION）
        if (
            DEBUG_FUSION.get('enable')
            and bev_semantic is not None
        ):
            n = max(1, int(DEBUG_FUSION.get('every_n_calls', 5)))
            if self.frame_counter % n == 0:
                from debug_utils import visualize_risk_fusion
                visualize_risk_fusion(risk_field, bev_semantic, f"{self.frame_counter:06d}")

        self.frame_counter += 1
        return risk_field

    # ------------------------------------------------------------------
    # 车辆本体 footprint (OBB)：中心 + 方向 + 长宽 → 统一算四点再绘制
    # ------------------------------------------------------------------
    def _compute_dynamic_body_mask(self, objects_data):
        """
        绘制动态物体的 OBB 掩码。
        V14: 只要可见，本体风险锁定为 1.0。
        """
        import cv2

        h, w = self.bev_config['height'], self.bev_config['width']
        if not objects_data:
            return None

        res = float(self.bev_config.get('resolution', 0.078))
        min_obb_px = 3

        mask = np.zeros((h, w), dtype=np.float32)
        for obj in objects_data:
            body_val = 1.0
            
            # 1. 优先使用注入的已对齐角点信息
            if 'bev_obb_corners' in obj:
                try:
                    corners_bev = obj['bev_obb_corners']
                    corners_bev = self._ensure_min_obb_px(corners_bev, min_obb_px)
                    pts_np = corners_bev.astype(np.int32)
                    if pts_np.shape[0] >= 3:
                        cv2.fillConvexPoly(mask, pts_np, float(body_val))
                    continue 
                except Exception:
                    pass

            # 2. 兜底逻辑：从 Registry 拉取（仅当注入信息缺失时触发）
            ego_x, ego_y, half_l, half_w, yaw_deg = None, None, None, None, None
            actor_id = obj.get('actor_id')
            if actor_id is not None and self._actor_registry is not None:
                entry = self._actor_registry.get(actor_id)
                if entry is not None:
                    ego_x = entry.ego_x
                    ego_y = entry.ego_y
                    half_l = entry.half_length
                    half_w = entry.half_width
                    yaw_deg = entry.yaw_ego

            if ego_x is None:
                try:
                    ego_x, ego_y, _ = obj['location']
                    size = obj.get('size', [4.0, 2.0, 1.5])
                    half_l = max(min_half_l, float(size[0]) * 0.5)
                    half_w = max(min_half_w, float(size[1]) * 0.5)
                    yaw_deg = float(obj.get('yaw', 0.0))
                except Exception:
                    continue

            try:
                corners_bev = self._body_obb_corners_bev(ego_x, ego_y, half_l, half_w, yaw_deg, self.bev_config)
                corners_bev = self._ensure_min_obb_px(corners_bev, min_obb_px)
                pts_np = corners_bev.astype(np.int32)
                if pts_np.shape[0] >= 3:
                    cv2.fillConvexPoly(mask, pts_np, 1.0)
            except Exception:
                continue

        return mask if np.any(mask) else None

    @staticmethod
    def _body_obb_corners_bev(ego_x, ego_y, half_l, half_w, yaw_deg, bev_config):
        """由中心(ego)、半长半宽、朝向(度) 算 OBB 四角，返回 (4,2) float BEV 像素坐标。"""
        yaw_rad = math.radians(yaw_deg)
        cos_a = math.cos(yaw_rad)
        sin_a = math.sin(yaw_rad)
        fwd_dx = half_l * cos_a
        fwd_dy = half_l * sin_a
        rgt_dx = half_w * sin_a
        rgt_dy = -half_w * cos_a
        corners_ego = [
            (ego_x + fwd_dx - rgt_dx, ego_y + fwd_dy - rgt_dy),
            (ego_x + fwd_dx + rgt_dx, ego_y + fwd_dy + rgt_dy),
            (ego_x - fwd_dx + rgt_dx, ego_y - fwd_dy + rgt_dy),
            (ego_x - fwd_dx - rgt_dx, ego_y - fwd_dy - rgt_dy),
        ]
        out = np.zeros((4, 2), dtype=np.float64)
        for i, (cx, cy) in enumerate(corners_ego):
            px, py = CoordinateConverter.ego_to_bev_indices(cx, cy, bev_config)
            out[i, 0], out[i, 1] = px, py
        return out

    @staticmethod
    def _ensure_min_obb_px(corners_bev, min_pixels):
        """保证 OBB 在像素平面上的 AABB 至少 min_pixels，保持朝向。"""
        if min_pixels <= 0:
            return corners_bev
        px_min, px_max = corners_bev[:, 0].min(), corners_bev[:, 0].max()
        py_min, py_max = corners_bev[:, 1].min(), corners_bev[:, 1].max()
        w = max(px_max - px_min, 1e-6)
        h = max(py_max - py_min, 1e-6)
        cx = (px_min + px_max) * 0.5
        cy = (py_min + py_max) * 0.5
        scale = max(min_pixels / w, min_pixels / h, 1.0)
        if scale <= 1.0:
            return corners_bev
        out = corners_bev.copy()
        out[:, 0] = cx + (out[:, 0] - cx) * scale
        out[:, 1] = cy + (out[:, 1] - cy) * scale
        return out

    # ------------------------------------------------------------------
    # Phase 4 helpers: elliptical d_e0, directional mask, ξ_RM, ξ_AM, occlusion
    # ------------------------------------------------------------------
    def _compute_elliptical_distance(self, obj_x_ego, obj_y_ego, obj_yaw_rad, half_l, half_w):
        """Elliptical distance d_e0: fuse ego + object dimensions, then scale axes to concentrate risk.
        Ego frame: self.Y = forward (ego_x), self.X = right (ego_y). Object at (obj_x_ego, obj_y_ego)."""
        d_fwd = self.Y - obj_x_ego
        d_right = self.X - obj_y_ego
        c, s = math.cos(obj_yaw_rad), math.sin(obj_yaw_rad)
        dx_local = d_fwd * c + d_right * s
        dy_local = -d_fwd * s + d_right * c
        scale = float(self.risk_config.get('ellipse_axis_scale', 1.0))
        scale = max(0.3, min(1.0, scale))
        a_raw = half_l + self._ego_half_length
        b_raw = half_w + self._ego_half_width
        a = max(1e-3, a_raw * scale)
        b = max(1e-3, b_raw * scale)
        d_e0 = np.sqrt((dx_local / a) ** 2 + (dy_local / b) ** 2)
        return d_e0

    def _directional_mask(self, obj_x_ego, obj_y_ego, shift_rad=0.0):
        """Radiation toward ego only: von-Mises style, 1 toward ego, ~0 away. Ego: Y=fwd, X=right."""
        to_ego_fwd = -obj_x_ego
        to_ego_right = -obj_y_ego
        norm = np.hypot(to_ego_fwd, to_ego_right)
        if norm < 1e-6:
            return np.ones_like(self.X)
        
        u_fwd = to_ego_fwd / norm
        u_right = to_ego_right / norm
        
        # V21: 应用形态偏移 (Gap Anisotropy)
        if abs(shift_rad) > 1e-4:
            c, s = math.cos(shift_rad), math.sin(shift_rad)
            u_fwd_new = u_fwd * c - u_right * s
            u_right_new = u_fwd * s + u_right * c
            u_fwd, u_right = u_fwd_new, u_right_new

        g_fwd = self.Y - obj_x_ego
        g_right = self.X - obj_y_ego
        gn = np.hypot(g_fwd, g_right)
        gn = np.where(gn < 1e-6, 1e-6, gn)
        cos_angle = (g_fwd * u_fwd + g_right * u_right) / gn
        k = self.risk_config.get('dir_concentration', 2.5)
        return np.exp(k * (np.clip(cos_angle, -1.0, 1.0) - 1.0))

    def _xi_rm(self, obj, ego_velocity):
        """Relative motion influence: high when approaching, ~0 when receding."""
        if ego_velocity is None:
            return 1.0
        p_rel = np.array(obj['location'][:2], dtype=np.float64)
        dist = np.linalg.norm(p_rel)
        if dist < 1e-3:
            return 1.0
        unit_to_ego = p_rel / dist
        v_rel = np.array(obj['velocity'][:2]) - np.array(ego_velocity[:2])
        v_close = -float(np.dot(v_rel, unit_to_ego))
        th = self.risk_config.get('receding_threshold', -0.2)
        if v_close <= th:
            return 0.0
        k_theta = self.risk_config.get('k_theta', 1.2)
        return min(10.0, math.exp(k_theta * max(0.0, v_close)))

    def _xi_am(self, obj, ego_velocity):
        """Absolute motion influence: k_m*(m0+ρ1*me)*(v0+ρ2*ve)^k_v + k_c."""
        cat = obj.get('type', 'vehicle')
        m0 = self._mass_by_category.get(cat, 1000.0)
        me = self._ego_mass
        v0 = float(obj.get('speed', 0.0))
        ve = np.linalg.norm(ego_velocity[:2]) if ego_velocity else 0.0
        rho_1 = self.risk_config.get('rho_1', 0.5)
        rho_2 = self.risk_config.get('rho_2', 0.3)
        k_m = self.risk_config.get('k_m', 0.05)
        k_v = self.risk_config.get('k_v', 0.3)
        k_c = self.risk_config.get('k_c', 0.5)
        term = (m0 + rho_1 * me) * ((v0 + rho_2 * ve) ** k_v)
        return k_m * term + k_c

    def _occlusion_weight(self, obj, shadows_with_dist):
        """
        V21.2: 径向屏蔽深度 (Radial Shielding Depth)
        计算自车与目标连线上经过的“物理屏蔽层数”。
        每经过一个靠近自车的 Risk=1 区域（障碍物），辐射场强度衰减 30%。
        使用方位角重叠率（Overlap Ratio）实现层级切换时的平滑过渡。
        """
        obj_start, obj_end = obj['angle_range']
        occ = 1.0
        attenuation_per_layer = float(self.risk_config.get('radial_attenuation_per_layer', 0.3))
        
        for (s_start, s_end, _) in shadows_with_dist:
            # 计算当前障碍物对目标的方位角覆盖范围
            overlap_start = max(obj_start, s_start)
            overlap_end = min(obj_end, s_end)
            
            if overlap_end > overlap_start:
                span = obj_end - obj_start
                if span > 1e-6:
                    overlap_ratio = (overlap_end - overlap_start) / span
                    # 核心公式：按覆盖比例进行指数级累积衰减
                    # 100% 覆盖则衰减 30%，50% 覆盖则平滑衰减 15%
                    occ *= (1.0 - attenuation_per_layer * overlap_ratio)
                    
        return max(0.01, occ)

    # ------------------------------------------------------------------
    # 动态风险场 (V21.3: 增加层级化软顶图返回)
    # ------------------------------------------------------------------
    def _calculate_dynamic_risk_field_v213(self, objects_data, ego_velocity=None):
        h, w = self.bev_config['height'], self.bev_config['width']
        risk_field = np.zeros((h, w), dtype=np.float32)
        # 初始化全局软顶图
        default_soft_cap = float(self.risk_config.get('dynamic_soft_cap', 0.85))
        soft_cap_map = np.full((h, w), default_soft_cap, dtype=np.float32)
        
        if not objects_data:
            return risk_field, soft_cap_map

        # A. 预处理：计算基本信息与深度排序
        valid_objects = []
        for obj in objects_data:
            x, y, _ = obj['location']
            dist = math.sqrt(x**2 + y**2)
            obj['dist_ego'] = dist
            angle = math.atan2(y, x)
            width_m = obj.get('size', [4.0, 2.0, 1.5])[1]
            angle_width = 2 * math.atan2(width_m / 2.0, max(0.5, dist))
            obj['angle_range'] = (angle - angle_width / 2.0, angle + angle_width / 2.0)
            valid_objects.append(obj)
        
        valid_objects.sort(key=lambda o: o['dist_ego'])

        p = self.risk_config.get('risk_p_norm', 2.0)
        shadows_with_dist = [] # 记录前方障碍物的方位角
        gamma = float(self.risk_config.get('distance_decay_gamma', 0.05))

        # B. 逐对象累加
        for obj in valid_objects:
            # V21.4: 精髓回归 —— 恢复相对运动判据，远离自车者不产生风险
            xi_rm = self._xi_rm(obj, ego_velocity)
            if xi_rm <= 0.0:
                shadows_with_dist.append((obj['angle_range'][0], obj['angle_range'][1], obj['dist_ego']))
                continue

            # 1. 计算径向屏蔽衰减 (RSD)
            occ_factor = self._occlusion_weight(obj, shadows_with_dist)
            
            # 2. 计算辐射分量贡献
            obj_risk = self._calculate_object_risk_contribution_phase4(obj, ego_velocity)
            
            # 3. 显式距离调制 (辐射强度随距离下降)
            dist_factor = 1.0 / (1.0 + gamma * obj['dist_ego'])
            
            # 4. 复合权重驱动强度
            v_weight = obj.get('visibility_weight', 1.0)
            obj_risk = obj_risk * dist_factor * v_weight * occ_factor * xi_rm
            
            # 5. 更新全局风险场
            risk_field = (risk_field**p + obj_risk**p)**(1.0 / p)
            
            # 6. 计算该对象的动态软顶 (用于拉开视觉层次)
            # 被挡住的车，其软顶也随之下降，确保颜色分层
            obj_soft_cap = default_soft_cap * occ_factor
            
            # V21.5: 精准软顶更新半径 (3米约为 20像素)
            x_ego, y_ego, _ = obj['location']
            px, py = CoordinateConverter.ego_to_bev_indices_safe(x_ego, y_ego, self.bev_config)
            if px is not None:
                r_px = 20 
                y1, y2 = max(0, py-r_px), min(h, py+r_px)
                x1, x2 = max(0, px-r_px), min(w, px+r_px)
                soft_cap_map[y1:y2, x1:x2] = np.minimum(soft_cap_map[y1:y2, x1:x2], obj_soft_cap)

            # 记录当前对象作为后续对象的遮挡物
            shadows_with_dist.append((obj['angle_range'][0], obj['angle_range'][1], obj['dist_ego']))

        # C. 平滑处理
        sigma = self.risk_config.get('gaussian_sigma', 1.0)
        if sigma > 0:
            risk_field = gaussian_filter(risk_field, sigma=sigma)
        
        risk_field[risk_field < self.risk_config.get('min_risk_threshold', 0.001)] = 0
        return risk_field, soft_cap_map

    def _calculate_dynamic_risk_field(self, objects_data, ego_velocity=None):
        # 兼容旧接口，内部转发至 V21.3
        res, _ = self._calculate_dynamic_risk_field_v213(objects_data, ego_velocity)
        return res

    def _calculate_object_risk_contribution_phase4(self, obj, ego_velocity=None):
        """Phase 4: Yukawa on elliptical d_e0 + directional mask + ξ_AM."""
        obj_x_ego, obj_y_ego, _ = obj['location']
        size = obj.get('size', [4.0, 2.0, 1.5])
        half_l = max(0.25, float(size[0]) * 0.5)
        half_w = max(0.15, float(size[1]) * 0.5)
        yaw_deg = float(obj.get('yaw', 0.0))
        yaw_rad = math.radians(yaw_deg)
        
        # V21: 遮挡缝隙形态偏移 (Gap Anisotropy)
        occ_id = obj.get('occluded_by_id')
        shift_angle = 0.0
        if occ_id is not None:
            # 找到遮挡物，向远离遮挡物中心的方向微调方向掩码，模拟缝隙溢出
            shift_angle = math.radians(float(self.risk_config.get('gap_anisotropy_deg', 8.0)))
            # 根据 y 坐标判断大致相对方位，简单向外侧偏移
            if obj_y_ego > 0: shift_angle = -shift_angle

        d_e0 = self._compute_elliptical_distance(obj_x_ego, obj_y_ego, yaw_rad, half_l, half_w)
        dir_mask = self._directional_mask(obj_x_ego, obj_y_ego, shift_rad=shift_angle)
        
        k_r = self.risk_config.get('k_r', 0.8)
        yukawa = np.exp(-k_r * np.maximum(d_e0, 0.0))
        xi_am = self._xi_am(obj, ego_velocity)
        return yukawa * dir_mask * xi_am

    # ------------------------------------------------------------------
    # 保存
    # ------------------------------------------------------------------
    def save_risk_matrix(self, risk_matrix, frame_count):
        frame_str = str(frame_count).zfill(6)
        filename = f"{frame_str}.{DATA_SAVE_CONFIG['risk_format']}"
        save_path = os.path.join(DATA_SAVE_CONFIG['base_dir'], 'data', filename)
        np.save(save_path, risk_matrix)
        return save_path
