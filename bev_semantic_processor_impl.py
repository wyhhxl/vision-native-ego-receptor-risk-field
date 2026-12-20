"""
Clean BEV semantic processor implementation (Phase 0).

This file is intentionally small and stable. `data_collector.py` should import from here.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import BEV_CONFIG, STATIC_RISK_CONFIG, VISIBILITY_CONFIG, BEV_FILTER_CONFIG
from coordinate_utils import CoordinateConverter
from static_risk_generator import StaticRiskGenerator

# ============================================================================
# [0] Semantic ID normalization (CARLA raw tags -> internal IDs)
# ============================================================================

CARLA_TO_INTERNAL_TAG: Dict[int, int] = {
    0: 0,   # Unlabeled
    7: 1,   # Road -> Roads
    8: 2,   # Sidewalk -> SideWalks
    1: 3,   # Building -> Building
    11: 4,  # Wall -> Wall
    2: 5,   # Fence -> Fence
    5: 6,   # Pole -> Pole
    18: 7,  # TrafficLight -> TrafficLight
    12: 8,  # TrafficSign -> TrafficSign
    3: 9,   # Vegetation (Fixed: CARLA raw 3 is often Vegetation/Other depending on version, here 9)
    22: 10, # Terrain
    13: 11, # Sky
    4: 12,  # Pedestrian
    10: 14, # Vehicles -> Car
    19: 20, # Static
    20: 21, # Dynamic
    3: 22,  # Other
    21: 23, # Water
    6: 24,  # RoadLine
    14: 25, # Ground
    15: 26, # Bridge
    16: 27, # RailTrack
    17: 28, # GuardRail
}

_CARLA_TO_INTERNAL_LUT: Optional[np.ndarray] = None


def _get_carla_to_internal_lut() -> np.ndarray:
    global _CARLA_TO_INTERNAL_LUT
    if _CARLA_TO_INTERNAL_LUT is None:
        lut = np.arange(256, dtype=np.uint8)
        for k, v in CARLA_TO_INTERNAL_TAG.items():
            lut[k] = np.uint8(v)
        _CARLA_TO_INTERNAL_LUT = lut
    return _CARLA_TO_INTERNAL_LUT


def normalize_bev_semantic_ids(semantic_frame: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    Normalize semantic IDs to the project's internal label set.
    """
    if semantic_frame is None:
        return None
    sf = semantic_frame.astype(np.uint8, copy=False)
    carla_score = int(np.sum(sf == 7) + np.sum(sf == 8) + np.sum(sf == 10) + np.sum(sf == 6))
    internal_score = int(np.sum(sf == 1) + np.sum(sf == 2) + np.sum(sf == 14) + np.sum(sf == 24))
    if carla_score > internal_score * 3 and int(np.sum(sf == 24)) < 100:
        return _get_carla_to_internal_lut()[sf]
    return sf.copy()


# ============================================================================
# [1] Common constants (internal IDs)
# ============================================================================

DYNAMIC_LABELS = {12, 13, 14, 15, 16, 17, 18, 19}
BLOCKING_LABELS = {3, 4, 5, 20}


# ============================================================================
# [2] Semantic utilities
# ============================================================================

class SemanticOperationUtils:
    @staticmethod
    def remove_labels(semantic_frame: np.ndarray, labels_to_remove: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, int]:
        result = semantic_frame.copy()
        removed_mask = np.zeros_like(result, dtype=bool)
        removed_pixels = 0
        for label in labels_to_remove:
            m = (result == label)
            cnt = int(np.sum(m))
            if cnt:
                result[m] = 0
                removed_mask[m] = True
                removed_pixels += cnt
        return result, removed_mask, removed_pixels

    @staticmethod
    def connected_components(mask_bool: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
        mask_u8 = (mask_bool.astype(np.uint8) * 255)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        return num, labels, stats


def _dominant_neighbor_label(
    semantic_frame: np.ndarray,
    region_mask: np.ndarray,
    forbidden_labels: Sequence[int],
    default_label: int,
) -> int:
    kernel = np.ones((5, 5), np.uint8)
    dil = cv2.dilate(region_mask.astype(np.uint8), kernel, iterations=2).astype(bool)
    ring = dil & (~region_mask)
    if not np.any(ring):
        return default_label
    vals = semantic_frame[ring].astype(np.int32)
    if vals.size == 0:
        return default_label
    forbidden = set(forbidden_labels) | {0}
    vals = vals[~np.isin(vals, list(forbidden))]
    if vals.size == 0:
        return default_label
    u, c = np.unique(vals, return_counts=True)
    return int(u[int(np.argmax(c))])


# ============================================================================
# [3] Lightweight semantic filters
# ============================================================================

class ObjectClarificationFilter:
    def __init__(self, config: Optional[dict] = None):
        cfg = config or BEV_FILTER_CONFIG.get("object_clarification", {})
        self.min_area_ratio = float(cfg.get("min_area_ratio", 0.05))
        self.roadline_min_area = int(cfg.get("roadline_min_area", 5))
        self._labels = {2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 28}

    def apply(self, semantic_frame: np.ndarray) -> np.ndarray:
        out = semantic_frame.copy()
        for label_id in self._labels:
            mask = semantic_frame == label_id
            if not np.any(mask):
                continue
            num, labels, stats = SemanticOperationUtils.connected_components(mask)
            if num <= 1:
                continue
            areas = stats[1:, cv2.CC_STAT_AREA]
            if areas.size == 0:
                continue
            mean_area = float(np.mean(areas))
            min_area = max(3, int(mean_area * self.min_area_ratio))
            for i in range(1, num):
                if int(stats[i, cv2.CC_STAT_AREA]) < min_area:
                    out[labels == i] = 0

        roadline_mask = semantic_frame == 24
        if np.any(roadline_mask):
            num, labels, stats = SemanticOperationUtils.connected_components(roadline_mask)
            if num > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                if areas.size:
                    mean_area = float(np.mean(areas))
                    min_area = max(self.roadline_min_area, int(mean_area * self.min_area_ratio))
                    for i in range(1, num):
                        if int(stats[i, cv2.CC_STAT_AREA]) < min_area:
                            out[labels == i] = 0

        return out


class BuildingHoleFillingFilter:
    def __init__(self, static_obstacle_labels: Optional[Sequence[int]] = None):
        self.labels = list(
            static_obstacle_labels
            or BEV_FILTER_CONFIG.get("building_fill", {}).get("static_obstacle_labels", [3, 4, 5, 20, 28])
        )

    def apply(self, semantic_frame: np.ndarray) -> np.ndarray:
        out = semantic_frame.copy()
        for label_id in self.labels:
            mask = (semantic_frame == label_id).astype(np.uint8) * 255
            if int(np.sum(mask)) == 0:
                continue
            contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            filled = np.zeros_like(mask)
            cv2.fillPoly(filled, contours, 255)
            out[(filled > 0) & (out != label_id)] = label_id
        return out


class SemanticFilterPipeline:
    def __init__(self):
        self.filters = [
            ObjectClarificationFilter(config=BEV_FILTER_CONFIG.get("object_clarification")),
            BuildingHoleFillingFilter(static_obstacle_labels=BEV_FILTER_CONFIG.get("building_fill", {}).get("static_obstacle_labels")),
        ]

    def apply(self, semantic_frame: np.ndarray) -> np.ndarray:
        out = semantic_frame
        for f in self.filters:
            out = f.apply(out)
        return out


# ============================================================================
# [4] Static risk pipeline
# ============================================================================

class RoadMaskGenerator:
    def __init__(self, semantic_labels: Dict[str, int], config: Optional[dict] = None):
        self.semantic_labels = semantic_labels
        cfg = config or BEV_FILTER_CONFIG.get("road_processing", {})
        self.min_area_ratio = float(cfg.get("min_area_ratio", 0.01))

    def generate(self, semantic_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        road_id = int(self.semantic_labels.get("Roads", 1))
        sidewalk_id = int(self.semantic_labels.get("SideWalks", 2))
        road_core = (semantic_frame == road_id).astype(np.uint8) * 255
        sidewalk = (semantic_frame == sidewalk_id).astype(np.uint8) * 255
        sidewalk_filled = self._fill_holes(sidewalk)
        road_filtered = self._keep_large_components(road_core)
        sidewalk_filtered = self._keep_large_components(sidewalk_filled)
        return road_core, sidewalk, road_filtered, sidewalk_filtered

    def _fill_holes(self, mask_u8: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        filled = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.zeros_like(mask_u8)
        if contours:
            cv2.drawContours(out, contours, -1, 255, thickness=cv2.FILLED)
        return out

    def _keep_large_components(self, mask_u8: np.ndarray) -> np.ndarray:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        if num <= 1:
            return mask_u8
        areas = stats[1:, cv2.CC_STAT_AREA]
        if areas.size == 0:
            return mask_u8
        max_area = float(np.max(areas))
        min_area = max_area * self.min_area_ratio
        out = np.zeros_like(mask_u8)
        for i in range(1, num):
            if float(stats[i, cv2.CC_STAT_AREA]) >= min_area:
                out[labels == i] = 255
        return out


class BoundaryExtractor:
    def __init__(self, config: Optional[dict] = None):
        cfg = config or BEV_FILTER_CONFIG.get("boundary_extraction", {})
        self.boundary_width = int(cfg.get("boundary_width", 4))

    def extract(self, road_mask_u8: np.ndarray, sidewalk_mask_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        k3 = np.ones((3, 3), np.uint8)
        road_boundary = cv2.subtract(cv2.dilate(road_mask_u8, k3, iterations=1), road_mask_u8)
        sidewalk_outer = cv2.subtract(cv2.dilate(sidewalk_mask_u8, k3, iterations=1), sidewalk_mask_u8)
        sidewalk_inner = cv2.bitwise_and(cv2.dilate(sidewalk_mask_u8, k3, iterations=1), road_mask_u8)
        if self.boundary_width > 2:
            kw = np.ones((self.boundary_width, self.boundary_width), np.uint8)
            kthin = np.ones((2, 2), np.uint8)
            road_boundary = cv2.erode(cv2.dilate(road_boundary, kw, iterations=1), kthin, iterations=1)
            sidewalk_outer = cv2.erode(cv2.dilate(sidewalk_outer, kw, iterations=1), kthin, iterations=1)
            sidewalk_inner = cv2.bitwise_and(cv2.dilate(sidewalk_inner, kw, iterations=1), road_mask_u8)
        return road_boundary, sidewalk_outer, sidewalk_inner


class TrafficIslandDetector:
    def __init__(self, config: Optional[dict] = None):
        cfg = config or BEV_FILTER_CONFIG.get("traffic_island", {})
        self.min_area = int(cfg.get("min_area", 100))
        self.max_area = int(cfg.get("max_area", 10000))
        self.min_aspect_ratio = float(cfg.get("min_aspect_ratio", 1.5))
        self.min_circularity = float(cfg.get("min_circularity", 0.5))
        self.min_surrounded_ratio = float(cfg.get("min_surrounded_ratio", 0.7))

    def detect(self, road_mask_u8: np.ndarray, semantic_frame: np.ndarray) -> np.ndarray:
        contours, hierarchy = cv2.findContours(road_mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None or len(contours) == 0:
            return np.zeros_like(road_mask_u8)
        hole_contours = [contours[i] for i, h in enumerate(hierarchy[0]) if h[3] >= 0]
        if not hole_contours:
            return np.zeros_like(road_mask_u8)

        valid: List[np.ndarray] = []
        for contour in hole_contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area or area > self.max_area:
                continue
            rect = cv2.minAreaRect(contour)
            w, h = rect[1]
            if w <= 0 or h <= 0:
                continue
            aspect = max(w, h) / max(min(w, h), 1e-6)
            peri = float(cv2.arcLength(contour, True))
            circ = 4.0 * np.pi * area / max(peri * peri, 1e-6)
            if not (aspect >= self.min_aspect_ratio or circ >= self.min_circularity):
                continue

            hole_mask = np.zeros_like(road_mask_u8)
            cv2.drawContours(hole_mask, [contour], -1, 255, thickness=cv2.FILLED)
            hole_vals = semantic_frame[hole_mask > 0]
            if hole_vals.size == 0:
                continue

            exclude = {0} | set(DYNAMIC_LABELS)
            exclude_ratio = float(np.mean(np.isin(hole_vals, list(exclude))))
            if exclude_ratio > 0.3 and area > 500:
                continue

            ring = cv2.subtract(cv2.dilate(hole_mask, np.ones((5, 5), np.uint8), iterations=1), hole_mask) > 0
            surrounded = float(np.sum(ring & (road_mask_u8 > 0)) / max(np.sum(ring), 1))
            if surrounded < self.min_surrounded_ratio:
                continue

            valid.append(contour)

        out = np.zeros_like(road_mask_u8)
        if valid:
            cv2.drawContours(out, valid, -1, 255, thickness=cv2.FILLED)
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
            out = cv2.GaussianBlur(out, (5, 5), 1.0)
            _, out = cv2.threshold(out, 127, 255, cv2.THRESH_BINARY)
        return out


class StaticRiskProcessor:
    def __init__(self, bev_config: dict, static_config: dict, semantic_labels: Dict[str, int], ego_vehicle: Optional[object] = None):
        self.bev_config = bev_config
        self.static_config = static_config
        self.semantic_labels = semantic_labels
        self.ego_vehicle = ego_vehicle
        self.generator = StaticRiskGenerator(bev_config, static_config)
        self.pipeline = SemanticFilterPipeline()
        self.mask_generator = RoadMaskGenerator(semantic_labels=semantic_labels, config=BEV_FILTER_CONFIG.get("road_processing"))
        self.island_detector = TrafficIslandDetector(config=BEV_FILTER_CONFIG.get("traffic_island"))
        self.boundary_extractor = BoundaryExtractor(config=BEV_FILTER_CONFIG.get("boundary_extraction"))
        self._bev_depth_cos_theta: Optional[np.ndarray] = None
        self._island_memory_mask: Optional[np.ndarray] = None  # 交通岛记忆掩码
        self._island_memory_counter: int = 0  # 滞后计数器
        self._static_persistence_score: Optional[np.ndarray] = None  # V21.7: 静态语义持久化得分图
        self._road_gap_persistence_score: Optional[np.ndarray] = None # V21.8: 道路缺口持久化得分图

    def _get_bev_depth_cos_theta(self, h: int, w: int) -> np.ndarray:
        if self._bev_depth_cos_theta is not None and self._bev_depth_cos_theta.shape == (h, w):
            return self._bev_depth_cos_theta
        try:
            camera_height = float(self.static_config.get("bev_camera_height_m", 200.0))
            range_x = float(self.bev_config.get("range_x", 20.0))
            range_y = float(self.bev_config.get("range_y", 20.0))
            fov_x = 2.0 * np.arctan(max(range_x, 1e-3) / max(camera_height, 1e-3))
            fov_y = 2.0 * np.arctan(max(range_y, 1e-3) / max(camera_height, 1e-3))
            fx = (w / 2.0) / np.tan(fov_x / 2.0)
            fy = (h / 2.0) / np.tan(fov_y / 2.0)
            cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
            uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            x, y = (uu - cx) / max(fx, 1e-6), (vv - cy) / max(fy, 1e-6)
            self._bev_depth_cos_theta = (1.0 / np.sqrt(1.0 + x * x + y * y)).astype(np.float32)
        except:
            self._bev_depth_cos_theta = np.ones((h, w), dtype=np.float32)
        return self._bev_depth_cos_theta

    def _clean_semantic_on_drivable(self, semantic_frame: np.ndarray, depth_frame: Optional[np.ndarray], frame_id: Optional[str]) -> np.ndarray:
        h, w = semantic_frame.shape
        road_id, sidewalk_id = int(self.semantic_labels.get("Roads", 1)), int(self.semantic_labels.get("SideWalks", 2))
        road_seed, sidewalk_seed = (semantic_frame == road_id), (semantic_frame == sidewalk_id)
        rk = max(1, min(25, int(self.static_config.get("road_prior_dilate_kernel", 7))))
        sk = max(1, min(25, int(self.static_config.get("sidewalk_prior_dilate_kernel", 7))))
        rk, sk = rk + (1 if rk%2==0 else 0), sk + (1 if sk%2==0 else 0)
        road_prior = (cv2.dilate(road_seed.astype(np.uint8), np.ones((rk,rk),np.uint8), iterations=1) > 0)
        sidewalk_prior = (cv2.dilate(sidewalk_seed.astype(np.uint8), np.ones((sk,sk),np.uint8), iterations=1) > 0)
        fixed_to_road, fixed_to_sidewalk = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)

        if depth_frame is not None:
            try:
                # 显式空值检查与高度计算
                theta = self._get_bev_depth_cos_theta(h, w)
                vertical_depth = (depth_frame.astype(np.float32) * theta).astype(np.float32)
                k = max(1, min(15, int(self.static_config.get("height_filter_kernel", 5))))
                k = k + (1 if k%2==0 else 0)
                vertical_depth_min = cv2.erode(vertical_depth, np.ones((k,k),np.uint8), iterations=1) if k > 1 else vertical_depth
                pixel_height = float(self.static_config.get("bev_camera_height_m", 200.0)) - vertical_depth_min
                is_overhead = pixel_height > float(self.static_config.get("height_filter_threshold", 2.5))
                # V17: 补全高度门控 ID 名单 (包含 Pole, TrafficLight, TrafficSign)
                height_gated = {3, 4, 5, 6, 7, 8, 9, 10, 20, 26, 28}
                fixed_to_road = road_prior & is_overhead & np.isin(semantic_frame, list(height_gated))
                fixed_to_sidewalk = sidewalk_prior & (~road_prior) & is_overhead & np.isin(semantic_frame, list(height_gated))
                dk = max(1, min(9, int(self.static_config.get("height_filter_dilate_kernel", 3))))
                if dk > 1:
                    dkk = np.ones((dk + (1 if dk%2==0 else 0), dk + (1 if dk%2==0 else 0)), np.uint8)
                    fixed_to_road = (cv2.dilate(fixed_to_road.astype(np.uint8), dkk, iterations=1) > 0) & road_prior
                    fixed_to_sidewalk = (cv2.dilate(fixed_to_sidewalk.astype(np.uint8), dkk, iterations=1) > 0) & sidewalk_prior
            except Exception as e:
                print(f"[StaticRisk] Height cleaning failed: {e}")
        
        semantic_clean = semantic_frame.copy()
        semantic_clean[fixed_to_road] = road_id
        semantic_clean[fixed_to_sidewalk] = sidewalk_id
        return semantic_clean

    def _filter_small_aerial_objects(self, semantic_frame: np.ndarray) -> np.ndarray:
        road_id = int(self.semantic_labels.get("Roads", 1))
        min_area, aerial_labels = int(self.static_config.get("aerial_min_area_px", 15)), (6, 7, 8)
        road_prior = cv2.dilate(((semantic_frame==road_id)|(semantic_frame==int(self.semantic_labels.get("SideWalks",2)))).astype(np.uint8), np.ones((5,5),np.uint8), iterations=1).astype(bool)
        out = semantic_frame.copy()
        for lid in aerial_labels:
            mask = (semantic_frame == lid) & road_prior
            if not np.any(mask): continue
            num, labels, stats = SemanticOperationUtils.connected_components(mask)
            for i in range(1, num):
                if int(stats[i, cv2.CC_STAT_AREA]) < min_area: out[labels == i] = road_id
        return out

    def update_persistence_and_get_mask(self, semantic_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        V21.7/V21.8: 更新静态语义和道路缺口持久化得分。
        返回 (protected_static_mask, protected_gap_mask)
        """
        h, w = semantic_frame.shape
        if self._static_persistence_score is None or self._static_persistence_score.shape != (h, w):
            self._static_persistence_score = np.zeros((h, w), dtype=np.int32)
        if self._road_gap_persistence_score is None or self._road_gap_persistence_score.shape != (h, w):
            self._road_gap_persistence_score = np.zeros((h, w), dtype=np.int32)

        # 1. 静态物持久化 (非 Road, 非 Unlabeled, 非 Dynamic)
        dynamic_ids = {12, 13, 14, 15, 16, 17, 18, 19}
        is_road = (semantic_frame == 1)
        is_unlabeled = (semantic_frame == 0)
        is_dynamic = np.isin(semantic_frame, list(dynamic_ids))
        
        # V21.9 逻辑重构：
        # - 显性静态物：加分
        # - 明确路面：减分
        # - 动态物/空值：冻结 (保持不变)，防止车辆停靠抹除记忆
        static_candidate = (~is_road) & (~is_unlabeled) & (~is_dynamic)
        max_s = int(self.static_config.get('static_persistence_max', 5))
        self._static_persistence_score[static_candidate] += 1
        self._static_persistence_score[is_road] -= 1
        # is_dynamic 和 is_unlabeled 区域不操作，得分保持上一帧状态
        self._static_persistence_score = np.clip(self._static_persistence_score, 0, max_s)
        
        # 2. 道路缺口持久化
        gap_candidate = (~is_road) & (~is_dynamic) & (~is_unlabeled)
        max_g = int(self.static_config.get('static_road_gap_persistence_max', 5))
        self._road_gap_persistence_score[gap_candidate] += 1
        self._road_gap_persistence_score[is_road] -= 1
        self._road_gap_persistence_score = np.clip(self._road_gap_persistence_score, 0, max_g)

        # 提取掩码
        s_thresh = int(self.static_config.get('static_persistence_threshold', 3))
        g_thresh = int(self.static_config.get('static_road_gap_persistence_threshold', 2))
        
        protected_static = (self._static_persistence_score >= s_thresh)
        protected_gap = (self._road_gap_persistence_score >= g_thresh)
        
        return protected_static, protected_gap

    def process(self, semantic_frame_static: np.ndarray, depth_frame: Optional[np.ndarray] = None, 
                dynamic_objects_mask: Optional[np.ndarray] = None, frame_id: Optional[str] = None, 
                physical_snapshot: List = None, protected_mask: np.ndarray = None,
                protected_gap_mask: np.ndarray = None) -> np.ndarray:
        if semantic_frame_static is None: return np.zeros((self.bev_config["height"], self.bev_config["width"]), dtype=np.float32)
        
        roadline_id, road_id = int(self.semantic_labels.get("RoadLine", 24)), int(self.semantic_labels.get("Roads", 1))
        semantic_frame = semantic_frame_static.copy()
        semantic_frame[semantic_frame == roadline_id] = road_id
        
        try: semantic_frame = self._clean_semantic_on_drivable(semantic_frame, depth_frame, frame_id)
        except: pass
        semantic_frame = self._filter_small_aerial_objects(semantic_frame)
        semantic_frame = self.pipeline.apply(semantic_frame)
        
        # V15: 受卫的物理强刷 (在形态学处理后进行，确保边缘洁净)
        if physical_snapshot and VISIBILITY_CONFIG.get('physics_aided_cleaning', True):
            for state in physical_snapshot:
                if state.bev_obb_corners is not None:
                    pts = state.bev_obb_corners.astype(np.int32)
                    if pts.shape[0] >= 3:
                        # V21.8: 增加持久化一票否决权 (不再使用位移补偿的锚点)
                        if protected_gap_mask is not None:
                            obb_mask = np.zeros_like(semantic_frame, dtype=np.uint8)
                            cv2.fillConvexPoly(obb_mask, pts, 1)
                            
                            # 仅依靠纯局部（无位移补偿）的持久化分值进行保护
                            final_prot = (protected_gap_mask > 0)
                            
                            overwrite_mask = (obb_mask > 0) & (~final_prot)
                            semantic_frame[overwrite_mask] = road_id
                            
                            # 否决区域刷 0，确保路面空洞
                            veto_mask = (obb_mask > 0) & final_prot
                            semantic_frame[veto_mask] = 0
                        else:
                            cv2.fillConvexPoly(semantic_frame, pts, road_id)

        _, _, road_f, side_f = self.mask_generator.generate(semantic_frame)
        islands = self.island_detector.detect(road_f, semantic_frame)
        detected_island_px = int(np.count_nonzero(islands)) if islands is not None else 0
        
        # [Hysteresis] 交通岛滞后逻辑 (保留作为双重保险)
        max_h_frames = int(self.static_config.get('static_hysteresis_frames', 2))
        island_detected = (islands is not None and np.any(islands > 0))
        # ... (后续逻辑保持不变)
        
        if island_detected:
            # 当前帧检测到：更新记忆，重置计数器
            self._island_memory_mask = (islands > 0).astype(np.uint8) * 255
            self._island_memory_counter = max_h_frames
        elif self._island_memory_counter > 0 and self._island_memory_mask is not None:
            # 当前帧未检测到但处于滞后保护期：使用记忆掩码，减少计数器
            islands = self._island_memory_mask
            self._island_memory_counter -= 1
        else:
            # 超过保护期：彻底清空
            self._island_memory_mask = None
            self._island_memory_counter = 0

        r_b, s_o, s_i = self.boundary_extractor.extract(road_f, side_f)
        
        # [Debug] 静态环境像素统计
        if frame_id is not None:
            road_px = np.count_nonzero(road_f)
            side_px = np.count_nonzero(side_f)
            island_px = np.count_nonzero(islands) if islands is not None else 0
            overlap_road_island_px = np.count_nonzero((road_f > 0) & (islands > 0)) if islands is not None else 0
            prot_static_px = np.count_nonzero(protected_mask) if protected_mask is not None else 0
            prot_gap_px = np.count_nonzero(protected_gap_mask) if protected_gap_mask is not None else 0
            h_status = f" (Hysteresis Active: {self._island_memory_counter})" if not island_detected and self._island_memory_counter > 0 else ""
            print(
                f"[StaticRisk-Debug] Frame:{frame_id} | Road:{road_px} | Sidewalk:{side_px} "
                f"| IslandDetected:{detected_island_px} | IslandUsed:{island_px} "
                f"| IslandRoadOverlap:{overlap_road_island_px} | ProtectedStatic:{prot_static_px} | ProtectedGap:{prot_gap_px}{h_status}"
            )

        static_risk = self.generator.compute(
            semantic_frame=semantic_frame, 
            road_mask=road_f, 
            sidewalk_mask=side_f, 
            road_boundary=r_b, 
            sidewalk_inner=s_i, 
            sidewalk_outer=s_o, 
            traffic_islands=islands, 
            dynamic_objects_mask=dynamic_objects_mask, 
            depth_frame=depth_frame
        )
        
        return static_risk


# ============================================================================
# [5] Dynamic object detector
# ============================================================================

class DynamicObjectDetector:
    def __init__(self, carla_world, ego_vehicle, bev_config: dict):
        self.carla_world = carla_world
        self.ego_vehicle = ego_vehicle
        self.bev_config = bev_config
        self.dynamic_labels = set(DYNAMIC_LABELS)
        self.blocking_labels = set(BLOCKING_LABELS)

    def remove_dynamic_objects(self, semantic_frame: np.ndarray, physical_snapshot: List = None, protected_mask: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        移除动态对象。
        V14: 物理辅助语义清理。使用 ActorRegistry 提供的物理 OBB 强行抹除。
        V21.7: 引入 protected_mask，防止误刷持久化的静态物。
        """
        # 1. 基础语义移除
        cleaned, removed_mask, removed_pixels = SemanticOperationUtils.remove_labels(semantic_frame, self.dynamic_labels)
        
        # 2. V14: 物理 OBB 强刷 (根除幽灵残留)
        if physical_snapshot and VISIBILITY_CONFIG.get('physics_aided_cleaning', True):
            for state in physical_snapshot:
                if state.bev_obb_corners is not None:
                    pts = state.bev_obb_corners.astype(np.int32)
                    if pts.shape[0] >= 3:
                        # V21.7: 仅在非保护区域刷 Road
                        if protected_mask is not None:
                            obb_mask = np.zeros_like(cleaned, dtype=np.uint8)
                            cv2.fillConvexPoly(obb_mask, pts, 1)
                            # V21.9: 如果是受保护区域，拒绝刷成 Road(1)，强制设为 Unlabeled(0)
                            # 这样可以迫使下游检测器看到“路面坑洞”，从而维持安全岛的存在
                            overwrite_mask = (obb_mask > 0) & (~protected_mask)
                            cleaned[overwrite_mask] = 1
                            
                            veto_mask = (obb_mask > 0) & protected_mask
                            cleaned[veto_mask] = 0 # 强行留白，拒绝填平
                            removed_mask[obb_mask > 0] = True
                        else:
                            cv2.fillConvexPoly(cleaned, pts, 1) # 1 为 Road
                            cv2.fillConvexPoly(removed_mask.astype(np.uint8), pts, 1)
                        removed_pixels += 1
            removed_mask = removed_mask.astype(bool)

        if removed_pixels == 0:
            return cleaned, removed_mask

        # 3. 连通域填充 (原有逻辑恢复)
        num, labels, _ = SemanticOperationUtils.connected_components(removed_mask)
        for i in range(1, num):
            region = labels == i
            cleaned[region] = np.uint8(_dominant_neighbor_label(semantic_frame, region, list(self.dynamic_labels), 1))
        
        return cleaned, removed_mask

    def detect(self, semantic_frame: np.ndarray) -> List[dict]:
        ego_tf = self.ego_vehicle.get_transform()
        max_dist = float(VISIBILITY_CONFIG.get("max_distance", 60.0))
        actors = self.carla_world.world.get_actors().filter("vehicle.*")
        actors.extend(self.carla_world.world.get_actors().filter("walker.pedestrian.*"))
        visible: List[dict] = []
        for actor in actors:
            if actor.id == self.ego_vehicle.id: continue
            try:
                ax, ay, _ = CoordinateConverter.world_to_ego(actor.get_transform().location, ego_tf)
                if np.hypot(ax, ay) > max_dist: continue
                vis = self._raycast_visibility(actor, ego_tf, semantic_frame)
                if vis.get("visible", False): visible.append({"actor": actor, "type": "vehicle" if "vehicle" in actor.type_id else "pedestrian", "visibility": vis})
            except: continue
        return visible

    def _raycast_visibility(self, actor, ego_tf, semantic_frame: np.ndarray) -> dict:
        try:
            tx, ty, _ = CoordinateConverter.world_to_ego(actor.get_transform().location, ego_tf)
            epx, epy = CoordinateConverter.ego_to_bev_indices(0.0, 0.0, self.bev_config)
            tpx, tpy = CoordinateConverter.ego_to_bev_indices(tx, ty, self.bev_config)
            if not (0 <= tpx < self.bev_config["width"] and 0 <= tpy < self.bev_config["height"]): return {"visible": False, "reason": "out_of_bev"}
            pixels = self._bresenham_line(int(epx), int(epy), int(tpx), int(tpy))
            th, interval, b = int(VISIBILITY_CONFIG.get("raycast_blocking_threshold", 5)), int(VISIBILITY_CONFIG.get("raycast_sample_interval", 2)), 0
            for i in range(1, len(pixels)-1):
                if i % interval == 0 and int(semantic_frame[pixels[i][1], pixels[i][0]]) in self.blocking_labels:
                    b += 1
                    if b >= th: return {"visible": False, "reason": "blocked", "blocking_count": b}
            return {"visible": True, "reason": "clear", "blocking_count": b}
        except: return {"visible": False}

    def _check_actor_visibility_raycast(self, state, semantic_frame: np.ndarray) -> float:
        try:
            epx, epy = CoordinateConverter.ego_to_bev_indices(0.0, 0.0, self.bev_config)
            tpx, tpy = CoordinateConverter.ego_to_bev_indices(state.ego_x, state.ego_y, self.bev_config)
            if not (0 <= tpx < self.bev_config["width"] and 0 <= tpy < self.bev_config["height"]): return 0.0
            pixels = self._bresenham_line(int(epx), int(epy), int(tpx), int(tpy))
            th, b = int(VISIBILITY_CONFIG.get("raycast_blocking_threshold", 5)), 0
            for i in range(1, len(pixels)-2):
                if int(semantic_frame[pixels[i][1], pixels[i][0]]) in self.blocking_labels:
                    b += 1
                    if b >= th: return 0.0
            return 1.0
        except: return 0.0

    @staticmethod
    def _bresenham_line(x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
        dx, dy = abs(x1-x0), abs(y1-y0)
        sx, sy = (1 if x0<x1 else -1), (1 if y0<y1 else -1)
        err, x, y = dx-dy, x0, y0
        pixels = []
        while True:
            pixels.append((x, y))
            if x==x1 and y==y1: break
            e2 = 2*err
            if e2 > -dy: err-=dy; x+=sx
            if e2 < dx: err+=dx; y+=sy
        return pixels


class BEVSemanticProcessor:
    def __init__(self, carla_world, ego_vehicle):
        self.carla_world, self.ego_vehicle, self.bev_config, self.static_config = carla_world, ego_vehicle, BEV_CONFIG, STATIC_RISK_CONFIG
        self.SEMANTIC_LABELS = {"Unlabeled":0,"Roads":1,"SideWalks":2,"Building":3,"Wall":4,"Fence":5,"Pole":6,"TrafficLight":7,"TrafficSign":8,"Vegetation":9,"Terrain":10,"Sky":11,"Pedestrian":12,"Rider":13,"Car":14,"Truck":15,"Bus":16,"Train":17,"Motorcycle":18,"Bicycle":19,"Static":20,"Dynamic":21,"Other":22,"Water":23,"RoadLine":24,"Ground":25,"Bridge":26,"RailTrack":27,"GuardRail":28}
        self.static_processor = StaticRiskProcessor(self.bev_config, self.static_config, self.SEMANTIC_LABELS, ego_vehicle=self.ego_vehicle)
        self.dynamic_detector = DynamicObjectDetector(self.carla_world, self.ego_vehicle, self.bev_config)

    def process_frame(self, physical_snapshot: List = None):
        if hasattr(self.carla_world, "get_bev_semantic_depth_pair"):
            s_raw, d_raw, fid = self.carla_world.get_bev_semantic_depth_pair()
            if s_raw is None: return [], None, None
            semantic_raw, depth_frame, frame_id = normalize_bev_semantic_ids(s_raw), d_raw, str(fid).zfill(6)
        else:
            semantic_raw = normalize_bev_semantic_ids(getattr(self.carla_world, "bev_semantic", None))
            depth_frame, frame_id = getattr(self.carla_world, "bev_depth", None), None
        if semantic_raw is None: return [], None, None

        # V21.7/V21.8: 提取静态持久化与道路缺口保护掩码
        protected_static, protected_gap = self.static_processor.update_persistence_and_get_mask(semantic_raw)

        dynamic_objects = self.dynamic_detector.detect(semantic_raw)
        # 传递 protected_gap 给移除逻辑，防止 OBB 填平原本稳定的道路缺口
        s_static, d_mask = self.dynamic_detector.remove_dynamic_objects(semantic_raw, physical_snapshot, protected_mask=protected_gap)
        static_risk = self.static_processor.process(s_static, depth_frame=depth_frame, dynamic_objects_mask=d_mask, frame_id=frame_id, physical_snapshot=physical_snapshot, protected_mask=protected_static, protected_gap_mask=protected_gap)
        return dynamic_objects, static_risk, None
