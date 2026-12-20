"""
BEV semantic processor (clean Phase 0 version).

Public contract used by `data_collector.py`:
- class `BEVSemanticProcessor`
- method `process_frame()` -> (visible_objects_info, static_risk, visibility_mask)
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
    9: 9,   # Vegetation
    22: 10, # Terrain
    13: 11, # Sky
    4: 12,  # Pedestrian
    10: 14, # Vehicles -> Car (internal uses Car for all vehicles)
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
    If the input looks like CARLA raw tags (Road=7, Sidewalk=8, Vehicles=10, RoadLine=6),
    remap; otherwise assume already internal.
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
        removed = 0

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
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < min_area:
                    out[labels == i] = 0
                    removed += area

        # RoadLine small noise cleanup
        roadline_mask = semantic_frame == 24
        if np.any(roadline_mask):
            num, labels, stats = SemanticOperationUtils.connected_components(roadline_mask)
            if num > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                if areas.size:
                    mean_area = float(np.mean(areas))
                    min_area = max(self.roadline_min_area, int(mean_area * self.min_area_ratio))
                    for i in range(1, num):
                        area = int(stats[i, cv2.CC_STAT_AREA])
                        if area < min_area:
                            out[labels == i] = 0
                            removed += area

        if removed:
            print(f"  [ObjectClarificationFilter] removed_noise_px={removed}")
        return out


class BuildingHoleFillingFilter:
    def __init__(self, static_obstacle_labels: Optional[Sequence[int]] = None):
        self.labels = list(
            static_obstacle_labels
            or BEV_FILTER_CONFIG.get("building_fill", {}).get("static_obstacle_labels", [3, 4, 5, 20, 28])
        )

    def apply(self, semantic_frame: np.ndarray) -> np.ndarray:
        out = semantic_frame.copy()
        filled_count = 0
        for label_id in self.labels:
            mask = (semantic_frame == label_id).astype(np.uint8) * 255
            if int(np.sum(mask)) == 0:
                continue
            contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            filled = np.zeros_like(mask)
            cv2.fillPoly(filled, contours, 255)
            diff = int(np.sum((filled > 0) & (mask == 0)))
            if diff:
                out[(filled > 0) & (out != label_id)] = label_id
                filled_count += diff
        if filled_count:
            print(f"  [BuildingHoleFillingFilter] filled_px={filled_count}")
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
# [4] Static risk pipeline (mask/boundary/island -> StaticRiskGenerator)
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
    def __init__(self, bev_config: dict, static_config: dict, semantic_labels: Dict[str, int]):
        self.bev_config = bev_config
        self.static_config = static_config
        self.semantic_labels = semantic_labels
        self.generator = StaticRiskGenerator(bev_config, static_config)
        self.pipeline = SemanticFilterPipeline()
        self.mask_generator = RoadMaskGenerator(semantic_labels=semantic_labels, config=BEV_FILTER_CONFIG.get("road_processing"))
        self.island_detector = TrafficIslandDetector(config=BEV_FILTER_CONFIG.get("traffic_island"))
        self.boundary_extractor = BoundaryExtractor(config=BEV_FILTER_CONFIG.get("boundary_extraction"))

    def process(
        self,
        semantic_frame_static: np.ndarray,
        depth_frame: Optional[np.ndarray],
        dynamic_objects_mask: Optional[np.ndarray],
    ) -> np.ndarray:
        if semantic_frame_static is None:
            return np.zeros((self.bev_config["height"], self.bev_config["width"]), dtype=np.float32)

        roadline_id = int(self.semantic_labels.get("RoadLine", 24))
        road_id = int(self.semantic_labels.get("Roads", 1))
        semantic_frame = semantic_frame_static
        if np.any(semantic_frame == roadline_id):
            semantic_frame = semantic_frame.copy()
            semantic_frame[semantic_frame == roadline_id] = road_id

        semantic_frame = self.pipeline.apply(semantic_frame)
        road_core, sidewalk, road_filtered, sidewalk_filtered = self.mask_generator.generate(semantic_frame)
        traffic_islands = self.island_detector.detect(road_filtered, semantic_frame)
        road_boundary, sidewalk_outer, sidewalk_inner = self.boundary_extractor.extract(road_filtered, sidewalk_filtered)

        return self.generator.compute(
            semantic_frame=semantic_frame,
            road_mask=road_filtered,
            sidewalk_mask=sidewalk_filtered,
            road_boundary=road_boundary,
            sidewalk_inner=sidewalk_inner,
            sidewalk_outer=sidewalk_outer,
            traffic_islands=traffic_islands,
            dynamic_objects_mask=dynamic_objects_mask,
            depth_frame=depth_frame,
        )


# ============================================================================
# [5] Dynamic object detector (distance + BEV raycast occlusion)
# ============================================================================

class DynamicObjectDetector:
    def __init__(self, carla_world, ego_vehicle, bev_config: dict):
        self.carla_world = carla_world
        self.ego_vehicle = ego_vehicle
        self.bev_config = bev_config
        self.dynamic_labels = set(DYNAMIC_LABELS)
        self.blocking_labels = set(BLOCKING_LABELS)

    def remove_dynamic_objects(self, semantic_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cleaned, removed_mask, removed_pixels = SemanticOperationUtils.remove_labels(semantic_frame, self.dynamic_labels)
        if removed_pixels == 0:
            return cleaned, removed_mask

        num, labels, stats = SemanticOperationUtils.connected_components(removed_mask)
        for i in range(1, num):
            region = labels == i
            if not np.any(region):
                continue
            dominant = _dominant_neighbor_label(
                semantic_frame=semantic_frame,
                region_mask=region,
                forbidden_labels=list(self.dynamic_labels),
                default_label=1,
            )
            cleaned[region] = np.uint8(dominant)
        return cleaned, removed_mask

    def detect(self, semantic_frame: np.ndarray) -> List[dict]:
        ego_tf = self.ego_vehicle.get_transform()
        max_distance = float(VISIBILITY_CONFIG.get("max_distance", 60.0))

        actors = []
        actors.extend(self.carla_world.world.get_actors().filter("vehicle.*"))
        actors.extend(self.carla_world.world.get_actors().filter("walker.pedestrian.*"))

        visible: List[dict] = []
        for actor in actors:
            if actor.id == self.ego_vehicle.id:
                continue
            if "vehicle" in actor.type_id:
                obj_type = "vehicle"
            elif "walker" in actor.type_id:
                obj_type = "pedestrian"
            else:
                continue

            try:
                ax, ay, _ = CoordinateConverter.world_to_ego(actor.get_transform().location, ego_tf)
                dist = float(np.hypot(ax, ay))
            except Exception:
                continue
            if dist > max_distance:
                continue

            vis = self._raycast_visibility(actor, ego_tf, semantic_frame)
            if vis.get("visible", False):
                visible.append({"actor": actor, "type": obj_type, "visibility": vis})
        return visible

    def _raycast_visibility(self, actor, ego_tf, semantic_frame: np.ndarray) -> dict:
        try:
            tx, ty, _ = CoordinateConverter.world_to_ego(actor.get_transform().location, ego_tf)
            ego_px, ego_py = CoordinateConverter.ego_to_bev_indices(0.0, 0.0, self.bev_config)
            tgt_px, tgt_py = CoordinateConverter.ego_to_bev_indices(tx, ty, self.bev_config)

            if not (0 <= tgt_px < self.bev_config["width"] and 0 <= tgt_py < self.bev_config["height"]):
                return {"visible": False, "reason": "out_of_bev", "layer": 2}

            pixels = self._bresenham_line(int(ego_px), int(ego_py), int(tgt_px), int(tgt_py))
            blocking_threshold = int(VISIBILITY_CONFIG.get("raycast_blocking_threshold", 5))
            sample_interval = int(VISIBILITY_CONFIG.get("raycast_sample_interval", 2))

            blocking = 0
            for idx in range(1, max(len(pixels) - 1, 1)):
                if idx % max(sample_interval, 1) != 0:
                    continue
                px, py = pixels[idx]
                if int(semantic_frame[py, px]) in self.blocking_labels:
                    blocking += 1
                    if blocking >= blocking_threshold:
                        return {"visible": False, "reason": "blocked_by_static", "layer": 2, "blocking_count": blocking}

            return {"visible": True, "reason": "raycast_clear", "layer": 2, "blocking_count": blocking}
        except Exception as e:
            return {"visible": False, "reason": f"exception:{e}", "layer": 2}

    @staticmethod
    def _bresenham_line(x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
        pixels: List[Tuple[int, int]] = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        x, y = x0, y0
        while True:
            pixels.append((x, y))
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
        return pixels


# ============================================================================
# [6] Main coordinator
# ============================================================================

class BEVSemanticProcessor:
    def __init__(self, carla_world, ego_vehicle):
        self.carla_world = carla_world
        self.ego_vehicle = ego_vehicle
        self.bev_config = BEV_CONFIG
        self.static_config = STATIC_RISK_CONFIG

        self.SEMANTIC_LABELS = {
            "Unlabeled": 0,
            "Roads": 1,
            "SideWalks": 2,
            "Building": 3,
            "Wall": 4,
            "Fence": 5,
            "Pole": 6,
            "TrafficLight": 7,
            "TrafficSign": 8,
            "Vegetation": 9,
            "Terrain": 10,
            "Sky": 11,
            "Pedestrian": 12,
            "Rider": 13,
            "Car": 14,
            "Truck": 15,
            "Bus": 16,
            "Train": 17,
            "Motorcycle": 18,
            "Bicycle": 19,
            "Static": 20,
            "Dynamic": 21,
            "Other": 22,
            "Water": 23,
            "RoadLine": 24,
            "Ground": 25,
            "Bridge": 26,
            "RailTrack": 27,
            "GuardRail": 28,
        }

        self.static_processor = StaticRiskProcessor(self.bev_config, self.static_config, self.SEMANTIC_LABELS)
        self.dynamic_detector = DynamicObjectDetector(self.carla_world, self.ego_vehicle, self.bev_config)

    def process_frame(self):
        depth_frame = None
        semantic_raw = None

        if hasattr(self.carla_world, "get_bev_semantic_depth_pair"):
            sem_raw, dep_raw, _fid = self.carla_world.get_bev_semantic_depth_pair()
            if sem_raw is None or dep_raw is None:
                return [], None, None
            semantic_raw = normalize_bev_semantic_ids(sem_raw)
            depth_frame = dep_raw
        else:
            semantic_raw = normalize_bev_semantic_ids(getattr(self.carla_world, "bev_semantic", None))
            depth_frame = getattr(self.carla_world, "bev_depth", None)

        if semantic_raw is None:
            return [], None, None

        dynamic_objects = self.dynamic_detector.detect(semantic_raw)
        semantic_static, dynamic_mask = self.dynamic_detector.remove_dynamic_objects(semantic_raw)
        static_risk = self.static_processor.process(semantic_static, depth_frame=depth_frame, dynamic_objects_mask=dynamic_mask)
        visibility_mask = None
        return dynamic_objects, static_risk, visibility_mask

"""
BEV semantic processor.

Phase 0 cleanup goals:
- Keep only the actively used BEV semantic → (dynamic objects, static risk) pipeline.
- Remove orphaned / deprecated / duplicated legacy implementations.
- Preserve the public contract used by `data_collector.py`:
    - class `BEVSemanticProcessor`
    - method `process_frame()` -> (visible_objects_info, static_risk, visibility_mask)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import carla
import cv2
import numpy as np

from config import BEV_CONFIG, STATIC_RISK_CONFIG, VISIBILITY_CONFIG, BEV_FILTER_CONFIG
from coordinate_utils import CoordinateConverter
from static_risk_generator import StaticRiskGenerator

# ============================================================================
# [0] Semantic ID normalization (CARLA raw tags -> internal IDs)
# ============================================================================

# NOTE:
# - CARLA semantic_segmentation tags (0.9.14 common): Road=7, RoadLine=6, Sidewalk=8, Vehicles=10, Pedestrian=4...
# - This project uses an internal label set (historical): Roads=1, SideWalks=2, Car=14, RoadLine=24...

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
    9: 9,   # Vegetation -> Vegetation (may be unused if foliage unloaded)
    22: 10, # Terrain -> Terrain
    13: 11, # Sky -> Sky
    4: 12,  # Pedestrian -> Pedestrian
    10: 14, # Vehicles -> Car (internal uses Car for all vehicles)
    19: 20, # Static -> Static
    20: 21, # Dynamic -> Dynamic
    3: 22,  # Other -> Other
    21: 23, # Water -> Water
    6: 24,  # RoadLine -> RoadLine
    14: 25, # Ground -> Ground
    15: 26, # Bridge -> Bridge
    16: 27, # RailTrack -> RailTrack
    17: 28, # GuardRail -> GuardRail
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


def _remap_carla_semantic_to_internal(semantic_frame_u8: np.ndarray) -> np.ndarray:
    """Remap CARLA raw semantic tags to internal project IDs (input must be uint8)."""
    return _get_carla_to_internal_lut()[semantic_frame_u8]


def normalize_bev_semantic_ids(semantic_frame: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """
    Normalize semantic IDs to the project's internal label set.

    Heuristic:
    - If the frame looks like CARLA raw tags (e.g., Road=7, Sidewalk=8, Vehicles=10, RoadLine=6),
      remap to internal IDs.
    - Otherwise assume it's already internal.
    """
    if semantic_frame is None:
        return None
    sf = semantic_frame.astype(np.uint8, copy=False)

    # Quick key-label score (avoid full histogram)
    carla_score = int(np.sum(sf == 7) + np.sum(sf == 8) + np.sum(sf == 10) + np.sum(sf == 6))
    internal_score = int(np.sum(sf == 1) + np.sum(sf == 2) + np.sum(sf == 14) + np.sum(sf == 24))

    # If CARLA score dominates and internal roadline is rare, treat as CARLA tags
    if carla_score > internal_score * 3 and int(np.sum(sf == 24)) < 100:
        return _remap_carla_semantic_to_internal(sf)
    return sf.copy()


# ============================================================================
# [1] Common constants
# ============================================================================

# Dynamic object labels (internal IDs)
DYNAMIC_LABELS = {12, 13, 14, 15, 16, 17, 18, 19}  # Pedestrian..Bicycle

# Blocking labels for BEV raycast occlusion (internal IDs)
BLOCKING_LABELS = {3, 4, 5, 20}  # Building, Wall, Fence, Static


# ============================================================================
# [2] Small utilities
# ============================================================================

class SemanticOperationUtils:
    """Stateless semantic helpers."""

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
    """
    Pick the dominant semantic label around a region (in a small dilated ring),
    ignoring forbidden labels and 0.
    """
    kernel = np.ones((5, 5), np.uint8)
    dil = cv2.dilate(region_mask.astype(np.uint8), kernel, iterations=2).astype(bool)
    ring = dil & (~region_mask)
    if not np.any(ring):
        return default_label

    neigh = semantic_frame[ring].astype(np.int32)
    if neigh.size == 0:
        return default_label

    forbidden = set(forbidden_labels) | {0}
    neigh = neigh[~np.isin(neigh, list(forbidden))]
    if neigh.size == 0:
        return default_label

    vals, cnts = np.unique(neigh, return_counts=True)
    return int(vals[int(np.argmax(cnts))])


# ============================================================================
# [3] Lightweight semantic filters (kept, non-deprecated)
# ============================================================================

class ObjectClarificationFilter:
    """Remove tiny connected-component noise for selected labels."""

    def __init__(self, config: Optional[dict] = None):
        cfg = config or BEV_FILTER_CONFIG.get("object_clarification", {})
        self.min_area_ratio = float(cfg.get("min_area_ratio", 0.05))
        self.roadline_min_area = int(cfg.get("roadline_min_area", 5))

        # Labels to clarify (internal IDs). Exclude Roads(1) and RoadLine(24).
        self._clarify_labels = {2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 28}

    def apply(self, semantic_frame: np.ndarray) -> np.ndarray:
        clarified = semantic_frame.copy()
        removed = 0

        for label_id in self._clarify_labels:
            mask = (semantic_frame == label_id)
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
                area = int(stats[i, cv2.CC_STAT_AREA])
                if area < min_area:
                    clarified[labels == i] = 0
                    removed += area

        # RoadLine small noise cleanup
        roadline_mask = (semantic_frame == 24)
        if np.any(roadline_mask):
            num, labels, stats = SemanticOperationUtils.connected_components(roadline_mask)
            if num > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                if areas.size:
                    mean_area = float(np.mean(areas))
                    min_area = max(self.roadline_min_area, int(mean_area * self.min_area_ratio))
                    for i in range(1, num):
                        area = int(stats[i, cv2.CC_STAT_AREA])
                        if area < min_area:
                            clarified[labels == i] = 0
                            removed += area

        if removed:
            print(f"  [ObjectClarificationFilter] removed_noise_px={removed}")
        return clarified


class BuildingHoleFillingFilter:
    """Fill holes inside static obstacles to stabilize masks."""

    def __init__(self, static_obstacle_labels: Optional[Sequence[int]] = None):
        self.static_obstacle_labels = list(
            static_obstacle_labels
            or BEV_FILTER_CONFIG.get("building_fill", {}).get("static_obstacle_labels", [3, 4, 5, 20, 28])
        )

    def apply(self, semantic_frame: np.ndarray) -> np.ndarray:
        filled = semantic_frame.copy()
        filled_count = 0

        for label_id in self.static_obstacle_labels:
            mask = (semantic_frame == label_id).astype(np.uint8) * 255
            if int(np.sum(mask)) == 0:
                continue

            contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            filled_mask = np.zeros_like(mask)
            cv2.fillPoly(filled_mask, contours, 255)

            diff = int(np.sum((filled_mask > 0) & (mask == 0)))
            if diff:
                filled_count += diff
                filled[(filled_mask > 0) & (filled != label_id)] = label_id

        if filled_count:
            print(f"  [BuildingHoleFillingFilter] filled_px={filled_count}")
        return filled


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
# [4] Static risk processor
# ============================================================================

class RoadMaskGenerator:
    """Generate and clean road/sidewalk masks from semantic IDs."""

    def __init__(self, semantic_labels: Dict[str, int], config: Optional[dict] = None):
        self.semantic_labels = semantic_labels
        cfg = config or BEV_FILTER_CONFIG.get("road_processing", {})
        self.min_area_ratio = float(cfg.get("min_area_ratio", 0.01))

    def generate(self, semantic_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        road_id = int(self.semantic_labels.get("Roads", 1))
        sidewalk_id = int(self.semantic_labels.get("SideWalks", 2))

        road_core = (semantic_frame == road_id).astype(np.uint8) * 255
        sidewalk = (semantic_frame == sidewalk_id).astype(np.uint8) * 255

        # Sidewalk fill holes (Roads intentionally not filled to preserve islands)
        sidewalk_filled = self._fill_holes(sidewalk)

        road_filtered = self._keep_large_components(road_core)
        sidewalk_filtered = self._keep_large_components(sidewalk_filled)

        total = int(semantic_frame.size)
        print(
            f"[Mask] road_px={int(np.sum(road_core > 0))} ({np.sum(road_core > 0)/max(total,1)*100:.1f}%) "
            f"sidewalk_px={int(np.sum(sidewalk > 0))} ({np.sum(sidewalk > 0)/max(total,1)*100:.1f}%)"
        )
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
        kept = 0
        for i in range(1, num):
            if float(stats[i, cv2.CC_STAT_AREA]) >= min_area:
                out[labels == i] = 255
                kept += 1
        if kept < (num - 1):
            print(f"  [Mask CC] total={num-1} kept={kept}")
        return out


class BoundaryExtractor:
    def __init__(self, config: Optional[dict] = None):
        cfg = config or BEV_FILTER_CONFIG.get("boundary_extraction", {})
        self.boundary_width = int(cfg.get("boundary_width", 4))

    def extract(self, road_mask_u8: np.ndarray, sidewalk_mask_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        k3 = np.ones((3, 3), np.uint8)

        road_dil = cv2.dilate(road_mask_u8, k3, iterations=1)
        road_boundary = cv2.subtract(road_dil, road_mask_u8)

        sidewalk_dil = cv2.dilate(sidewalk_mask_u8, k3, iterations=1)
        sidewalk_outer = cv2.subtract(sidewalk_dil, sidewalk_mask_u8)

        sidewalk_inner = cv2.bitwise_and(sidewalk_dil, road_mask_u8)

        if self.boundary_width > 2:
            kw = np.ones((self.boundary_width, self.boundary_width), np.uint8)
            kthin = np.ones((2, 2), np.uint8)
            road_boundary = cv2.erode(cv2.dilate(road_boundary, kw, iterations=1), kthin, iterations=1)
            sidewalk_outer = cv2.erode(cv2.dilate(sidewalk_outer, kw, iterations=1), kthin, iterations=1)
            sidewalk_inner = cv2.bitwise_and(cv2.dilate(sidewalk_inner, kw, iterations=1), road_mask_u8)

        print(
            f"[Boundary] road={int(np.sum(road_boundary>0))} "
            f"sw_outer={int(np.sum(sidewalk_outer>0))} sw_inner={int(np.sum(sidewalk_inner>0))} width={self.boundary_width}px"
        )
        return road_boundary, sidewalk_outer, sidewalk_inner


class TrafficIslandDetector:
    """
    Detect "holes" inside the road mask as traffic islands.
    This remains as-is because it is actively used by the static risk generator.
    """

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

            # semantic sanity (avoid dynamic bodies)
            hole_vals = semantic_frame[hole_mask > 0]
            if hole_vals.size == 0:
                continue
            exclude = {0} | set(DYNAMIC_LABELS)
            exclude_ratio = float(np.mean(np.isin(hole_vals, list(exclude))))
            if exclude_ratio > 0.3 and area > 500:
                continue

            # surrounded by road ring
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


class DebugImageSaver:
    def __init__(self, enabled: bool, save_dir: str, save_interval: int):
        self.enabled = bool(enabled)
        self.save_dir = str(save_dir)
        self.save_interval = int(save_interval)
        self.frame_counter = 0
        if self.enabled:
            import os
            os.makedirs(self.save_dir, exist_ok=True)

    def should_save(self) -> bool:
        return self.enabled and (self.frame_counter % max(self.save_interval, 1) == 0)

    def increment(self) -> None:
        self.frame_counter += 1


class StaticRiskProcessor:
    def __init__(self, bev_config: dict, static_config: dict, semantic_labels: Dict[str, int]):
        self.bev_config = bev_config
        self.static_config = static_config
        self.semantic_labels = semantic_labels

        self.static_risk_generator = StaticRiskGenerator(bev_config, static_config)
        self.pipeline = SemanticFilterPipeline()
        self.mask_generator = RoadMaskGenerator(semantic_labels=semantic_labels, config=BEV_FILTER_CONFIG.get("road_processing"))
        self.island_detector = TrafficIslandDetector(config=BEV_FILTER_CONFIG.get("traffic_island"))
        self.boundary_extractor = BoundaryExtractor(config=BEV_FILTER_CONFIG.get("boundary_extraction"))

        self.debug_saver = DebugImageSaver(
            enabled=bool(static_config.get("save_bev_debug_images", False)),
            save_dir=str(static_config.get("bev_debug_image_dir", "./debug_bev")),
            save_interval=int(static_config.get("debug_image_save_interval", 10)),
        )

    def process(
        self,
        semantic_frame_static: np.ndarray,
        depth_frame: Optional[np.ndarray],
        dynamic_objects_mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, dict]:
        if semantic_frame_static is None:
            return np.zeros((self.bev_config["height"], self.bev_config["width"]), dtype=np.float32), {}

        # Keep roadline mask for debug/analysis before merging it into Roads
        roadline_id = int(self.semantic_labels.get("RoadLine", 24))
        road_id = int(self.semantic_labels.get("Roads", 1))
        all_road_lines = (semantic_frame_static == roadline_id).astype(np.uint8) * 255

        semantic_frame = semantic_frame_static
        if np.any(semantic_frame == roadline_id):
            semantic_frame = semantic_frame.copy()
            semantic_frame[semantic_frame == roadline_id] = road_id

        # Filter small noise / fill holes
        semantic_frame = self.pipeline.apply(semantic_frame)

        # Masks and boundaries
        road_core, sidewalk, road_filtered, sidewalk_filtered = self.mask_generator.generate(semantic_frame)
        traffic_islands = self.island_detector.detect(road_filtered, semantic_frame)
        road_boundary, sidewalk_outer, sidewalk_inner = self.boundary_extractor.extract(road_filtered, sidewalk_filtered)

        static_risk = self.static_risk_generator.compute(
            semantic_frame=semantic_frame,
            road_mask=road_filtered,
            sidewalk_mask=sidewalk_filtered,
            road_boundary=road_boundary,
            sidewalk_inner=sidewalk_inner,
            sidewalk_outer=sidewalk_outer,
            traffic_islands=traffic_islands,
            dynamic_objects_mask=dynamic_objects_mask,
            depth_frame=depth_frame,
        )

        self.debug_saver.increment()
        debug_info = {
            "road_core": road_core,
            "sidewalk": sidewalk,
            "road_filtered": road_filtered,
            "sidewalk_filtered": sidewalk_filtered,
            "traffic_islands": traffic_islands,
            "road_boundary": road_boundary,
            "sidewalk_outer": sidewalk_outer,
            "sidewalk_inner": sidewalk_inner,
            "all_road_lines": all_road_lines,
        }
        return static_risk, debug_info


# ============================================================================
# [5] Dynamic object detector (BEV-centric, ego receptor perspective)
# ============================================================================

class DynamicObjectDetector:
    def __init__(self, carla_world, ego_vehicle, bev_config: dict):
        self.carla_world = carla_world
        self.ego_vehicle = ego_vehicle
        self.bev_config = bev_config
        self.dynamic_labels = set(DYNAMIC_LABELS)
        self.blocking_labels = set(BLOCKING_LABELS)

    def _get_bev_semantic_frame(self) -> Optional[np.ndarray]:
        sem = getattr(self.carla_world, "bev_semantic", None)
        if sem is None:
            return None
        return normalize_bev_semantic_ids(sem.copy())

    def remove_dynamic_objects(self, semantic_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove dynamic objects by semantic labels.
        Additionally, restore removed regions using dominant surrounding semantics to
        avoid creating "holes" in Roads/SideWalks masks.
        """
        cleaned, removed_mask, removed_pixels = SemanticOperationUtils.remove_labels(semantic_frame, self.dynamic_labels)

        if removed_pixels == 0:
            return cleaned, removed_mask

        # Restore each removed component to a dominant neighbor label (prefer Roads/SideWalks)
        num, labels, stats = SemanticOperationUtils.connected_components(removed_mask)
        restored = 0
        for i in range(1, num):
            region = labels == i
            if not np.any(region):
                continue
            dominant = _dominant_neighbor_label(
                semantic_frame=semantic_frame,
                region_mask=region,
                forbidden_labels=list(self.dynamic_labels),
                default_label=1,  # Roads
            )
            cleaned[region] = np.uint8(dominant)
            restored += int(stats[i, cv2.CC_STAT_AREA])

        print(f"  [DynamicRemoval] removed_px={removed_pixels} restored_px={restored}")
        return cleaned, removed_mask

    def detect(self, semantic_frame: Optional[np.ndarray] = None) -> List[dict]:
        if semantic_frame is None:
            semantic_frame = self._get_bev_semantic_frame()
        if semantic_frame is None:
            return []

        ego_tf = self.ego_vehicle.get_transform()

        actors = []
        actors.extend(self.carla_world.world.get_actors().filter("vehicle.*"))
        actors.extend(self.carla_world.world.get_actors().filter("walker.pedestrian.*"))

        visible_objects: List[dict] = []
        max_distance = float(VISIBILITY_CONFIG.get("max_distance", 60.0))

        for actor in actors:
            if actor.id == self.ego_vehicle.id:
                continue

            if "vehicle" in actor.type_id:
                obj_type = "vehicle"
            elif "walker" in actor.type_id:
                obj_type = "pedestrian"
            else:
                continue

            # Layer 1: distance filter
            try:
                ax, ay, _ = CoordinateConverter.world_to_ego(actor.get_transform().location, ego_tf)
                dist = float(np.hypot(ax, ay))
            except Exception:
                continue
            if dist > max_distance:
                continue

            # Layer 2: BEV raycast occlusion
            vis = self._raycast_visibility(actor, ego_tf, semantic_frame)
            if not vis.get("visible", False):
                continue

            visible_objects.append({"actor": actor, "type": obj_type, "visibility": vis})

        return visible_objects

    def _raycast_visibility(self, actor, ego_tf, semantic_frame: np.ndarray) -> dict:
        try:
            actor_loc = actor.get_transform().location
            tx, ty, _ = CoordinateConverter.world_to_ego(actor_loc, ego_tf)

            ego_px, ego_py = CoordinateConverter.ego_to_bev_indices(0.0, 0.0, self.bev_config)
            tgt_px, tgt_py = CoordinateConverter.ego_to_bev_indices(tx, ty, self.bev_config)

            if not (0 <= tgt_px < self.bev_config["width"] and 0 <= tgt_py < self.bev_config["height"]):
                return {"visible": False, "reason": "out_of_bev", "layer": 2}

            pixels = self._bresenham_line(ego_px, ego_py, tgt_px, tgt_py)

            blocking_threshold = int(VISIBILITY_CONFIG.get("raycast_blocking_threshold", 5))
            sample_interval = int(VISIBILITY_CONFIG.get("raycast_sample_interval", 2))

            blocking = 0
            # skip endpoints
            for idx in range(1, max(len(pixels) - 1, 1)):
                if idx % max(sample_interval, 1) != 0:
                    continue
                px, py = pixels[idx]
                if 0 <= px < self.bev_config["width"] and 0 <= py < self.bev_config["height"]:
                    if int(semantic_frame[py, px]) in self.blocking_labels:
                        blocking += 1
                        if blocking >= blocking_threshold:
                            return {
                                "visible": False,
                                "reason": "blocked_by_static",
                                "blocking_count": blocking,
                                "ray_length": len(pixels),
                                "layer": 2,
                            }

            return {
                "visible": True,
                "reason": "raycast_clear",
                "distance": float(np.hypot(tx, ty)),
                "bev_position": (int(tgt_px), int(tgt_py)),
                "ego_position": (float(tx), float(ty), 0.0),
                "blocking_count": int(blocking),
                "ray_length": int(len(pixels)),
                "layer": 2,
            }
        except Exception as e:
            return {"visible": False, "reason": f"exception:{e}", "layer": 2}

    @staticmethod
    def _bresenham_line(x0: int, y0: int, x1: int, y1: int) -> List[Tuple[int, int]]:
        pixels: List[Tuple[int, int]] = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        x, y = x0, y0
        while True:
            pixels.append((x, y))
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
        return pixels


# ============================================================================
# [6] Main coordinator
# ============================================================================

class BEVSemanticProcessor:
    """Top-level per-frame coordinator."""

    def __init__(self, carla_world, ego_vehicle):
        self.carla_world = carla_world
        self.ego_vehicle = ego_vehicle
        self.bev_config = BEV_CONFIG
        self.static_config = STATIC_RISK_CONFIG

        self.SEMANTIC_LABELS = {
            "Unlabeled": 0,
            "Roads": 1,
            "SideWalks": 2,
            "Building": 3,
            "Wall": 4,
            "Fence": 5,
            "Pole": 6,
            "TrafficLight": 7,
            "TrafficSign": 8,
            "Vegetation": 9,
            "Terrain": 10,
            "Sky": 11,
            "Pedestrian": 12,
            "Rider": 13,
            "Car": 14,
            "Truck": 15,
            "Bus": 16,
            "Train": 17,
            "Motorcycle": 18,
            "Bicycle": 19,
            "Static": 20,
            "Dynamic": 21,
            "Other": 22,
            "Water": 23,
            "RoadLine": 24,
            "Ground": 25,
            "Bridge": 26,
            "RailTrack": 27,
            "GuardRail": 28,
        }

        self.static_processor = StaticRiskProcessor(
            bev_config=self.bev_config,
            static_config=self.static_config,
            semantic_labels=self.SEMANTIC_LABELS,
        )
        self.dynamic_detector = DynamicObjectDetector(
            carla_world=self.carla_world,
            ego_vehicle=self.ego_vehicle,
            bev_config=self.bev_config,
        )

    def process_frame(self):
        """
        Returns:
            (visible_objects_info, static_risk, visibility_mask)
        """
        depth_frame = None
        semantic_raw = None
        frame_id = None

        if hasattr(self.carla_world, "get_bev_semantic_depth_pair"):
            sem_raw, dep_raw, fid = self.carla_world.get_bev_semantic_depth_pair()
            if sem_raw is None or dep_raw is None:
                return [], None, None
            frame_id = fid
            depth_frame = dep_raw
            semantic_raw = normalize_bev_semantic_ids(sem_raw)
        else:
            semantic_raw = normalize_bev_semantic_ids(getattr(self.carla_world, "bev_semantic", None))
            depth_frame = getattr(self.carla_world, "bev_depth", None)

        if semantic_raw is None:
            return [], None, None

        dynamic_objects = self.dynamic_detector.detect(semantic_raw)
        semantic_static, dynamic_mask = self.dynamic_detector.remove_dynamic_objects(semantic_raw)

        static_risk, _ = self.static_processor.process(
            semantic_frame_static=semantic_static,
            depth_frame=depth_frame,
            dynamic_objects_mask=dynamic_mask,
        )

        visibility_mask = None
        return dynamic_objects, static_risk, visibility_mask

"""
BEV语义处理器 - 统一处理静态边界提取和动态对象检测
基于CARLA顶置语义分割相机实现全局感知

单文件模块化实现：通过类和函数实现职责分离，保持单文件结构
"""
import carla
import numpy as np
import cv2
import os
import math
from config import BEV_CONFIG, STATIC_RISK_CONFIG, VISIBILITY_CONFIG, BEV_FILTER_CONFIG
from coordinate_utils import CoordinateConverter
from static_risk_generator import StaticRiskGenerator


# ============================================================================
# [0] 语义ID统一：CARLA原始tag -> 项目内部BEV处理标签体系
# ============================================================================
# 说明：CARLA semantic_segmentation 的 tag ID 与本项目早期BEV处理代码使用的标签体系不同。
# 在复杂场景下，这会导致 road/sidewalk/obstacle 掩码错乱，进而造成“交通岛/建筑变低风险、
# 高空电线/路灯误入静态风险”等问题。
# 这里在入口做一次 remap，使后续所有 BEV 处理逻辑（动态遮挡、静态风险等）使用一致ID。
#
# CARLA 0.9.14 常用tag（你在 data_collector.py 的 color_map/semantic_match 里也在用）：
# - Road=7, RoadLine=6, Sidewalk=8, Vehicles=10, Pedestrian=4, Building=1, Wall=11, Fence=2,
#   Pole=5, TrafficLight=18, TrafficSign=12, Static=19, Dynamic=20, Terrain=22, Ground=14, GuardRail=17 ...
#
# 本项目内部标签体系（历史原因）：
# - Roads=1, SideWalks=2, Building=3, Wall=4, Fence=5, Pole=6, TrafficLight=7, TrafficSign=8,
#   Vegetation=9, Terrain=10, Sky=11, Pedestrian=12, ... , Static=20, Dynamic=21, RoadLine=24, Ground=25 ...
#
# remap 规则：尽量保持“语义含义”一致；CARLA 的 Vehicles(10)映射为内部 Car(14)（不区分车型）。
CARLA_TO_INTERNAL_TAG = {
    0: 0,   # Unlabeled
    7: 1,   # Road -> Roads
    8: 2,   # SideWalk -> SideWalks
    1: 3,   # Building -> Building
    11: 4,  # Wall -> Wall
    2: 5,   # Fence -> Fence
    5: 6,   # Pole -> Pole
    18: 7,  # TrafficLight -> TrafficLight
    12: 8,  # TrafficSign -> TrafficSign
    9: 9,   # Vegetation -> Vegetation
    22: 10, # Terrain -> Terrain
    13: 11, # Sky -> Sky
    4: 12,  # Pedestrian -> Pedestrian
    10: 14, # Vehicles -> Car (内部用Car代表所有车辆)
    19: 20, # Static -> Static
    20: 21, # Dynamic -> Dynamic
    3: 22,  # Other -> Other
    21: 23, # Water -> Water
    6: 24,  # RoadLine -> RoadLine
    14: 25, # Ground -> Ground
    15: 26, # Bridge -> Bridge
    16: 27, # RailTrack -> RailTrack
    17: 28, # GuardRail -> GuardRail
}

_CARLA_TO_INTERNAL_LUT = None

def _get_carla_to_internal_lut() -> np.ndarray:
    global _CARLA_TO_INTERNAL_LUT
    if _CARLA_TO_INTERNAL_LUT is None:
        lut = np.arange(256, dtype=np.uint8)
        for k, v in CARLA_TO_INTERNAL_TAG.items():
            lut[k] = np.uint8(v)
        _CARLA_TO_INTERNAL_LUT = lut
    return _CARLA_TO_INTERNAL_LUT

def _remap_carla_semantic_to_internal(semantic_frame_u8: np.ndarray) -> np.ndarray:
    """将CARLA原始语义tag remap为内部标签体系（要求输入为 uint8）。"""
    lut = _get_carla_to_internal_lut()
    return lut[semantic_frame_u8]

def normalize_bev_semantic_ids(semantic_frame: np.ndarray) -> np.ndarray:
    """
    统一BEV语义ID：
    - 如果输入更像 CARLA 原始tag（Road=7, Sidewalk=8, Vehicles=10...），就 remap 到内部标签体系
    - 如果输入已经更像内部标签体系（Roads=1, SideWalks=2, Car=14, RoadLine=24...），则直接返回

    这样可以避免“重复 remap”导致 Roads/SideWalks 像素异常变小（你日志里的 Roads:4362 就是典型症状）。
    """
    if semantic_frame is None:
        return None

    sf = semantic_frame.astype(np.uint8)

    # 统计几个关键标签的像素数（无需全直方图，开销更小）
    # CARLA tag 侧
    carla_road = int(np.sum(sf == 7))
    carla_sidewalk = int(np.sum(sf == 8))
    carla_vehicle = int(np.sum(sf == 10))
    carla_roadline = int(np.sum(sf == 6))
    # internal 侧
    internal_road = int(np.sum(sf == 1))
    internal_sidewalk = int(np.sum(sf == 2))
    internal_car = int(np.sum(sf == 14))
    internal_roadline = int(np.sum(sf == 24))

    carla_score = carla_road + carla_sidewalk + carla_vehicle + carla_roadline
    internal_score = internal_road + internal_sidewalk + internal_car + internal_roadline

    # 经验判定：
    # - 若 CARLA 侧显著占优，且 internal_roadline 很少（避免 CityScapes颜色误命中24），则认为输入是 CARLA tag
    if carla_score > internal_score * 3 and internal_roadline < 100:
        return _remap_carla_semantic_to_internal(sf)

    # 否则当作已经是内部标签体系
    return sf.copy()

# ============================================================================
# 常量定义
# ============================================================================
# 动态对象类别
DYNAMIC_LABELS = {12, 13, 14, 15, 16, 17, 18, 19}
# Pedestrian(12), Rider(13), Car(14), Truck(15), Bus(16), Train(17), Motorcycle(18), Bicycle(19)

# 静态障碍物类别
STATIC_OBSTACLES = {3, 4, 5, 20, 28}  # Building, Wall, Fence, Static, GuardRail

# 不可穿越障碍物类别（射线追踪用）
BLOCKING_LABELS = {3, 4, 5, 20}  # Building, Wall, Fence, Static


# ============================================================================
# [1] 工具类层 (Utility Classes)
# ============================================================================
class SemanticOperationUtils:
    """语义操作工具类 - 纯静态方法，无状态"""
    
    @staticmethod
    def remove_labels(semantic_frame, labels_to_remove):
        """移除指定的语义标签"""
        result = semantic_frame.copy()
        removed_mask = np.zeros_like(semantic_frame, dtype=bool)
        removed_pixels = 0
        
        for label in labels_to_remove:
            mask = (result == label)
            count = np.sum(mask)
            if count > 0:
                result[mask] = 0  # 替换为Unlabeled(0)
                removed_mask[mask] = True
                removed_pixels += count
        
        return result, removed_mask, removed_pixels
    
    @staticmethod
    def analyze_connected_components(mask):
        """统一的连通域分析接口"""
        mask_uint8 = (mask.astype(np.uint8) * 255) if mask.dtype == bool else mask.astype(np.uint8)
        return cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
    
    @staticmethod
    def filter_by_area(labels, stats, min_area):
        """按面积过滤连通域"""
        filtered = np.zeros_like(labels, dtype=bool)
        num_labels = len(stats)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                filtered[labels == i] = True
        return filtered


class GeometryUtils:
    """几何计算工具类 - 纯静态方法"""
    
    @staticmethod
    def compute_aspect_ratio(contour):
        """计算轮廓长宽比"""
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        if width == 0 or height == 0:
            return 0.0
        return max(width, height) / min(width, height)
    
    @staticmethod
    def compute_circularity(contour):
        """计算轮廓圆度"""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return 0.0
        return 4 * np.pi * area / (perimeter * perimeter)
    
    @staticmethod
    def compute_thickness(component_mask):
        """计算组件平均粗度"""
        component_uint8 = (component_mask.astype(np.uint8) * 255)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        eroded = cv2.erode(component_uint8, kernel, iterations=1)
        thickness = np.sum(component_uint8 > 0) - np.sum(eroded > 0)
        area = np.sum(component_mask)
        return thickness / max(area, 1)
    
    @staticmethod
    def is_horizontal(width, height):
        """判断是否为水平方向"""
        return width > height * 1.5
    
    @staticmethod
    def is_vertical(width, height):
        """判断是否为垂直方向"""
        return height > width * 1.5


# ============================================================================
# [2] 过滤器基类层 (Filter Base Classes)
# ============================================================================
class SemanticFilter:
    """语义过滤器抽象基类 - 定义统一接口"""
    
    def apply(self, semantic_frame):
        """
        应用过滤器
        
        Args:
            semantic_frame: 输入的语义帧
            
        Returns:
            过滤后的语义帧
        """
        raise NotImplementedError("子类必须实现 apply 方法")
    
    def get_name(self):
        """返回过滤器名称（用于日志）"""
        return self.__class__.__name__


# ============================================================================
# [2.1] 具体过滤器实现类
# ============================================================================
class DynamicObjectRemovalFilter(SemanticFilter):
    """移除动态对象的过滤器，并尝试恢复底层的道路语义"""
    
    def __init__(self, dynamic_labels):
        self.dynamic_labels = dynamic_labels
    
    def apply(self, semantic_frame):
        # 1. 识别动态对象
        removed_mask = np.zeros_like(semantic_frame, dtype=bool)
        for label in self.dynamic_labels:
            removed_mask |= (semantic_frame == label)
        
        removed_pixels = np.sum(removed_mask)
        if removed_pixels == 0:
            return semantic_frame
        
        result = semantic_frame.copy()
        
        # 2. 连通域分析，对每个动态对象空洞进行“语义恢复”
        mask_uint8 = removed_mask.astype(np.uint8) * 255
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
        
        restored_count = 0
        for i in range(1, num_labels):
            # 获取当前对象的掩码
            obj_mask = (labels == i)
            
            # 扩张掩码以获取边界邻域
            kernel = np.ones((5, 5), np.uint8)
            dilated = cv2.dilate(obj_mask.astype(np.uint8), kernel, iterations=2)
            boundary_mask = (dilated > 0) & (~obj_mask)
            
            # 获取邻域内的非动态语义
            neighborhood_semantics = result[boundary_mask]
            neighborhood_semantics = neighborhood_semantics[~np.isin(neighborhood_semantics, list(self.dynamic_labels))]
            # 同时排除 Unlabeled(0)
            neighborhood_semantics = neighborhood_semantics[neighborhood_semantics != 0]
            
            if len(neighborhood_semantics) > 0:
                # 统计出现频率最高的语义
                unique_labels, counts = np.unique(neighborhood_semantics, return_counts=True)
                dominant_label = unique_labels[np.argmax(counts)]
                
                # 如果主导语义是可通行的（Roads=1, RoadLine=24, Sidewalks=2等），则恢复
                # 这里我们偏向于恢复为 Roads(1)，除非邻域非常明确是 Sidewalks
                result[obj_mask] = dominant_label
                restored_count += np.sum(obj_mask)
            else:
                # 无法推理邻域时，默认设为 Roads(1)
                result[obj_mask] = 1
                restored_count += np.sum(obj_mask)
        
        if restored_count > 0:
            print(f"  [{self.get_name()}] 移除并恢复了 {restored_count} 像素的底层语义")
            
        return result


class ObjectClarificationFilter(SemanticFilter):
    """对象清晰化过滤器（去除小噪点）"""
    
    def __init__(self, config=None):
        self.config = config or BEV_FILTER_CONFIG.get('object_clarification', {})
        self.min_area_ratio = self.config.get('min_area_ratio', 0.05)
        self.roadline_min_area = self.config.get('roadline_min_area', 5)
    
    def apply(self, semantic_frame):
        clarified_frame = semantic_frame.copy()
        
        # 需要清晰化的语义类别
        CLARIFY_LABELS = {2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 28}
        removed_noise_count = 0
        
        for label_id in CLARIFY_LABELS:
            mask = (semantic_frame == label_id).astype(np.uint8) * 255
            if np.sum(mask) == 0:
                continue
            
            num_labels, labels, stats, _ = SemanticOperationUtils.analyze_connected_components(mask)
            if num_labels <= 1:
                continue
            
            areas = stats[1:, cv2.CC_STAT_AREA]
            if len(areas) == 0:
                continue
            
            mean_area = np.mean(areas)
            min_area = max(3, int(mean_area * self.min_area_ratio))
            
            noise_mask = np.zeros_like(mask, dtype=bool)
            for label_idx in range(1, num_labels):
                area = stats[label_idx, cv2.CC_STAT_AREA]
                if area < min_area:
                    noise_mask[labels == label_idx] = True
                    removed_noise_count += area
            
            clarified_frame[noise_mask] = 0
        
        # 额外处理：对RoadLine进行清晰化
        roadline_mask = (semantic_frame == 24).astype(np.uint8) * 255
        if np.sum(roadline_mask) > 0:
            num_labels, labels, stats, _ = SemanticOperationUtils.analyze_connected_components(roadline_mask)
            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                if len(areas) > 0:
                    mean_area = np.mean(areas)
                    min_area_roadline = max(self.roadline_min_area, int(mean_area * self.min_area_ratio))
                    
                    for label_idx in range(1, num_labels):
                        area = stats[label_idx, cv2.CC_STAT_AREA]
                        if area < min_area_roadline:
                            clarified_frame[labels == label_idx] = 0
                            removed_noise_count += area
        
        if removed_noise_count > 0:
            print(f"  [{self.get_name()}] 去除{removed_noise_count}像素的小噪点")
        
        return clarified_frame


class BuildingHoleFillingFilter(SemanticFilter):
    """填充建筑物内部空洞的过滤器"""
    
    def __init__(self, static_obstacle_labels=None):
        self.static_obstacle_labels = static_obstacle_labels or BEV_FILTER_CONFIG.get(
            'building_fill', {}
        ).get('static_obstacle_labels', {3, 4, 5, 20, 28})
    
    def apply(self, semantic_frame):
        filled_frame = semantic_frame.copy()
        filled_count = 0
        
        for label_id in self.static_obstacle_labels:
            mask = (semantic_frame == label_id).astype(np.uint8) * 255
            if np.sum(mask) == 0:
                continue
            
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) == 0:
                continue
            
            filled_mask = np.zeros_like(mask)
            for i, contour in enumerate(contours):
                if hierarchy[0][i][3] >= 0 or hierarchy[0][i][3] < 0:  # 所有轮廓都填充
                    cv2.fillPoly(filled_mask, [contour], 255)
            
            diff = np.sum((filled_mask > 0) & (mask == 0))
            filled_frame[(filled_mask > 0) & (filled_frame != label_id)] = label_id
            
            if diff > 0:
                filled_count += diff
        
        if filled_count > 0:
            print(f"  [{self.get_name()}] 填充静态障碍物内部空洞，总计{filled_count}像素")
        
        return filled_frame


class GridLineFilter(SemanticFilter):
    """
    网格状禁停区过滤器（轻量几何规则版）
    
    ⚠️ DEPRECATED: 此类已废弃
    
    原因：根据用户需求，道路边界应使用 Map API 获取（SolidSolid, Curb, Grass），
    网格线过滤不再需要。新版本直接使用 MapBoundaryProjector 获取准确边界。
    
    保留此类仅为向后兼容，不建议在新代码中使用。
    """
    
    def __init__(self, config=None):
        cfg = config or BEV_FILTER_CONFIG.get('grid_line_filter', {})
        self.min_area = cfg.get('min_area', 10)
        self.max_width = cfg.get('max_width', 50)
        self.max_height = cfg.get('max_height', 50)
        self.min_horizontal_lines = cfg.get('min_horizontal_lines', 3)
        self.min_vertical_lines = cfg.get('min_vertical_lines', 3)
        self.density_threshold = cfg.get('density_threshold', 0.3)
    
    def apply(self, semantic_frame):
        filtered = semantic_frame.copy()
        
        roadline_mask = (semantic_frame == 24).astype(np.uint8)
        roads_mask = (semantic_frame == 1).astype(np.uint8)
        roadline_on_road = cv2.bitwise_and(roadline_mask, roads_mask)
        
        if np.sum(roadline_on_road) == 0:
            return filtered
        
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roadline_on_road, connectivity=8)
        remove_mask = np.zeros_like(roadline_on_road, dtype=bool)
        removed_pixels = 0
        
        for label_id in range(1, num_labels):
            area = stats[label_id, cv2.CC_STAT_AREA]
            if area < self.min_area:
                remove_mask[labels == label_id] = True
                removed_pixels += area
                continue
            
            x = stats[label_id, cv2.CC_STAT_LEFT]
            y = stats[label_id, cv2.CC_STAT_TOP]
            w = stats[label_id, cv2.CC_STAT_WIDTH]
            h = stats[label_id, cv2.CC_STAT_HEIGHT]
            
            # 网格线特征：短小矩形 + 水平/垂直线条密集 + 高填充密度
            if w <= self.max_width and h <= self.max_height:
                roi = (labels[y:y+h, x:x+w] == label_id).astype(np.uint8)
                if roi.size == 0:
                    continue
                
                horizontal_proj = np.sum(roi, axis=1)
                vertical_proj = np.sum(roi, axis=0)
                horizontal_lines = np.sum(horizontal_proj > 0)
                vertical_lines = np.sum(vertical_proj > 0)
                
                density = area / max(w * h, 1)
                
                has_grid_pattern = (
                    horizontal_lines >= self.min_horizontal_lines and
                    vertical_lines >= self.min_vertical_lines and
                    density >= self.density_threshold
                )
                
                if has_grid_pattern:
                    component_mask = (labels == label_id)
                    remove_mask[component_mask] = True
                    removed_pixels += area
        
        if removed_pixels > 0:
            filtered[remove_mask] = 1  # 用道路语义填补移除区域
            print(f"  [{self.get_name()}] 删除网格线 {removed_pixels} 像素")
        
        return filtered


class LaneMarkingFilter(SemanticFilter):
    """
    车道标线过滤器（保留双实线，移除虚线/箭头/斑马线）
    
    ⚠️ DEPRECATED: 此类已废弃
    
    原因：根据用户需求，只需保留 SolidSolid, Curb, Grass 作为硬约束，
    其他标线类型全部过滤。新版本使用 MapBoundaryProjector 从 Map API 直接获取。
    
    保留此类仅为向后兼容，不建议在新代码中使用。
    """
    
    def __init__(self, config=None):
        cfg = config or BEV_FILTER_CONFIG.get('lane_marking_filter', {})
        self.min_area = cfg.get('min_area', 10)
        self.max_area = cfg.get('max_area', 500)
        self.aspect_ratio_threshold = cfg.get('aspect_ratio_threshold', 1.5)
        self.thickness_threshold = cfg.get('thickness_threshold', 0.2)
    
    def apply(self, semantic_frame):
        filtered = semantic_frame.copy()
        
        roadline_mask = (semantic_frame == 24).astype(np.uint8)
        roads_mask = (semantic_frame == 1).astype(np.uint8)
        roadline_on_road = cv2.bitwise_and(roadline_mask, roads_mask)
        
        if np.sum(roadline_on_road) == 0:
            return filtered
        
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roadline_on_road, connectivity=8)
        remove_mask = np.zeros_like(roadline_on_road, dtype=bool)
        removed_pixels = 0
        
        for label_id in range(1, num_labels):
            area = stats[label_id, cv2.CC_STAT_AREA]
            if area < self.min_area:
                remove_mask[labels == label_id] = True
                removed_pixels += area
                continue
            
            x = stats[label_id, cv2.CC_STAT_LEFT]
            y = stats[label_id, cv2.CC_STAT_TOP]
            w = stats[label_id, cv2.CC_STAT_WIDTH]
            h = stats[label_id, cv2.CC_STAT_HEIGHT]
            component_mask = (labels == label_id)
            
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            fill_ratio = area / max(w * h, 1)
            
            # 估计线条厚度：面积 / 边界长度
            perimeter = 2 * (w + h)
            avg_thickness = area / max(perimeter, 1)
            
            is_small_structure = area <= self.max_area
            is_sparse = fill_ratio < 0.35
            is_flat = aspect_ratio >= self.aspect_ratio_threshold and w >= h
            is_thin = avg_thickness < self.thickness_threshold
            
            # 满足任一条件即视为非硬约束（虚线/箭头/斑马线）
            if is_small_structure or is_sparse or is_flat or is_thin:
                remove_mask[component_mask] = True
                removed_pixels += area
        
        if removed_pixels > 0:
            filtered[remove_mask] = 1
            print(f"  [{self.get_name()}] 移除车道标线 {removed_pixels} 像素（虚线/箭头/斑马线）")
        
        return filtered


# ============================================================================
# [2.2] 过滤管道 (Filter Pipeline)
# ============================================================================
class SemanticFilterPipeline:
    """语义过滤管道 - 组合多个过滤器顺序执行"""
    
    def __init__(self, filters=None):
        """
        Args:
            filters: List[SemanticFilter] - 过滤器列表，如果为None则使用默认配置构建
        """
        if filters is None:
            filters = self._build_default_pipeline()
        self.filters = filters
    
    def _build_default_pipeline(self):
        """使用默认配置构建过滤管道"""
        return [
            DynamicObjectRemovalFilter(DYNAMIC_LABELS),
            ObjectClarificationFilter(config=BEV_FILTER_CONFIG.get('object_clarification')),
            BuildingHoleFillingFilter(
                static_obstacle_labels=BEV_FILTER_CONFIG.get('building_fill', {}).get(
                    'static_obstacle_labels', {3, 4, 5, 20, 28}
                )
            ),
            GridLineFilter(config=BEV_FILTER_CONFIG.get('grid_line_filter')),
            LaneMarkingFilter(config=BEV_FILTER_CONFIG.get('lane_marking_filter')),
        ]
    
    def apply(self, semantic_frame):
        """顺序应用所有过滤器"""
        result = semantic_frame.copy()
        for filter_obj in self.filters:
            result = filter_obj.apply(result)
        return result
    
    def add_filter(self, filter_obj):
        """动态添加过滤器"""
        self.filters.append(filter_obj)
    
    def get_filter_names(self):
        """获取所有过滤器名称"""
        return [f.get_name() for f in self.filters]


# ============================================================================
# [3] 调试模块层 (Debug Module)
# ============================================================================
class DebugImageSaver:
    """独立的调试图像保存器 - 完全可选，不影响主流程"""
    
    def __init__(self, enabled=False, save_dir='./debug_bev', save_interval=10):
        """
        Args:
            enabled: 是否启用调试图像保存
            save_dir: 保存目录
            save_interval: 每N帧保存一次
        """
        self.enabled = enabled
        self.save_dir = save_dir
        self.save_interval = save_interval
        self.frame_counter = 0
        
        if self.enabled:
            os.makedirs(self.save_dir, exist_ok=True)
    
    def should_save(self):
        """判断是否应该保存当前帧"""
        if not self.enabled:
            return False
        return (self.frame_counter % self.save_interval == 0)
    
    def increment_frame(self):
        """帧计数递增"""
        self.frame_counter += 1
    
    def save_boundary_debug_v3(self, semantic_frame, road_core, sidewalk,
                                road_filtered, sidewalk_filtered,
                                road_boundary, sidewalk_outer, sidewalk_inner,
                                traffic_islands, static_risk, frame_id, all_road_lines=None):
        """
        保存边界提取的详细调试图像（V3版本）
        仅在开关开启且满足保存间隔时执行
        
        生成完整的处理流程可视化：
        1. 原始语义
        2. 道路和人行道掩码
        3. 交通安全岛
        4. 所有边界线
        5. 分级风险场（新配色）
        6. 边界叠加验证
        7. 边界细节放大
        8. 安全岛详情
        9. 道路标线详情
        """
        if not self.should_save():
            return
        
        try:
            debug_dir = self.save_dir
            os.makedirs(debug_dir, exist_ok=True)
            
            # 1. 原始语义
            semantic_vis = np.zeros((semantic_frame.shape[0], semantic_frame.shape[1], 3), dtype=np.uint8)
            semantic_vis[semantic_frame == 1] = [128, 64, 128]   # Roads - 紫色
            semantic_vis[semantic_frame == 2] = [244, 35, 232]   # SideWalks - 粉色
            semantic_vis[semantic_frame == 3] = [70, 70, 70]     # Building - 深灰
            semantic_vis[semantic_frame == 9] = [107, 142, 35]   # Vegetation - 绿
            semantic_vis[semantic_frame == 14] = [0, 0, 142]     # Car - 深蓝
            semantic_vis[semantic_frame == 20] = [110, 190, 160] # Static - 青绿
            cv2.imwrite(f"{debug_dir}/{frame_id}_1_semantic.png", 
                       cv2.cvtColor(semantic_vis, cv2.COLOR_RGB2BGR))
            
            # 2. 道路和人行道掩码
            combined = cv2.bitwise_or(road_filtered, sidewalk_filtered)
            cv2.imwrite(f"{debug_dir}/{frame_id}_2_road_sidewalk.png", combined)
            
            # 3. 交通安全岛
            cv2.imwrite(f"{debug_dir}/{frame_id}_3_traffic_islands.png", traffic_islands)
            
            # 4. 所有边界线（红色）
            all_boundaries = cv2.bitwise_or(road_boundary, sidewalk_outer)
            all_boundaries = cv2.bitwise_or(all_boundaries, sidewalk_inner)
            cv2.imwrite(f"{debug_dir}/{frame_id}_4_all_boundaries.png", all_boundaries)
            
            # 5. 分级风险场（新配色：绿=安全，黄=车道虚线，红=危险）
            risk_colored = np.zeros((static_risk.shape[0], static_risk.shape[1], 3), dtype=np.uint8)
            risk_colored[static_risk == 0.0] = [0, 255, 0]     # 绿色 - 安全区域
            risk_colored[static_risk == 0.2] = [255, 255, 0]   # 黄色 - 车道虚线（软约束）
            risk_colored[static_risk == 1.0] = [255, 0, 0]     # 红色 - 边界+障碍+安全岛
            cv2.imwrite(f"{debug_dir}/{frame_id}_5_graded_risk.png", 
                       cv2.cvtColor(risk_colored, cv2.COLOR_RGB2BGR))
            
            # 6. 边界叠加验证
            overlay = semantic_vis.copy()
            overlay[all_boundaries > 0] = [255, 255, 0]  # 黄色边界
            overlay[traffic_islands > 0] = [255, 0, 255]  # 紫色安全岛
            cv2.imwrite(f"{debug_dir}/{frame_id}_6_overlay.png", 
                       cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            
            # 7. 边界细节放大（验证3-5像素宽度）
            h, w = road_boundary.shape
            if h > 256 and w > 256:
                center_crop = all_boundaries[h//2-128:h//2+128, w//2-128:w//2+128]
                if center_crop.size > 0:
                    center_crop_colored = cv2.cvtColor(center_crop, cv2.COLOR_GRAY2BGR)
                    center_crop_colored = cv2.resize(center_crop_colored, (512, 512), 
                                                    interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(f"{debug_dir}/{frame_id}_7_boundary_detail.png", center_crop_colored)
            
            # 8. 安全岛详情（如果有）
            if np.sum(traffic_islands > 0) > 0:
                island_detail = semantic_vis.copy()
                island_detail[traffic_islands > 0] = [255, 0, 255]  # 高亮安全岛
                # 绘制安全岛轮廓
                contours_islands, _ = cv2.findContours(traffic_islands, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(island_detail, contours_islands, -1, (0, 255, 255), 2)  # 青色轮廓
                cv2.imwrite(f"{debug_dir}/{frame_id}_8_island_detail.png", 
                           cv2.cvtColor(island_detail, cv2.COLOR_RGB2BGR))
            
            # 9. 道路标线详情（如果有）
            if all_road_lines is not None and np.sum(all_road_lines > 0) > 0:
                divider_detail = semantic_vis.copy()
                divider_detail[all_road_lines > 0] = [255, 255, 0]  # 黄色道路标线
                # 叠加道路边界（红色）用于对比
                divider_detail[all_boundaries > 0] = [255, 100, 100]  # 浅红色边界
                divider_detail[all_road_lines > 0] = [255, 255, 0]  # 黄色标线（覆盖）
                cv2.imwrite(f"{debug_dir}/{frame_id}_9_road_lines.png", 
                           cv2.cvtColor(divider_detail, cv2.COLOR_RGB2BGR))
            
            print(f"[调试图像V3+] 已保存到 {debug_dir}/")
            
        except Exception as e:
            print(f"[调试图像保存] 保存失败: {e}")
            import traceback
            traceback.print_exc()


# ============================================================================
# [4] 静态风险处理步骤模块 (Static Risk Processing Steps)
# ============================================================================
class RoadMaskGenerator:
    """道路掩码生成器 - 生成和清理道路/人行道掩码"""
    
    def __init__(self, semantic_labels=None, road_processing_config=None):
        self.semantic_labels = semantic_labels or {'Roads': 1, 'SideWalks': 2}
        self.config = road_processing_config or BEV_FILTER_CONFIG.get('road_processing', {})
        self.min_area_ratio = self.config.get('min_area_ratio', 0.01)
    
    def generate(self, semantic_frame):
        """
        生成道路和人行道掩码
        
        Returns:
            tuple: (road_core, sidewalk, road_filtered, sidewalk_filtered)
                - road_core: 原始Roads掩码
                - sidewalk: 原始SideWalks掩码
                - road_filtered: 处理后的Roads掩码
                - sidewalk_filtered: 处理后的SideWalks掩码
        """
        road_label = self.semantic_labels['Roads']
        sidewalk_label = self.semantic_labels['SideWalks']
        
        # 1. 创建基础掩码
        road_core = (semantic_frame == road_label).astype(np.uint8) * 255
        sidewalk = (semantic_frame == sidewalk_label).astype(np.uint8) * 255
        
        # 2. 填补孔洞（SideWalks填补，Roads不填补以保留安全岛）
        sidewalk_filled = self._fill_holes(sidewalk)
        
        # 3. 连通域处理
        road_filtered = self._process_regions(road_core)
        sidewalk_filtered = self._process_regions(sidewalk_filled)
        
        # 统计信息
        total_pixels = semantic_frame.size
        road_pixels = np.sum(road_core > 0)
        sidewalk_pixels = np.sum(sidewalk > 0)
        print(f"[掩码生成] Roads: {road_pixels} ({road_pixels/total_pixels*100:.1f}%), "
              f"SideWalks: {sidewalk_pixels} ({sidewalk_pixels/total_pixels*100:.1f}%)")
        
        return road_core, sidewalk, road_filtered, sidewalk_filtered
    
    def _fill_holes(self, road_mask):
        """填补道路中的孔洞"""
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        filled = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_large, iterations=2)
        
        contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros_like(road_mask)
        cv2.drawContours(filled_mask, contours, -1, 255, thickness=cv2.FILLED)
        
        holes_filled = np.sum(filled_mask > 0) - np.sum(road_mask > 0)
        if holes_filled > 0:
            print(f"  [孔洞填充] 填补了 {holes_filled} 个像素")
        
        return filled_mask
    
    def _process_regions(self, road_mask):
        """处理分离的道路区域（连通域过滤）"""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            road_mask, connectivity=8
        )
        
        if num_labels <= 1:
            return road_mask
        
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = np.max(areas)
        min_area = max_area * self.min_area_ratio
        
        filtered_mask = np.zeros_like(road_mask)
        kept_regions = 0
        
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                filtered_mask[labels == i] = 255
                kept_regions += 1
        
        if kept_regions < num_labels - 1:
            print(f"  [区域过滤] 总共 {num_labels-1} 个区域，保留 {kept_regions} 个")
        
        return filtered_mask


class TrafficIslandDetector:
    """
    交通安全岛检测器 - 多重验证机制
    
    ⚠️ DEPRECATED: 此类已废弃
    
    原因：旧版本依赖复杂的形态学链条检测交通岛，不稳定。
    新版本使用"反向思维"（非Road非Sidewalk但被边界围起来）+ Map API，
    更加准确和稳定。参见 TrafficIslandDetector (bev_semantic.services.static_risk)。
    
    保留此类仅为向后兼容，不建议在新代码中使用。
    """
    
    def __init__(self, config=None):
        cfg = config or BEV_FILTER_CONFIG.get('traffic_island', {})
        self.min_area = cfg.get('min_area', 100)
        self.max_area = cfg.get('max_area', 10000)
        self.min_aspect_ratio = cfg.get('min_aspect_ratio', 1.5)
        self.min_circularity = cfg.get('min_circularity', 0.5)
        self.min_surrounded_ratio = cfg.get('min_surrounded_ratio', 0.7)
    
    def detect(self, road_mask, semantic_frame):
        """
        检测交通安全岛
        
        Args:
            road_mask: Roads掩码
            semantic_frame: BEV语义帧
        
        Returns:
            islands_mask: 交通安全岛掩码
        """
        # 检测Roads内部的所有孔洞
        contours, hierarchy = cv2.findContours(road_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        
        hole_contours = []
        if hierarchy is not None:
            for i, h in enumerate(hierarchy[0]):
                if h[3] >= 0:  # 有父轮廓 = 是孔洞
                    hole_contours.append(contours[i])
        
        print(f"[安全岛检测] 检测到 {len(hole_contours)} 个孔洞候选")
        
        if len(hole_contours) == 0:
            return np.zeros_like(road_mask)
        
        # 逐个验证孔洞
        valid_islands = []
        
        for idx, contour in enumerate(hole_contours):
            hole_mask = np.zeros_like(road_mask)
            cv2.drawContours(hole_mask, [contour], -1, 255, thickness=cv2.FILLED)
            
            # 验证1：面积检查
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue
            
            # 验证2：形态检查
            rect = cv2.minAreaRect(contour)
            width, height = rect[1]
            if width == 0 or height == 0:
                continue
            
            aspect_ratio = max(width, height) / min(width, height)
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            
            is_elongated = aspect_ratio >= self.min_aspect_ratio
            is_circular = circularity >= self.min_circularity
            
            if not (is_elongated or is_circular):
                continue
            
            # 验证3：语义检查
            hole_semantics = semantic_frame[hole_mask > 0]
            if len(hole_semantics) == 0:
                continue
            
            unique_labels, counts = np.unique(hole_semantics, return_counts=True)
            island_semantics = {10, 6, 20, 5, 28}  # Terrain, Pole, Static, Fence, GuardRail
            exclude_semantics = {0, 14, 15, 16, 17, 18, 19}
            
            island_pixels = sum(counts[i] for i, label in enumerate(unique_labels) if label in island_semantics)
            exclude_pixels = sum(counts[i] for i, label in enumerate(unique_labels) if label in exclude_semantics)
            total_pixels = len(hole_semantics)
            
            island_ratio = island_pixels / total_pixels if total_pixels > 0 else 0
            exclude_ratio = exclude_pixels / total_pixels if total_pixels > 0 else 0
            
            if exclude_ratio > 0.3 or (island_ratio < 0.2 and area > 500):
                continue
            
            # 验证4：被道路包围检查
            dilated_hole = cv2.dilate(hole_mask, np.ones((5, 5), np.uint8), iterations=1)
            boundary_ring = cv2.subtract(dilated_hole, hole_mask)
            boundary_pixels = boundary_ring > 0
            road_pixels = road_mask > 0
            surrounded_pixels = np.sum(boundary_pixels & road_pixels)
            total_boundary_pixels = np.sum(boundary_pixels)
            surrounded_ratio = surrounded_pixels / total_boundary_pixels if total_boundary_pixels > 0 else 0
            
            if surrounded_ratio < self.min_surrounded_ratio:
                continue
            
            # 验证通过
            print(f"  孔洞{idx}: ✓ 安全岛（面积={area:.0f}, 长宽比={aspect_ratio:.1f}, "
                  f"圆度={circularity:.2f}, 语义={island_ratio*100:.1f}%, 包围度={surrounded_ratio*100:.1f}%）")
            valid_islands.append(contour)
        
        # 生成平滑的安全岛掩码
        islands_mask = np.zeros_like(road_mask)
        if len(valid_islands) > 0:
            cv2.drawContours(islands_mask, valid_islands, -1, 255, thickness=cv2.FILLED)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            islands_mask = cv2.morphologyEx(islands_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
            islands_blurred = cv2.GaussianBlur(islands_mask, (5, 5), 1.0)
            _, islands_mask = cv2.threshold(islands_blurred, 127, 255, cv2.THRESH_BINARY)
        
        print(f"[安全岛检测] 最终识别 {len(valid_islands)} 个交通安全岛")
        return islands_mask


class BoundaryExtractor:
    """边界提取器 - 提取道路和人行道边界"""
    
    def __init__(self, config=None):
        cfg = config or BEV_FILTER_CONFIG.get('boundary_extraction', {})
        self.boundary_width = cfg.get('boundary_width', 4)
        self.smoothing_kernel = cfg.get('smoothing_kernel', (3, 3))
    
    def extract(self, road_mask, sidewalk_mask):
        """
        提取精确边界线
        
        Returns:
            tuple: (road_boundary, sidewalk_outer, sidewalk_inner)
        """
        # 1. Roads外边界
        kernel_small = np.ones((3, 3), np.uint8)
        road_dilated = cv2.dilate(road_mask, kernel_small, iterations=1)
        road_boundary = cv2.subtract(road_dilated, road_mask)
        
        if self.boundary_width > 2:
            kernel_width = np.ones((self.boundary_width, self.boundary_width), np.uint8)
            road_boundary = cv2.dilate(road_boundary, kernel_width, iterations=1)
            kernel_thin = np.ones((2, 2), np.uint8)
            road_boundary = cv2.erode(road_boundary, kernel_thin, iterations=1)
        
        # 2. SideWalks外边界
        sidewalk_dilated = cv2.dilate(sidewalk_mask, kernel_small, iterations=1)
        sidewalk_outer = cv2.subtract(sidewalk_dilated, sidewalk_mask)
        
        if self.boundary_width > 2:
            kernel_width = np.ones((self.boundary_width, self.boundary_width), np.uint8)
            sidewalk_outer = cv2.dilate(sidewalk_outer, kernel_width, iterations=1)
            sidewalk_outer = cv2.erode(sidewalk_outer, kernel_thin, iterations=1)
        
        # 3. SideWalks内边界（与Roads接壤）
        sidewalk_dilated_inner = cv2.dilate(sidewalk_mask, kernel_small, iterations=1)
        sidewalk_inner = cv2.bitwise_and(sidewalk_dilated_inner, road_mask)
        
        if self.boundary_width > 2:
            kernel_width = np.ones((self.boundary_width, self.boundary_width), np.uint8)
            sidewalk_inner = cv2.dilate(sidewalk_inner, kernel_width, iterations=1)
            sidewalk_inner = cv2.bitwise_and(sidewalk_inner, road_mask)
        
        # 4. 精化道路边界
        road_boundary = self._refine_boundary(road_boundary)
        
        print(f"[边界提取] Roads边界: {np.sum(road_boundary>0)}px, "
              f"SideWalks外: {np.sum(sidewalk_outer>0)}px, "
              f"SideWalks内: {np.sum(sidewalk_inner>0)}px (宽度={self.boundary_width}px)")
        
        return road_boundary, sidewalk_outer, sidewalk_inner
    
    def _refine_boundary(self, boundary):
        """精化边界：使用轮廓填充补全空洞"""
        if np.sum(boundary) == 0:
            return boundary
        
        contours, _ = cv2.findContours(boundary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            filled = np.zeros_like(boundary)
            cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            filled_dilated = cv2.dilate(filled, kernel_dilate, iterations=1)
            refined = cv2.subtract(filled_dilated, filled)
            blurred = cv2.GaussianBlur(refined, (3, 3), 0.5)
            _, refined = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
            return refined
        return boundary


class RoadLineIdentifier:
    """道路标线识别器 - 识别所有RoadLine"""
    
    def identify(self, semantic_frame, road_filtered):
        """
        识别所有RoadLine（包括实线和虚线）
        
        Args:
            semantic_frame: BEV语义帧
            road_filtered: Roads掩码
        
        Returns:
            roadline_mask: RoadLine掩码
        """
        roadline_mask = (semantic_frame == 24).astype(np.uint8) * 255
        roadline_on_road = cv2.bitwise_and(roadline_mask, road_filtered)
        
        roadline_pixels = np.sum(roadline_on_road > 0)
        if roadline_pixels > 0:
            print(f"[道路标线] 识别到 {roadline_pixels} 个RoadLine像素")
        else:
            print(f"[道路标线] 未检测到RoadLine")
        
        return roadline_on_road


# ============================================================================
# [5] 静态风险处理器 (Static Risk Processor)
# ============================================================================
class StaticRiskProcessor:
    """
    静态风险处理器 - 封装所有静态风险处理逻辑
    """
    
    def __init__(self, bev_config, static_config, semantic_labels=None, dynamic_labels=None):
        self.bev_config = bev_config
        self.static_config = static_config
        self.semantic_labels = semantic_labels or {}
        self.dynamic_labels = dynamic_labels or DYNAMIC_LABELS
        
        # 初始化组件
        self.static_risk_generator = StaticRiskGenerator(bev_config, static_config)
        self.filter_pipeline = SemanticFilterPipeline()
        self.mask_generator = RoadMaskGenerator(
            semantic_labels=semantic_labels,
            road_processing_config=BEV_FILTER_CONFIG.get('road_processing')
        )
        self.island_detector = TrafficIslandDetector(
            config=BEV_FILTER_CONFIG.get('traffic_island')
        )
        self.boundary_extractor = BoundaryExtractor(
            config=BEV_FILTER_CONFIG.get('boundary_extraction')
        )
        self.roadline_identifier = RoadLineIdentifier()
        
        # 初始化调试保存器
        debug_enabled = static_config.get('save_bev_debug_images', False)
        debug_dir = static_config.get('bev_debug_image_dir', './debug_bev')
        debug_interval = static_config.get('debug_image_save_interval', 10)
        self.debug_saver = DebugImageSaver(
            enabled=debug_enabled,
            save_dir=debug_dir,
            save_interval=debug_interval
        )
        self.frame_counter = 0
        # 预计算：用于把 depth(沿射线) 转为垂直深度的 cos(theta)
        self._bev_depth_cos_theta = None

    def _get_bev_depth_cos_theta(self, h: int, w: int):
        """
        顶置相机是透视投影，depth 为沿射线距离，需要乘 cos(theta) 才是垂直分量。
        这里根据 BEV 覆盖范围推导水平/垂直 FOV，构建 cos(theta) 网格。
        """
        if self._bev_depth_cos_theta is not None and self._bev_depth_cos_theta.shape == (h, w):
            return self._bev_depth_cos_theta
        try:
            camera_height = float(self.static_config.get('bev_camera_height_m', 200.0))
            range_x = float(self.bev_config.get('range_x', 20.0))
            range_y = float(self.bev_config.get('range_y', 20.0))
            fov_x = 2.0 * np.arctan(max(range_x, 1e-3) / max(camera_height, 1e-3))
            fov_y = 2.0 * np.arctan(max(range_y, 1e-3) / max(camera_height, 1e-3))
            fx = (w / 2.0) / np.tan(fov_x / 2.0)
            fy = (h / 2.0) / np.tan(fov_y / 2.0)
            cx = (w - 1) / 2.0
            cy = (h - 1) / 2.0
            u = np.arange(w, dtype=np.float32)
            v = np.arange(h, dtype=np.float32)
            uu, vv = np.meshgrid(u, v)
            x = (uu - cx) / max(fx, 1e-6)
            y = (vv - cy) / max(fy, 1e-6)
            self._bev_depth_cos_theta = 1.0 / np.sqrt(1.0 + x * x + y * y)
        except Exception:
            self._bev_depth_cos_theta = np.ones((h, w), dtype=np.float32)
        return self._bev_depth_cos_theta

    def _clean_semantic_on_drivable(self, semantic_frame: np.ndarray, depth_frame: np.ndarray, frame_id: str = None):
        """
        B1：在 mask_generator.generate() 之前做语义清理（高度过滤 + 路权修复），保证后续 road_mask 与清理一致。

        目标：只修复“可行驶区域（road/sidewalk）内部”的高空投影污染，不误删非可行驶区域的建筑等。
        """
        if semantic_frame is None:
            return semantic_frame, {}

        h, w = semantic_frame.shape
        road_id = int(self.semantic_labels.get('Roads', 1))
        sidewalk_id = int(self.semantic_labels.get('SideWalks', 2))

        # drivable 先验：road/sidewalk 分开构建（修复目标也分开，避免把人行区刷成Road导致“风险真空”）
        road_seed = (semantic_frame == road_id)
        sidewalk_seed = (semantic_frame == sidewalk_id)

        road_k = int(self.static_config.get('road_prior_dilate_kernel', 7))
        sidewalk_k = int(self.static_config.get('sidewalk_prior_dilate_kernel', 7))
        road_k = max(1, min(25, road_k))
        sidewalk_k = max(1, min(25, sidewalk_k))
        if road_k % 2 == 0:
            road_k += 1
        if sidewalk_k % 2 == 0:
            sidewalk_k += 1

        if road_k > 1:
            k1 = np.ones((road_k, road_k), np.uint8)
            road_prior = (cv2.dilate(road_seed.astype(np.uint8), k1, iterations=1) > 0)
        else:
            road_prior = road_seed

        if sidewalk_k > 1:
            k2 = np.ones((sidewalk_k, sidewalk_k), np.uint8)
            sidewalk_prior = (cv2.dilate(sidewalk_seed.astype(np.uint8), k2, iterations=1) > 0)
        else:
            sidewalk_prior = sidewalk_seed

        sidewalk_only_prior = sidewalk_prior & (~road_prior)
        drivable_prior = road_prior | sidewalk_prior

        # 统计：drivable_prior 上的异常语义（非 road/sidewalk）
        anomaly_mask = drivable_prior & (~((semantic_frame == road_id) | (semantic_frame == sidewalk_id)))
        anomaly_labels = semantic_frame[anomaly_mask].astype(np.int32)
        anomaly_count = int(anomaly_labels.size)

        # 统计分区异常：road_prior 与 sidewalk_only_prior 内分别多少异常（用于定位“人行区真空”）
        anomaly_on_road = int(np.sum(road_prior & (~((semantic_frame == road_id) | (semantic_frame == sidewalk_id)))))
        anomaly_on_sidewalk = int(np.sum(sidewalk_only_prior & (~((semantic_frame == road_id) | (semantic_frame == sidewalk_id)))))

        # TopK 标签统计（用于锁定“污染到底被标成了什么”）
        topk = []
        if anomaly_count > 0:
            counts = np.bincount(anomaly_labels, minlength=256)
            topk = [(i, int(c)) for i, c in enumerate(counts) if c > 0]
            topk.sort(key=lambda x: x[1], reverse=True)
            topk = topk[:10]

        # 高度过滤：只在 drivable_prior 内执行（避免误删建筑本体）
        fixed_to_road = np.zeros((h, w), dtype=bool)
        fixed_to_sidewalk = np.zeros((h, w), dtype=bool)
        height_stats = None
        if depth_frame is not None:
            camera_height = float(self.static_config.get('bev_camera_height_m', 200.0))
            cos_theta = self._get_bev_depth_cos_theta(h, w)
            vertical_depth = (depth_frame.astype(np.float32) * cos_theta).astype(np.float32)

            k = int(self.static_config.get('height_filter_kernel', 5))
            k = max(1, min(15, k))
            if k % 2 == 0:
                k += 1
            if k > 1:
                kk = np.ones((k, k), np.uint8)
                vertical_depth_min = cv2.erode(vertical_depth, kk, iterations=1)
            else:
                vertical_depth_min = vertical_depth

            pixel_height = camera_height - vertical_depth_min
            z_thr = float(self.static_config.get('height_filter_threshold', 2.5))
            is_overhead = pixel_height > z_thr

            # “无条件路权修复”的类：仅允许在 road_prior 内无条件修复成 Road
            # (Background=0, Pole=6, TrafficLight=7, TrafficSign=8)
            unconditional_labels = {0, 6, 7, 8}
            unconditional_road = road_prior & np.isin(semantic_frame, list(unconditional_labels))

            # “需要高度门控”的类：Building/Vegetation 等必须满足高空才修复，避免误删真实障碍
            height_gated_labels = {3, 4, 5, 9, 10, 20, 26, 28}
            height_mask_road = road_prior & is_overhead & np.isin(semantic_frame, list(height_gated_labels))
            height_mask_sidewalk = sidewalk_only_prior & is_overhead & np.isin(semantic_frame, list(height_gated_labels))

            fixed_to_road = unconditional_road | height_mask_road
            fixed_to_sidewalk = height_mask_sidewalk

            # 轻微膨胀：连接断续细线，但仍限制在 drivable_prior 内
            dk = int(self.static_config.get('height_filter_dilate_kernel', 3))
            dk = max(1, min(9, dk))
            if dk % 2 == 0:
                dk += 1
            if dk > 1 and (np.any(fixed_to_road) or np.any(fixed_to_sidewalk)):
                dkk = np.ones((dk, dk), np.uint8)
                if np.any(fixed_to_road):
                    fixed_to_road = (cv2.dilate(fixed_to_road.astype(np.uint8), dkk, iterations=1) > 0)
                    fixed_to_road &= road_prior
                if np.any(fixed_to_sidewalk):
                    fixed_to_sidewalk = (cv2.dilate(fixed_to_sidewalk.astype(np.uint8), dkk, iterations=1) > 0)
                    fixed_to_sidewalk &= sidewalk_only_prior

            # height 统计（用于帧级追溯）
            try:
                height_stats = (
                    float(depth_frame.min()), float(np.median(depth_frame)), float(depth_frame.max()),
                    float(pixel_height.min()), float(np.median(pixel_height)), float(pixel_height.max()),
                    int(np.sum(is_overhead)),
                    int(np.sum(fixed_to_road)), int(np.sum(fixed_to_sidewalk)),
                    int(k), float(z_thr)
                )
            except Exception:
                height_stats = None

        # 应用修复：
        # - road_prior 内的污染 -> Road
        # - sidewalk_only_prior 内的污染 -> Sidewalk（避免人行区被刷成Road导致“风险真空”）
        semantic_clean = semantic_frame
        if np.any(fixed_to_road) or np.any(fixed_to_sidewalk):
            semantic_clean = semantic_frame.copy()
            if np.any(fixed_to_road):
                semantic_clean[fixed_to_road] = road_id
            if np.any(fixed_to_sidewalk):
                semantic_clean[fixed_to_sidewalk] = sidewalk_id

        # 帧级日志（每帧一行，便于你对齐问题帧）
        fid = frame_id if frame_id is not None else f"{self.frame_counter:06d}"
        try:
            top_str = ", ".join([f"{lid}:{cnt}" for lid, cnt in topk]) if topk else "None"
            fixed_total = int(np.sum(fixed_to_road) + np.sum(fixed_to_sidewalk))
            print(f"[B1语义清理] frame={fid} anomaly_drivable={anomaly_count} (road={anomaly_on_road}, sidewalk={anomaly_on_sidewalk}) "
                  f"top={top_str} fixed={fixed_total} (to_road={int(np.sum(fixed_to_road))}, to_sidewalk={int(np.sum(fixed_to_sidewalk))}) "
                  f"prior_k(road={road_k}, sidewalk={sidewalk_k})")
            if height_stats is not None:
                dmin, dmed, dmax, hmin, hmed, hmax, over_cnt, fix_r, fix_s, kk, zt = height_stats
                print(f"[B1高度] frame={fid} depth(min/med/max)={dmin:.2f}/{dmed:.2f}/{dmax:.2f}m "
                      f"height(min/med/max)={hmin:.2f}/{hmed:.2f}/{hmax:.2f}m thr={zt} "
                      f"overhead={over_cnt} fixed_to_road={fix_r} fixed_to_sidewalk={fix_s} k={kk}")
        except Exception:
            pass

        debug_info = {
            'road_prior': road_prior,
            'sidewalk_prior': sidewalk_prior,
            'drivable_prior': drivable_prior,
            'anomaly_mask': anomaly_mask,
            'fixed_to_road': fixed_to_road,
            'fixed_to_sidewalk': fixed_to_sidewalk,
            'anomaly_topk': topk,
            'anomaly_count': anomaly_count,
            'anomaly_on_road': anomaly_on_road,
            'anomaly_on_sidewalk': anomaly_on_sidewalk,
            'frame_id': fid,
        }
        return semantic_clean, debug_info
    
    def process(self, semantic_frame, depth_frame=None, dynamic_objects_mask=None, frame_id: str = None):
        """
        处理静态风险场生成
        
        Args:
            semantic_frame: 语义帧（已移除动态对象）
            depth_frame: 深度图帧（可选，用于高度过滤）
            dynamic_objects_mask: 动态对象位置掩码（可选）
        
        Returns:
            tuple: (static_risk, debug_info)
        """
        if semantic_frame is None:
            print("[静态风险] 未获取到语义帧，返回空静态风险")
            return np.zeros((self.bev_config['height'], self.bev_config['width']), dtype=np.float32), {}
        
        print(f"[静态风险] 处理静态边界 - 帧尺寸: {semantic_frame.shape}")

        # ============================================================
        # 关键修复（按你的需求口径）：
        # - RoadLine/路面标线/斑马线等一律视为“可通行道路纹理”（风险≈0）
        # - 为了避免后续边界/障碍提取误把标线当作硬边界，这里直接将 RoadLine 合并进 Roads
        # ============================================================
        try:
            roadline_id = self.semantic_labels.get('RoadLine', 24)
            road_id = self.semantic_labels.get('Roads', 1)
            if np.any(semantic_frame == roadline_id):
                semantic_frame = semantic_frame.copy()
                semantic_frame[semantic_frame == roadline_id] = road_id
                print("[静态风险] 已将 RoadLine 合并到 Roads（标线不再产生静态高风险）")
        except Exception as e:
            print(f"[静态风险] RoadLine合并失败（将继续处理）: {e}")
        
        # Step 0: 过滤器管道预处理
        semantic_frame = self.filter_pipeline.apply(semantic_frame)

        # Step 0.5: B1 语义清理（高度过滤 + 路权修复），必须发生在生成 road_mask 之前
        b1_debug = {}
        semantic_before_b1 = semantic_frame.copy()
        try:
            semantic_frame, b1_debug = self._clean_semantic_on_drivable(
                semantic_frame=semantic_frame,
                depth_frame=depth_frame,
                frame_id=frame_id
            )
        except Exception as e:
            print(f"[B1语义清理] 警告：清理失败（将继续使用原语义）: {e}")
        
        # Step 1: 生成道路掩码
        road_core, sidewalk, road_filtered, sidewalk_filtered = self.mask_generator.generate(semantic_frame)
        
        # Step 2: 检测交通安全岛
        traffic_islands = self.island_detector.detect(road_filtered, semantic_frame)
        
        # Step 3: 提取精确边界
        road_boundary, sidewalk_outer, sidewalk_inner = self.boundary_extractor.extract(
            road_filtered, sidewalk_filtered
        )
        
        # Step 4: 识别道路标线
        print(f"\n[道路标线] 开始识别所有RoadLine...")
        all_road_lines = self.roadline_identifier.identify(semantic_frame, road_filtered)
        
        # Step 5: 生成静态风险场 (传入 depth_frame)
        static_risk = self.static_risk_generator.compute(
            semantic_frame,
            road_filtered,
            sidewalk_filtered,
            road_boundary,
            sidewalk_inner,
            sidewalk_outer,
            traffic_islands,
            dynamic_objects_mask=dynamic_objects_mask,
            depth_frame=depth_frame
        )

        # Step 5.5: 静态场稳定性诊断日志（每帧一行，辅助定位“人行区梯度震荡”根因）
        try:
            fid = b1_debug.get('frame_id', frame_id if frame_id is not None else f"{self.frame_counter:06d}")
            road_bool = road_filtered.astype(bool)
            sidewalk_bool = sidewalk_filtered.astype(bool)
            road_px = int(np.sum(road_bool))
            sidewalk_px = int(np.sum(sidewalk_bool))

            # 人行区统计（如果没有人行区，避免nan）
            if sidewalk_px > 0:
                sw_vals = static_risk[sidewalk_bool]
                sw_mean = float(np.mean(sw_vals))
                sw_std = float(np.std(sw_vals))
            else:
                sw_mean, sw_std = 0.0, 0.0

            # 路侧带（0~4m）统计：更贴合你关注的“路侧可行驶人行区梯度”
            from scipy.ndimage import distance_transform_edt
            dist_to_road = distance_transform_edt(~road_bool) * float(self.bev_config.get('resolution', 0.078))
            band_mask = (~road_bool) & (dist_to_road > 0.0) & (dist_to_road <= float(self.static_config.get('drivable_corridor_width', 4.0)))
            band_px = int(np.sum(band_mask))
            if band_px > 0:
                band_vals = static_risk[band_mask]
                band_mean = float(np.mean(band_vals))
                band_std = float(np.std(band_vals))
            else:
                band_mean, band_std = 0.0, 0.0

            # 帧间变化（用于检测震荡）
            prev = getattr(self, '_prev_static_band_mean', None)
            delta = None if prev is None else float(band_mean - prev)
            self._prev_static_band_mean = band_mean
            if delta is None:
                print(f"[静态稳定性] frame={fid} road_px={road_px} sidewalk_px={sidewalk_px} band_px={band_px} "
                      f"sidewalk(mean/std)={sw_mean:.3f}/{sw_std:.3f} band(mean/std)={band_mean:.3f}/{band_std:.3f}")
            else:
                print(f"[静态稳定性] frame={fid} road_px={road_px} sidewalk_px={sidewalk_px} band_px={band_px} "
                      f"sidewalk(mean/std)={sw_mean:.3f}/{sw_std:.3f} band(mean/std)={band_mean:.3f}/{band_std:.3f} Δband_mean={delta:+.3f}")
        except Exception as e:
            print(f"[静态稳定性] 警告：统计失败: {e}")
        
        # Step 6: 调试输出
        self.debug_saver.save_boundary_debug_v3(
            semantic_frame, road_core, sidewalk,
            road_filtered, sidewalk_filtered,
            road_boundary, sidewalk_outer, sidewalk_inner,
            traffic_islands, static_risk,
            f"{self.frame_counter:06d}",
            all_road_lines
        )

        # Step 6.5: 按帧可追溯调试图（只在 anomaly 超阈值时输出，避免爆盘）
        try:
            fid = b1_debug.get('frame_id', frame_id if frame_id is not None else f"{self.frame_counter:06d}")
            anomaly_cnt = int(b1_debug.get('anomaly_count', 0))
            thr = int(self.static_config.get('trace_anomaly_threshold', 200))
            if anomaly_cnt >= thr:
                import os
                trace_dir = os.path.join(self.debug_saver.save_dir, 'trace')
                os.makedirs(trace_dir, exist_ok=True)
                # 保存关键中间量（灰度mask用0/255）
                cv2.imwrite(os.path.join(trace_dir, f"{fid}_semantic_before.png"),
                            semantic_before_b1.astype(np.uint8))
                cv2.imwrite(os.path.join(trace_dir, f"{fid}_semantic_clean.png"),
                            semantic_frame.astype(np.uint8))

                cv2.imwrite(os.path.join(trace_dir, f"{fid}_mask_road_prior.png"),
                            (b1_debug.get('road_prior', np.zeros_like(semantic_frame, bool)).astype(np.uint8) * 255))
                cv2.imwrite(os.path.join(trace_dir, f"{fid}_mask_sidewalk_prior.png"),
                            (b1_debug.get('sidewalk_prior', np.zeros_like(semantic_frame, bool)).astype(np.uint8) * 255))
                cv2.imwrite(os.path.join(trace_dir, f"{fid}_mask_drivable_prior.png"),
                            (b1_debug.get('drivable_prior', np.zeros_like(semantic_frame, bool)).astype(np.uint8) * 255))
                cv2.imwrite(os.path.join(trace_dir, f"{fid}_mask_anomaly.png"),
                            (b1_debug.get('anomaly_mask', np.zeros_like(semantic_frame, bool)).astype(np.uint8) * 255))
                cv2.imwrite(os.path.join(trace_dir, f"{fid}_mask_fixed_to_road.png"),
                            (b1_debug.get('fixed_to_road', np.zeros_like(semantic_frame, bool)).astype(np.uint8) * 255))
                cv2.imwrite(os.path.join(trace_dir, f"{fid}_mask_fixed_to_sidewalk.png"),
                            (b1_debug.get('fixed_to_sidewalk', np.zeros_like(semantic_frame, bool)).astype(np.uint8) * 255))
                cv2.imwrite(os.path.join(trace_dir, f"{fid}_road_filtered.png"),
                            (road_filtered.astype(np.uint8)))
                print(f"[B1追溯] frame={fid} anomaly={anomaly_cnt} 已保存到 {trace_dir}")
        except Exception as e:
            print(f"[B1追溯] 警告：保存追溯调试图失败: {e}")
        
        self.debug_saver.increment_frame()
        self.frame_counter += 1
        
        # 返回调试信息
        debug_info = {
            'road_core': road_core,
            'sidewalk': sidewalk,
            'road_filtered': road_filtered,
            'sidewalk_filtered': sidewalk_filtered,
            'road_boundary': road_boundary,
            'sidewalk_outer': sidewalk_outer,
            'sidewalk_inner': sidewalk_inner,
            'traffic_islands': traffic_islands,
            'all_road_lines': all_road_lines,
            'b1_debug': b1_debug
        }
        
        return static_risk, debug_info


# ============================================================================
# [6] 动态对象检测器 (Dynamic Object Detector)
# ============================================================================
class DynamicObjectDetector:
    """动态对象检测器 - 封装所有动态对象检测逻辑"""
    
    def __init__(self, carla_world, ego_vehicle, bev_config, dynamic_labels=None, blocking_labels=None):
        self.carla_world = carla_world
        self.ego_vehicle = ego_vehicle
        self.bev_config = bev_config
        self.dynamic_labels = dynamic_labels or DYNAMIC_LABELS
        self.blocking_labels = blocking_labels or {3, 4, 5, 20}  # Building, Wall, Fence, Static
    
    def detect(self, semantic_frame=None):
        """
        基于BEV语义的三层可见性检测
        
        第一层：距离筛选
        第二层：BEV射线追踪遮挡检测（核心）
        第三层：实例分割辅助验证（可选，仅在BEV判定遮挡时启用）
        
        Args:
            semantic_frame: BEV语义帧（必须是原始帧，不能是清理后的）
        
        Returns:
            list: 可见对象列表，每个对象包含 actor 和 visibility_info
        """
        if semantic_frame is None:
            semantic_frame = self._get_bev_semantic_frame()
        
        if semantic_frame is None:
            print("[动态检测] 未获取到语义帧，跳过动态检测")
            return []
        
        # 获取所有动态actor
        actors = []
        actors.extend(self.carla_world.world.get_actors().filter('vehicle.*'))
        actors.extend(self.carla_world.world.get_actors().filter('walker.pedestrian.*'))
        
        ego_transform = self.ego_vehicle.get_transform()
        visible_objects = []
        
        print(f"[动态检测] 开始三层检测，总actor数: {len(actors)}")
        
        # 统计信息
        stats = {
            'total': len(actors),
            'pass_distance': 0,
            'pass_raycast': 0,
            'pass_instance': 0,
            'blocked_by_static': 0,
            'out_of_range': 0
        }
        
        for actor in actors:
            # 跳过自车
            if actor.id == self.ego_vehicle.id:
                continue
            
            # 判断对象类型
            if 'vehicle' in actor.type_id:
                obj_type = 'vehicle'
            elif 'walker' in actor.type_id:
                obj_type = 'pedestrian'
            else:
                continue
            
            # === 第一层：距离筛选 ===
            visibility_result = self._layer1_distance_filter(actor, ego_transform)
            if not visibility_result['visible']:
                stats['out_of_range'] += 1
                continue
            
            stats['pass_distance'] += 1
            
            # === 第二层：BEV射线追踪遮挡检测 ===
            raycast_result = self._layer2_raycast_occlusion(
                actor, ego_transform, semantic_frame
            )
            
            if raycast_result['visible']:
                # BEV判定可见，直接加入列表
                stats['pass_raycast'] += 1
                visible_objects.append({
                    'actor': actor,
                    'type': obj_type,
                    'visibility': raycast_result
                })
            else:
                # BEV判定遮挡，启用实例分割验证
                stats['blocked_by_static'] += 1
                
                # === 第三层：实例分割辅助验证（可选）===
                if VISIBILITY_CONFIG.get('use_instance_verification', False):
                    instance_result = self._layer3_instance_verification(
                        actor, obj_type, ego_transform
                    )
                    
                    if instance_result['visible']:
                        # 实例验证通过（可能是BEV误判）
                        stats['pass_instance'] += 1
                        visible_objects.append({
                            'actor': actor,
                            'type': obj_type,
                            'visibility': instance_result
                        })
        
        # 输出统计
        print(f"[动态检测] 三层检测完成:")
        print(f"  总数: {stats['total']} | 距离过滤: {stats['pass_distance']} | "
              f"射线可见: {stats['pass_raycast']} | 实例验证: {stats['pass_instance']}")
        print(f"  最终可见: {len(visible_objects)} 个对象")
        
        return visible_objects
    
    def _get_bev_semantic_frame(self):
        """获取当前BEV语义分割帧"""
        if hasattr(self.carla_world, 'bev_semantic') and self.carla_world.bev_semantic is not None:
            # 统一语义ID（自动判别CARLA tag vs 内部标签）
            return normalize_bev_semantic_ids(self.carla_world.bev_semantic.copy())
        return None
    
    def remove_dynamic_objects(self, semantic_frame):
        """
        在BEV语义视图中移除所有动态对象
        
        Args:
            semantic_frame: BEV语义帧
        
        Returns:
            tuple: (cleaned_frame, removed_mask) - 清理后的语义帧和被移除的位置掩码
        """
        cleaned_frame, removed_mask, removed_pixels = SemanticOperationUtils.remove_labels(
            semantic_frame, 
            self.dynamic_labels
        )
        
        if removed_pixels > 0:
            print(f"  [动态移除] 移除动态对象，总计{removed_pixels}像素")
        
        return cleaned_frame, removed_mask
    
    # ===== 第一层：距离筛选 =====
    def _layer1_distance_filter(self, actor, ego_transform):
        """第一层：基于3D空间距离过滤"""
        try:
            actor_location = actor.get_transform().location
            ego_x, ego_y, ego_z = CoordinateConverter.world_to_ego(actor_location, ego_transform)
            
            distance = np.sqrt(ego_x**2 + ego_y**2)
            max_distance = VISIBILITY_CONFIG.get('max_distance', 60.0)
            
            if distance > max_distance:
                return {
                    'visible': False,
                    'reason': 'out_of_range',
                    'distance': distance,
                    'layer': 1
                }
            
            return {
                'visible': True,
                'distance': distance,
                'ego_position': (ego_x, ego_y, ego_z),
                'layer': 1
            }
        except Exception as e:
            print(f"[第一层] 距离检查异常 {actor.id}: {e}")
            return {'visible': False, 'reason': 'exception', 'layer': 1}
    
    # ===== 第二层：BEV射线追踪遮挡检测 =====
    def _layer2_raycast_occlusion(self, actor, ego_transform, semantic_frame):
        """
        第二层：BEV射线追踪检测静态障碍物遮挡
        从自车位置向目标物体中心发射射线，检查路径上是否有不可穿越障碍
        """
        try:
            actor_location = actor.get_transform().location
            ego_location = ego_transform.location
            
            # 1. 世界坐标转BEV像素坐标
            ego_x, ego_y, ego_z = CoordinateConverter.world_to_ego(ego_location, ego_transform)
            target_x, target_y, target_z = CoordinateConverter.world_to_ego(actor_location, ego_transform)
            
            # 转BEV网格索引
            ego_bev_x, ego_bev_y = CoordinateConverter.ego_to_bev_indices(0, 0, self.bev_config)
            target_bev_x, target_bev_y = CoordinateConverter.ego_to_bev_indices(target_x, target_y, self.bev_config)
            
            # 2. 边界检查
            if not (0 <= target_bev_x < self.bev_config['width'] and 
                   0 <= target_bev_y < self.bev_config['height']):
                return {
                    'visible': False,
                    'reason': 'out_of_bev',
                    'layer': 2
                }
            
            # 3. Bresenham射线追踪
            ray_pixels = self._bresenham_line(ego_bev_x, ego_bev_y, target_bev_x, target_bev_y)
            
            # 4. 检查射线路径上的语义类别
            blocking_count = 0
            blocking_threshold = VISIBILITY_CONFIG.get('raycast_blocking_threshold', 5)
            
            for px, py in ray_pixels[1:-1]:  # 跳过起点和终点
                if 0 <= px < self.bev_config['width'] and 0 <= py < self.bev_config['height']:
                    label = semantic_frame[py, px]
                    if label in self.blocking_labels:
                        blocking_count += 1
                        
                        # 达到阈值即判定遮挡
                        if blocking_count >= blocking_threshold:
                            return {
                                'visible': False,
                                'reason': 'blocked_by_static',
                                'blocking_count': blocking_count,
                                'ray_length': len(ray_pixels),
                                'layer': 2
                            }
            
            # 未被遮挡
            distance = np.sqrt(target_x**2 + target_y**2)
            return {
                'visible': True,
                'reason': 'raycast_clear',
                'distance': distance,
                'bev_position': (target_bev_x, target_bev_y),
                'ego_position': (target_x, target_y, target_z),
                'blocking_count': blocking_count,
                'ray_length': len(ray_pixels),
                'layer': 2
            }
            
        except Exception as e:
            print(f"[第二层] 射线追踪异常 {actor.id}: {e}")
            import traceback
            traceback.print_exc()
            return {'visible': False, 'reason': 'exception', 'layer': 2}
    
    def _bresenham_line(self, x0, y0, x1, y1):
        """
        Bresenham直线算法生成射线路径像素
        优化：步长采样以提高效率
        """
        pixels = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        
        x, y = x0, y0
        step_count = 0
        sample_interval = VISIBILITY_CONFIG.get('raycast_sample_interval', 2)
        
        while True:
            # 采样间隔控制
            if step_count % sample_interval == 0:
                pixels.append((x, y))
            
            if x == x1 and y == y1:
                break
            
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
            
            step_count += 1
        
        return pixels
    
    # ===== 第三层：实例分割辅助验证 =====
    def _layer3_instance_verification(self, actor, obj_type, ego_transform):
        """
        第三层：实例分割辅助验证（仅在BEV判定遮挡时启用）
        在四个相机中检查对象实例是否可见
        融合规则：任一相机可见即为可见
        """
        try:
            # 检查实例分割数据是否可用
            if not hasattr(self.carla_world, 'camera_instances') or not self.carla_world.camera_instances:
                return {'visible': False, 'reason': 'no_instance_data', 'layer': 3}
            
            actor_id = actor.id
            visible_cameras = []
            
            # 遍历四个相机
            for cam_name in ['front', 'left', 'right', 'rear']:
                if cam_name not in self.carla_world.camera_instances:
                    continue
                
                instance_frame = self.carla_world.camera_instances[cam_name]['array']
                
                # 检查该相机中是否包含目标对象的实例ID
                if self._check_instance_visible_in_camera(actor_id, instance_frame):
                    visible_cameras.append(cam_name)
            
            # 融合规则：任一相机可见即为可见
            if len(visible_cameras) > 0:
                distance = self._get_actor_distance(actor, ego_transform)
                return {
                    'visible': True,
                    'reason': 'instance_verified',
                    'visible_cameras': visible_cameras,
                    'distance': distance,
                    'layer': 3
                }
            else:
                return {
                    'visible': False,
                    'reason': 'instance_not_found',
                    'layer': 3
                }
            
        except Exception as e:
            print(f"[第三层] 实例验证异常 {actor.id}: {e}")
            import traceback
            traceback.print_exc()
            return {'visible': False, 'reason': 'exception', 'layer': 3}
    
    def _check_instance_visible_in_camera(self, actor_id, instance_frame):
        """检查对象实例ID是否在相机实例分割图中可见"""
        unique_ids = np.unique(instance_frame)
        return actor_id in unique_ids
    
    def _get_actor_distance(self, actor, ego_transform):
        """计算actor到自车的距离"""
        actor_location = actor.get_transform().location
        ego_x, ego_y, _ = CoordinateConverter.world_to_ego(actor_location, ego_transform)
        return np.sqrt(ego_x**2 + ego_y**2)


# ============================================================================
# [7] 主协调器类 (Main Coordinator)
# ============================================================================
class BEVSemanticProcessor:
    """BEV语义处理核心类"""
    
    def __init__(self, carla_world, ego_vehicle):
        self.carla_world = carla_world
        self.ego_vehicle = ego_vehicle
        self.bev_config = BEV_CONFIG
        self.static_config = STATIC_RISK_CONFIG
        
        # CARLA语义分割标签映射（完整版本，基于官方文档）
        self.SEMANTIC_LABELS = {
            'Unlabeled': 0,
            'Roads': 1,
            'SideWalks': 2,
            'Building': 3,
            'Wall': 4,
            'Fence': 5,
            'Pole': 6,
            'TrafficLight': 7,
            'TrafficSign': 8,
            'Vegetation': 9,
            'Terrain': 10,
            'Sky': 11,
            'Pedestrian': 12,
            'Rider': 13,
            'Car': 14,
            'Truck': 15,
            'Bus': 16,
            'Train': 17,
            'Motorcycle': 18,
            'Bicycle': 19,
            'Static': 20,
            'Dynamic': 21,
            'Other': 22,
            'Water': 23,
            'RoadLine': 24,
            'Ground': 25,
            'Bridge': 26,
            'RailTrack': 27,
            'GuardRail': 28
        }
        
        # 动态对象类别（完整版本 - 全局统一）
        self.DYNAMIC_LABELS = {12, 13, 14, 15, 16, 17, 18, 19}
        # Pedestrian(12), Rider(13), Car(14), Truck(15), Bus(16), Train(17), Motorcycle(18), Bicycle(19)
        
        self.DYNAMIC_VEHICLE_LABELS = {14, 15, 16, 17, 18, 19}  # Car~Bicycle（保留兼容）
        
        # 不可穿越障碍物类别（射线追踪用）
        self.BLOCKING_LABELS = {3, 4, 5, 20}  # Building, Wall, Fence, Static
        
        # 可穿越类别（用于验证）- 移除Vegetation(9)，因为Foliage图层已卸载
        self.PASSABLE_LABELS = {0, 1, 2, 10, 24, 25}  # Roads, SideWalks, Terrain等
        
        # 初始化静态和动态处理器（职责分离）
        self.static_processor = StaticRiskProcessor(
            bev_config=BEV_CONFIG,
            static_config=STATIC_RISK_CONFIG,
            semantic_labels=self.SEMANTIC_LABELS,
            dynamic_labels=self.DYNAMIC_LABELS
        )
        self.dynamic_detector = DynamicObjectDetector(
            carla_world=carla_world,
            ego_vehicle=ego_vehicle,
            bev_config=BEV_CONFIG,
            dynamic_labels=self.DYNAMIC_LABELS,
            blocking_labels=self.BLOCKING_LABELS
        )
        
        self.frame_counter = 0
    
    def get_bev_semantic_frame(self):
        """获取当前BEV语义分割帧"""
        if hasattr(self.carla_world, 'bev_semantic') and self.carla_world.bev_semantic is not None:
            # 统一语义ID（自动判别CARLA tag vs 内部标签）
            return normalize_bev_semantic_ids(self.carla_world.bev_semantic.copy())
        return None
    
    def process_frame(self):
        """
        统一的帧处理入口：协调静态和动态处理器
        
        执行顺序（关键）：
        1. 获取原始BEV语义帧
        2. 使用原始帧检测动态对象（动态检测器）
        3. 从原始帧移除动态对象 → 得到静态帧
        4. 基于静态帧计算静态风险（静态处理器）
        
        Returns:
            tuple: (dynamic_objects_list, static_risk_matrix)
        """
        # 1. 获取同一 frame_id 的语义与深度（强对齐，避免错位导致高度过滤无效/边缘伪影）
        depth_frame = None
        semantic_frame_raw = None
        frame_id = None
        if hasattr(self.carla_world, 'get_bev_semantic_depth_pair'):
            sem_raw, dep_raw, fid = self.carla_world.get_bev_semantic_depth_pair()
            if sem_raw is None or dep_raw is None:
                # 打印一次错位信息，便于你确认是否存在不同步
                if not hasattr(self, '_bev_pair_miss_logged'):
                    self._bev_pair_miss_logged = True
                    sem_f = getattr(self.carla_world, 'bev_semantic_frame', None)
                    dep_f = getattr(self.carla_world, 'bev_depth_frame', None)
                    print(f"[BEV同步] 未找到同帧语义+深度对齐数据（semantic_frame={sem_f}, depth_frame={dep_f}），将跳过当前帧")
                return [], None
            frame_id = fid
            depth_frame = dep_raw
            # 语义ID归一化（自动判别CARLA tag vs 内部标签）
            semantic_frame_raw = normalize_bev_semantic_ids(sem_raw)
        else:
            # 兼容旧路径（不保证同帧）
            semantic_frame_raw = self.get_bev_semantic_frame()
            depth_frame = getattr(self.carla_world, 'bev_depth', None)

        if semantic_frame_raw is None:
            return [], None

        # 1.1 关键日志：首帧打印深度与语义基本统计，便于你确认高度过滤链路是否真实工作
        if depth_frame is not None and not hasattr(self, '_bev_depth_sem_stats_logged'):
            self._bev_depth_sem_stats_logged = True
            try:
                print(f"[BEV输入] frame={frame_id} depth(min/med/max)={float(depth_frame.min()):.2f}/{float(np.median(depth_frame)):.2f}/{float(depth_frame.max()):.2f} m")
                uniq = np.unique(semantic_frame_raw)
                print(f"[BEV输入] semantic unique labels={len(uniq)} sample={uniq[:20].tolist()}")
            except Exception:
                pass
        
        # 2. 使用原始帧检测动态对象（动态检测器）
        dynamic_objects = self.dynamic_detector.detect(semantic_frame_raw)
        
        # 3. 从原始帧移除动态对象，获取移除掩码
        semantic_frame_static, dynamic_objects_mask = self.dynamic_detector.remove_dynamic_objects(semantic_frame_raw)
        
        # 4. 计算静态风险场（已回归稳定版，包含高度过滤逻辑）
        visibility_mask = None
        static_risk, static_debug = self.static_processor.process(
            semantic_frame=semantic_frame_static,
            depth_frame=depth_frame,
            dynamic_objects_mask=dynamic_objects_mask,
            frame_id=str(frame_id).zfill(6) if frame_id is not None else None
        )
        
        self.frame_counter += 1
        return dynamic_objects, static_risk, visibility_mask
        """
        对象清晰化处理：使用连通域分析去除小噪点，避免边界粘连
        
        处理策略：
        1. 对每个语义类别进行连通域分析
        2. 去除面积过小的连通域（噪点）
        3. 保持对象边界清晰，不使用形态学操作
        
        Args:
            semantic_frame: BEV语义帧
        
        Returns:
            clarified_frame: 清晰化后的语义帧
        """
        clarified_frame = semantic_frame.copy()
        
        # 需要清晰化的语义类别（排除Roads、RoadLine和Vegetation，Vegetation已卸载）
        CLARIFY_LABELS = {2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 28}
        # SideWalks, Building, Wall, Fence, Pole, TrafficLight, TrafficSign, Terrain
        # Pedestrian, Rider, Car, Truck, Bus, Train, Motorcycle, Bicycle, Static, GuardRail
        # 注意：Vegetation(9)已排除，因为Foliage图层已卸载
        
        removed_noise_count = 0
        
        for label_id in CLARIFY_LABELS:
            mask = (semantic_frame == label_id).astype(np.uint8) * 255
            
            if np.sum(mask) == 0:
                continue
            
            # 连通域分析
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            
            if num_labels <= 1:
                continue
            
            # 计算面积阈值：去除小于平均面积5%的连通域（噪点）- 更激进的清晰化
            areas = stats[1:, cv2.CC_STAT_AREA]  # 跳过背景
            if len(areas) == 0:
                continue
            
            mean_area = np.mean(areas)
            min_area = max(3, int(mean_area * 0.05))  # 最小面积阈值（从10%降到5%，更激进）
            
            # 去除小连通域
            noise_mask = np.zeros_like(mask, dtype=bool)
            for label_idx in range(1, num_labels):
                area = stats[label_idx, cv2.CC_STAT_AREA]
                if area < min_area:
                    noise_mask[labels == label_idx] = True
                    removed_noise_count += area
            
            # 将噪点区域设置为Unlabeled(0)
            clarified_frame[noise_mask] = 0
        
        # 额外处理：对RoadLine进行清晰化（去除小噪点，提高过滤成功率）
        roadline_mask = (semantic_frame == 24).astype(np.uint8) * 255
        if np.sum(roadline_mask) > 0:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roadline_mask, connectivity=8)
            if num_labels > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                if len(areas) > 0:
                    mean_area = np.mean(areas)
                    min_area_roadline = max(5, int(mean_area * 0.05))  # RoadLine的最小面积阈值
                    
                    for label_idx in range(1, num_labels):
                        area = stats[label_idx, cv2.CC_STAT_AREA]
                        if area < min_area_roadline:
                            clarified_frame[labels == label_idx] = 0  # 删除小噪点
                            removed_noise_count += area
        
        if removed_noise_count > 0:
            print(f"  [对象清晰化] 去除{removed_noise_count}像素的小噪点，保持边界清晰")
        
        return clarified_frame
    
    def _filter_grid_lines(self, semantic_frame):
        """
        在原始语义图像上检测并去除网格状禁停区
        
        网格线特征：
        - 短线段/小矩形
        - 在矩形区域内纵横交错，形成密集网格
        - 必须在形态学操作之前处理，保持几何特征鲜明
        
        Args:
            semantic_frame: 原始BEV语义帧（未经过形态学操作）
        
        Returns:
            filtered_frame: 过滤后的语义帧
        """
        filtered_frame = semantic_frame.copy()
        
        # 提取RoadLine语义（24）
        roadline_mask = (semantic_frame == 24).astype(np.uint8) * 255
        
        if np.sum(roadline_mask) == 0:
            return filtered_frame
        
        # 提取Roads掩码（用于判断是否在可行驶车道内）
        roads_mask = (semantic_frame == 1).astype(bool)
        
        if np.sum(roads_mask) == 0:
            return filtered_frame
        
        # 只处理在可行驶车道内的RoadLine
        roadline_on_road = cv2.bitwise_and(roadline_mask, (roads_mask.astype(np.uint8) * 255))
        
        if np.sum(roadline_on_road) == 0:
            return filtered_frame
        
        # 连通域分析：找到所有独立的RoadLine区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roadline_on_road, connectivity=8)
        
        remove_mask = np.zeros_like(roadline_on_road, dtype=bool)
        
        for label_id in range(1, num_labels):  # 跳过背景（label=0）
            # 提取当前连通域
            component_mask = (labels == label_id)
            component_area = stats[label_id, cv2.CC_STAT_AREA]
            
            if component_area < 10:  # 太小的区域直接删除
                remove_mask[component_mask] = True
                continue
            
            # 获取边界框
            x = stats[label_id, cv2.CC_STAT_LEFT]
            y = stats[label_id, cv2.CC_STAT_TOP]
            w = stats[label_id, cv2.CC_STAT_WIDTH]
            h = stats[label_id, cv2.CC_STAT_HEIGHT]
            
            # 特征1：短线段/小矩形检测
            # 网格线通常是短线段或小矩形
            is_small_rect = component_area < 500 and w < 50 and h < 50
            
            # 特征2：网格模式检测（纵横交错）
            # 在局部区域内检测水平和垂直方向的线条
            roi = component_mask[y:y+h, x:x+w].astype(np.uint8) * 255
            if roi.shape[0] > 0 and roi.shape[1] > 0:
                # 水平投影：检测水平线条
                horizontal_proj = np.sum(roi, axis=1)
                horizontal_lines = np.sum(horizontal_proj > np.mean(horizontal_proj) * 0.3)
                
                # 垂直投影：检测垂直线条
                vertical_proj = np.sum(roi, axis=0)
                vertical_lines = np.sum(vertical_proj > np.mean(vertical_proj) * 0.3)
                
                # 网格特征：同时存在水平和垂直线条，且数量较多
                has_grid_pattern = horizontal_lines >= 3 and vertical_lines >= 3
                
                # 特征3：密集性检测
                # 计算线条密度（线条像素数/总区域面积）
                line_density = component_area / max(w * h, 1)
                is_dense = line_density > 0.3  # 密度较高
                
                # 特征4：纵横交错检测
                # 使用Hough线变换检测水平和垂直线
                lines = cv2.HoughLinesP(roi, 1, np.pi/180, threshold=5, minLineLength=5, maxLineGap=2)
                if lines is not None and len(lines) > 0:
                    # 计算线条方向
                    horizontal_count = 0
                    vertical_count = 0
                    for line in lines:
                        x1, y1, x2, y2 = line[0]
                        dx = abs(x2 - x1)
                        dy = abs(y2 - y1)
                        if dx > dy * 2:  # 水平线
                            horizontal_count += 1
                        elif dy > dx * 2:  # 垂直线
                            vertical_count += 1
                    
                    # 网格模式：同时有水平和垂直线条
                    has_crossing_lines = horizontal_count >= 2 and vertical_count >= 2
                else:
                    has_crossing_lines = False
            else:
                has_grid_pattern = False
                is_dense = False
                has_crossing_lines = False
            
            # 分类决策：网格状禁停区
            is_grid_line = (is_small_rect or has_grid_pattern) and (is_dense or has_crossing_lines)
            
            if is_grid_line:
                # 删除网格区域内部
                remove_mask[component_mask] = True
                
                # 关键修复：删除网格区域的外部边界线
                # 1. 找到网格区域的外轮廓
                component_uint8 = (component_mask.astype(np.uint8) * 255)
                contours, _ = cv2.findContours(component_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                # 2. 创建轮廓边界掩码
                boundary_mask = np.zeros_like(roadline_on_road, dtype=bool)
                for contour in contours:
                    # 绘制轮廓边界（厚度1）
                    cv2.drawContours(boundary_mask.astype(np.uint8) * 255, [contour], -1, 255, thickness=1)
                
                # 3. 删除轮廓边界（但保留内部已删除的部分）
                boundary_mask = boundary_mask.astype(bool)
                remove_mask[boundary_mask] = True
                
                # 4. 使用更强的膨胀确保边界线被完全去除（从3x3单次改为5x5多次）
                if np.sum(boundary_mask) > 0:
                    boundary_uint8 = (boundary_mask.astype(np.uint8) * 255)
                    kernel_expand = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))  # 增大核尺寸
                    boundary_expanded = cv2.dilate(boundary_uint8, kernel_expand, iterations=2)  # 增加迭代次数
                    remove_mask[boundary_expanded > 0] = True
                    
                    # 5. 二次膨胀：确保完全去除边界线残留
                    boundary_expanded2 = cv2.dilate(boundary_expanded, kernel_expand, iterations=1)
                    remove_mask[boundary_expanded2 > 0] = True
                
                print(f"  [网格线过滤] 删除网格状禁停区: 面积={component_area}, 尺寸={w}x{h}, "
                      f"网格模式={has_grid_pattern}, 密度={line_density:.2f}, 交叉={has_crossing_lines}")
        
        # 应用删除掩码
        filtered_frame[remove_mask] = 1  # 将删除的RoadLine替换为Roads
        
        removed_pixels = np.sum(remove_mask)
        if removed_pixels > 0:
            print(f"  [网格线过滤] 删除{removed_pixels}像素（网格状禁停区+边界线）")
        
        return filtered_frame
    
    def _filter_lane_markings_and_arrows(self, semantic_frame):
        """
        基于几何特征过滤车道标线：区分斑马线、虚线、停车线、箭头
        
        几何特征检测：
        1. 斑马线：规律条纹模式（投影分析）、特定长宽比、水平方向
        2. 道路虚线：不连续性、沿车道方向、细长形状
        3. 停车等待线：粗度检测、垂直道路方向、在斑马线附近
        4. 箭头：小面积、不规则形状
        
        Args:
            semantic_frame: BEV语义帧
        
        Returns:
            filtered_frame: 过滤后的语义帧
        """
        filtered_frame = semantic_frame.copy()
        
        # 提取RoadLine语义（24）
        roadline_mask = (semantic_frame == 24).astype(np.uint8) * 255
        
        if np.sum(roadline_mask) == 0:
            return filtered_frame
        
        # 提取Roads掩码（用于判断是否在可行驶车道内）
        roads_mask = (semantic_frame == 1).astype(bool)
        
        if np.sum(roads_mask) == 0:
            return filtered_frame
        
        # 只处理在可行驶车道内的RoadLine
        roadline_on_road = cv2.bitwise_and(roadline_mask, (roads_mask.astype(np.uint8) * 255))
        
        if np.sum(roadline_on_road) == 0:
            return filtered_frame
        
        # 连通域分析：找到所有独立的RoadLine区域
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roadline_on_road, connectivity=8)
        
        remove_mask = np.zeros_like(roadline_on_road, dtype=bool)
        
        for label_id in range(1, num_labels):  # 跳过背景（label=0）
            # 提取当前连通域
            component_mask = (labels == label_id)
            component_area = stats[label_id, cv2.CC_STAT_AREA]
            
            if component_area < 10:  # 太小的区域直接删除
                remove_mask[component_mask] = True
                continue
            
            # 获取边界框
            x = stats[label_id, cv2.CC_STAT_LEFT]
            y = stats[label_id, cv2.CC_STAT_TOP]
            w = stats[label_id, cv2.CC_STAT_WIDTH]
            h = stats[label_id, cv2.CC_STAT_HEIGHT]
            
            # 特征1：长宽比和方向
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            is_horizontal = w > h * 1.5  # 水平方向
            is_vertical = h > w * 1.5    # 垂直方向
            
            # 特征2：粗度检测（使用形态学操作）
            component_uint8 = (component_mask.astype(np.uint8) * 255)
            # 测量线条宽度：使用腐蚀操作
            kernel_thin = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            eroded = cv2.erode(component_uint8, kernel_thin, iterations=1)
            thickness = np.sum(component_uint8 > 0) - np.sum(eroded > 0)
            avg_thickness = thickness / max(component_area, 1) if component_area > 0 else 0
            is_thick = avg_thickness > 0.2  # 较粗的线条（停车线特征）- 降低阈值（从0.3降到0.2）
            
            # 特征3：规律条纹检测（斑马线特征）
            # 在水平方向上投影，检测周期性
            roi = component_mask[y:y+h, x:x+w].astype(np.uint8)
            if roi.shape[0] > 0 and roi.shape[1] > 0:
                # 水平投影（每行的像素数）
                horizontal_proj = np.sum(roi, axis=1)
                # 检测周期性：计算投影的方差和峰值数量
                proj_variance = np.var(horizontal_proj)
                proj_peaks = len([i for i in range(1, len(horizontal_proj)-1) 
                                 if horizontal_proj[i] > horizontal_proj[i-1] and 
                                    horizontal_proj[i] > horizontal_proj[i+1] and
                                    horizontal_proj[i] > np.mean(horizontal_proj) * 0.5])
                # 放宽条件：降低峰值数量要求（从3降到2），降低方差阈值（从0.3降到0.2）
                has_stripe_pattern = proj_peaks >= 2 and proj_variance > np.mean(horizontal_proj) * 0.2
            else:
                has_stripe_pattern = False
            
            # 特征4：连续性检测（虚线特征）
            # 使用距离变换检测线条的连续性（替代骨架化，更稳定）
            # 计算连通域的最小外接矩形面积与区域面积的比值
            contours, _ = cv2.findContours(component_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) > 0:
                # 计算所有轮廓的总长度
                total_perimeter = sum(cv2.arcLength(cont, True) for cont in contours)
                # 计算填充度：面积/（周长*平均宽度）
                avg_width = component_area / max(total_perimeter, 1) if total_perimeter > 0 else 0
                # 虚线通常有较大的周长/面积比（不连续导致）
                continuity_ratio = component_area / max(total_perimeter * avg_width, 1) if avg_width > 0 else 0
                # 进一步放宽条件：降低连续性阈值（从0.3降到0.25），降低轮廓数量要求（从2降到1）
                is_discontinuous = continuity_ratio < 0.25 or len(contours) > 1  # 不连续（虚线特征）
            else:
                is_discontinuous = False
            
            # 特征5：位置检测（停车线在斑马线附近）
            # 检查周围是否有其他RoadLine（可能是斑马线）
            expanded_mask = cv2.dilate(component_uint8, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)), iterations=1)
            nearby_roadlines = np.sum((semantic_frame == 24) & (expanded_mask > 0) & ~component_mask)
            near_crosswalk = nearby_roadlines > component_area * 2  # 附近有大量RoadLine（可能是斑马线）
            
            # 分类决策（进一步放宽条件，提高过滤成功率）
            # 斑马线：降低长宽比要求（从2.0降到1.5）
            is_zebra_crossing = has_stripe_pattern and is_horizontal and aspect_ratio > 1.5
            # 虚线：进一步降低长宽比要求（从2.5降到2.0），降低连续性阈值（从0.3降到0.25），降低轮廓数量要求（从2降到1）
            is_dashed_line = (is_discontinuous or len(contours) > 1) and (is_horizontal or aspect_ratio > 2.0) and not is_thick
            # 停车线：放宽垂直方向要求
            is_stop_line = is_thick and (is_vertical or (h > w * 1.2)) and near_crosswalk
            # 箭头识别：使用形状匹配提高准确性
            is_arrow = False
            if component_area < 500 and aspect_ratio < 3.5 and not is_horizontal and not is_vertical:
                # 方法1：基于几何特征（原有方法）
                is_arrow_geometric = component_area < 400 and aspect_ratio < 3.0
                
                # 方法2：基于形状匹配（Hu矩）
                if len(contours) > 0:
                    # 计算Hu矩（形状描述符）
                    moments = cv2.moments(contours[0])
                    if moments['m00'] > 0:
                        hu_moments = cv2.HuMoments(moments).flatten()
                        # 箭头特征：Hu矩的某些值较大（形状不规则）
                        # 计算形状复杂度：使用轮廓的凸包面积比
                        hull = cv2.convexHull(contours[0])
                        hull_area = cv2.contourArea(hull)
                        if hull_area > 0:
                            solidity = component_area / hull_area  # 实心度
                            # 箭头通常实心度较低（形状不规则）
                            is_arrow_shape = solidity < 0.7 and component_area < 400
                        else:
                            is_arrow_shape = False
                    else:
                        is_arrow_shape = False
                    
                    # 方法3：轮廓匹配（使用matchShapes）
                    # 创建一个简单的箭头模板轮廓（三角形）
                    arrow_template = np.array([[0, 0], [10, 5], [0, 10], [2, 5]], dtype=np.int32)
                    if len(contours[0]) >= 3:
                        match_score = cv2.matchShapes(contours[0], arrow_template, cv2.CONTOURS_MATCH_I2, 0)
                        # 匹配分数越低，形状越相似
                        is_arrow_match = match_score < 2.0 and component_area < 400
                    else:
                        is_arrow_match = False
                else:
                    is_arrow_shape = False
                    is_arrow_match = False
                
                # 综合判断：满足任一条件即可
                is_arrow = is_arrow_geometric or is_arrow_shape or is_arrow_match
            
            # 删除：斑马线、虚线、停车线、箭头
            if is_zebra_crossing or is_dashed_line or is_stop_line or is_arrow:
                remove_mask[component_mask] = True
                label_type = []
                if is_zebra_crossing: label_type.append("斑马线")
                if is_dashed_line: label_type.append("虚线")
                if is_stop_line: label_type.append("停车线")
                if is_arrow: label_type.append("箭头")
                
                # 关键修复：对所有需要删除的图形（斑马线、虚线、停车线、箭头）都删除其外部边界轮廓线
                # 统一处理边界删除逻辑
                component_uint8 = (component_mask.astype(np.uint8) * 255)
                boundary_contours, _ = cv2.findContours(component_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if len(boundary_contours) > 0:
                    # 1. 创建轮廓边界掩码
                    boundary_mask = np.zeros_like(roadline_on_road, dtype=bool)
                    for contour in boundary_contours:
                        # 绘制轮廓边界（厚度1）
                        cv2.drawContours(boundary_mask.astype(np.uint8) * 255, [contour], -1, 255, thickness=1)
                    
                    # 2. 删除轮廓边界（但保留内部已删除的部分）
                    boundary_mask = boundary_mask.astype(bool)
                    remove_mask[boundary_mask] = True
                    
                    # 3. 使用更强的膨胀确保边界线被完全去除（5x5核，多次迭代）
                    if np.sum(boundary_mask) > 0:
                        boundary_uint8 = (boundary_mask.astype(np.uint8) * 255)
                        kernel_expand = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))  # 增大核尺寸
                        boundary_expanded = cv2.dilate(boundary_uint8, kernel_expand, iterations=2)  # 增加迭代次数
                        remove_mask[boundary_expanded > 0] = True
                        
                        # 4. 二次膨胀：确保完全去除边界线残留
                        boundary_expanded2 = cv2.dilate(boundary_expanded, kernel_expand, iterations=1)
                        remove_mask[boundary_expanded2 > 0] = True
                
                print(f"  [标线过滤] 删除{'+'.join(label_type)}: 面积={component_area}, 长宽比={aspect_ratio:.1f}, "
                      f"粗度={avg_thickness:.2f}, 条纹={has_stripe_pattern}, 不连续={is_discontinuous}")
        
        # 应用删除掩码
        filtered_frame[remove_mask] = 1  # 将删除的RoadLine替换为Roads
        
        removed_pixels = np.sum(remove_mask)
        if removed_pixels > 0:
            print(f"  [车道标线过滤-几何特征] 删除{removed_pixels}像素（斑马线/虚线/停车线/箭头）")
        
        # 二次过滤：检查是否有残留的RoadLine（可能是边界线残留）
        # 对剩余的RoadLine进行连通域分析，如果面积很小且形状不规则，可能是残留边界
        remaining_roadline = (filtered_frame == 24) & (roads_mask)
        if np.sum(remaining_roadline) > 0:
            remaining_uint8 = (remaining_roadline.astype(np.uint8) * 255)
            num_labels_remaining, labels_remaining, stats_remaining, _ = cv2.connectedComponentsWithStats(remaining_uint8, connectivity=8)
            
            additional_removed = 0
            for label_id in range(1, num_labels_remaining):
                area_remaining = stats_remaining[label_id, cv2.CC_STAT_AREA]
                w_remaining = stats_remaining[label_id, cv2.CC_STAT_WIDTH]
                h_remaining = stats_remaining[label_id, cv2.CC_STAT_HEIGHT]
                
                # 如果面积很小（可能是残留边界线），直接删除
                if area_remaining < 20 or (w_remaining < 5 and h_remaining < 5):
                    component_mask_remaining = (labels_remaining == label_id)
                    filtered_frame[component_mask_remaining] = 1  # 替换为Roads
                    additional_removed += np.sum(component_mask_remaining)
            
            if additional_removed > 0:
                print(f"  [车道标线过滤-二次清理] 额外删除{additional_removed}像素（残留边界线）")
        
        return filtered_frame
    
    def _create_graded_road_mask(self, semantic_frame):
        """
        创建分级道路掩码
        
        Returns:
            road_core: Roads掩码 (255/0)
            sidewalk: SideWalks掩码 (255/0)
            combined: 合并掩码 (255/0)
        """
        road_label = self.SEMANTIC_LABELS['Roads']
        sidewalk_label = self.SEMANTIC_LABELS['SideWalks']
        
        # 1. 核心可行驶车道（Roads）
        road_core = (semantic_frame == road_label).astype(np.uint8) * 255
        
        # 2. 人行道（SideWalks）
        sidewalk = (semantic_frame == sidewalk_label).astype(np.uint8) * 255
        
        # 3. 合并可通行区域
        combined = cv2.bitwise_or(road_core, sidewalk)
        
        # 统计信息
        road_pixels = np.sum(road_core > 0)
        sidewalk_pixels = np.sum(sidewalk > 0)
        total_pixels = semantic_frame.size
        
        print(f"[掩码生成] Roads像素: {road_pixels} ({road_pixels/total_pixels*100:.1f}%), "
              f"SideWalks像素: {sidewalk_pixels} ({sidewalk_pixels/total_pixels*100:.1f}%)")
        
        return road_core, sidewalk, combined
    
    def _fill_holes_in_road(self, road_mask):
        """
        填补道路中的孔洞（车辆、静态障碍物造成）
        
        策略：
        1. 大核形态学闭运算
        2. 轮廓填充（更彻底）
        """
        # 1. 强力闭运算填补孔洞
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        filled = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel_large, iterations=2)
        
        # 2. 轮廓填充 - 填充内部所有孔洞
        contours, hierarchy = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 创建完全填充的掩码
        filled_mask = np.zeros_like(road_mask)
        cv2.drawContours(filled_mask, contours, -1, 255, thickness=cv2.FILLED)
        
        # 统计填补的像素
        holes_filled = np.sum(filled_mask > 0) - np.sum(road_mask > 0)
        if holes_filled > 0:
            print(f"[孔洞填充] 填补了 {holes_filled} 个像素")
        
        return filled_mask
    
    def _process_road_regions(self, road_mask, min_area_ratio=0.01):
        """
        处理分离的道路区域（如交叉口）
        
        Args:
            min_area_ratio: 保留的最小区域占比（相对于最大区域）
        
        Returns:
            过滤后的道路掩码
        """
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            road_mask, connectivity=8
        )
        
        if num_labels <= 1:
            return road_mask
        
        # 获取每个区域的面积
        areas = stats[1:, cv2.CC_STAT_AREA]  # 跳过背景
        max_area = np.max(areas)
        min_area = max_area * min_area_ratio
        
        # 保留满足条件的区域
        filtered_mask = np.zeros_like(road_mask)
        kept_regions = 0
        
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                filtered_mask[labels == i] = 255
                kept_regions += 1
        
        print(f"[区域过滤] 总共 {num_labels-1} 个区域，保留 {kept_regions} 个")
        
        return filtered_mask
    
    def _detect_traffic_islands_robust(self, road_mask, semantic_frame):
        """
        鲁棒的交通安全岛检测（多重验证机制）
        
        验证机制：
        1. 几何验证：检测Roads内部的孔洞
        2. 语义验证：检查孔洞内的语义标签
        3. 形态验证：检查孔洞的形状、大小
        4. 包围验证：确认被道路包围
        
        Args:
            road_mask: Roads掩码
            semantic_frame: BEV语义帧
        
        Returns:
            islands_mask: 交通安全岛掩码（平滑边缘）
        """
        # 第1步：检测Roads内部的所有孔洞
        contours, hierarchy = cv2.findContours(road_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        
        # hierarchy[0][i] = [next, previous, first_child, parent]
        # parent >= 0 表示是孔洞（内轮廓）
        hole_contours = []
        if hierarchy is not None:
            for i, h in enumerate(hierarchy[0]):
                if h[3] >= 0:  # 有父轮廓 = 是孔洞
                    hole_contours.append(contours[i])
        
        print(f"[安全岛检测] 检测到 {len(hole_contours)} 个孔洞候选")
        
        if len(hole_contours) == 0:
            return np.zeros_like(road_mask)
        
        # 第2步：逐个验证孔洞
        valid_islands = []
        
        for idx, contour in enumerate(hole_contours):
            # 创建孔洞掩码
            hole_mask = np.zeros_like(road_mask)
            cv2.drawContours(hole_mask, [contour], -1, 255, thickness=cv2.FILLED)
            
            # === 验证1：面积检查 ===
            area = cv2.contourArea(contour)
            if area < 100 or area > 10000:  # 过小或过大
                continue
            
            # === 验证2：形态检查（长宽比） ===
            rect = cv2.minAreaRect(contour)
            width, height = rect[1]
            if width == 0 or height == 0:
                continue
            
            aspect_ratio = max(width, height) / min(width, height)
            
            # 检查圆度（用于识别圆形导流岛）
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            
            # 形态判断：细长的分隔岛 或 圆形的导流岛
            is_elongated = aspect_ratio >= 1.5
            is_circular = circularity >= 0.5
            
            if not (is_elongated or is_circular):
                continue
            
            # === 验证3：语义检查 ===
            # 获取孔洞内的语义标签
            hole_semantics = semantic_frame[hole_mask > 0]
            
            if len(hole_semantics) == 0:
                continue
            
            # 统计语义分布
            unique_labels, counts = np.unique(hole_semantics, return_counts=True)
            semantic_dist = dict(zip(unique_labels, counts))
            
            # 定义安全岛常见语义（移除Vegetation(9)，因为Foliage图层已卸载）
            island_semantics = {10, 6, 20, 5, 28}  # Terrain, Pole, Static, Fence, GuardRail
            # 定义排除语义（车辆、未标注）
            exclude_semantics = {0, 14, 15, 16, 17, 18, 19}  # Unlabeled, Car, Truck, Bus, Train, Motorcycle, Bicycle
            
            # 计算安全岛语义占比
            island_pixels = sum(counts[i] for i, label in enumerate(unique_labels) if label in island_semantics)
            exclude_pixels = sum(counts[i] for i, label in enumerate(unique_labels) if label in exclude_semantics)
            total_pixels = len(hole_semantics)
            
            island_ratio = island_pixels / total_pixels if total_pixels > 0 else 0
            exclude_ratio = exclude_pixels / total_pixels if total_pixels > 0 else 0
            
            # 语义验证规则
            if exclude_ratio > 0.3:  # 超过30%是排除语义（很可能是车辆）
                print(f"  孔洞{idx}: 排除（车辆占比{exclude_ratio*100:.1f}%）")
                continue
            
            if island_ratio < 0.2 and area > 500:  # 大孔洞但安全岛语义不足
                print(f"  孔洞{idx}: 排除（安全岛语义不足{island_ratio*100:.1f}%）")
                continue
            
            # === 验证4：被道路包围检查 ===
            # 膨胀孔洞，检查膨胀后的边缘是否都在Roads上
            dilated_hole = cv2.dilate(hole_mask, np.ones((5, 5), np.uint8), iterations=1)
            boundary_ring = cv2.subtract(dilated_hole, hole_mask)
            
            # 边缘像素中，有多少在Roads上
            boundary_pixels = boundary_ring > 0
            road_pixels = road_mask > 0
            surrounded_pixels = np.sum(boundary_pixels & road_pixels)
            total_boundary_pixels = np.sum(boundary_pixels)
            
            surrounded_ratio = surrounded_pixels / total_boundary_pixels if total_boundary_pixels > 0 else 0
            
            if surrounded_ratio < 0.7:  # 少于70%被道路包围
                print(f"  孔洞{idx}: 排除（道路包围度{surrounded_ratio*100:.1f}%）")
                continue
            
            # === 验证通过 ===
            print(f"  孔洞{idx}: ✓ 安全岛（面积={area:.0f}, 长宽比={aspect_ratio:.1f}, "
                  f"圆度={circularity:.2f}, 安全岛语义={island_ratio*100:.1f}%, 包围度={surrounded_ratio*100:.1f}%）")
            
            valid_islands.append(contour)
        
        # 第3步：生成平滑的安全岛掩码
        islands_mask = np.zeros_like(road_mask)
        
        if len(valid_islands) > 0:
            # 绘制安全岛
            cv2.drawContours(islands_mask, valid_islands, -1, 255, thickness=cv2.FILLED)
            
            # 平滑边缘（与车道边缘线类似）
            # 方法1：形态学闭运算
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            islands_mask = cv2.morphologyEx(islands_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
            
            # 方法2：高斯模糊 + 阈值化（产生平滑边缘）
            islands_blurred = cv2.GaussianBlur(islands_mask, (5, 5), 1.0)
            _, islands_mask = cv2.threshold(islands_blurred, 127, 255, cv2.THRESH_BINARY)
        
        print(f"[安全岛检测] 最终识别 {len(valid_islands)} 个交通安全岛")
        
        return islands_mask
    
    def _extract_precise_boundaries(self, road_mask, sidewalk_mask, boundary_width=4):
        """
        提取精确边界线（3-5像素宽）
        
        Args:
            road_mask: Roads掩码
            sidewalk_mask: SideWalks掩码
            boundary_width: 边界宽度（默认4像素）
        
        Returns:
            road_boundary: Roads外边界掩码
            sidewalk_outer: SideWalks外边界掩码
            sidewalk_inner: SideWalks内边界掩码（与Roads接壤）
        """
        # 1. Roads外边界（与非道路区域接壤）
        # 使用形态学膨胀-减法获取边界
        kernel_small = np.ones((3, 3), np.uint8)
        road_dilated = cv2.dilate(road_mask, kernel_small, iterations=1)
        road_boundary = cv2.subtract(road_dilated, road_mask)
        
        # 调整边界宽度到指定像素
        if boundary_width > 2:
            kernel_width = np.ones((boundary_width, boundary_width), np.uint8)
            road_boundary = cv2.dilate(road_boundary, kernel_width, iterations=1)
            # 细化边界，保持精确宽度
            kernel_thin = np.ones((2, 2), np.uint8)
            road_boundary = cv2.erode(road_boundary, kernel_thin, iterations=1)
        
        # 2. SideWalks外边界（与非道路区域接壤）
        sidewalk_dilated = cv2.dilate(sidewalk_mask, kernel_small, iterations=1)
        sidewalk_outer = cv2.subtract(sidewalk_dilated, sidewalk_mask)
        
        if boundary_width > 2:
            kernel_width = np.ones((boundary_width, boundary_width), np.uint8)
            sidewalk_outer = cv2.dilate(sidewalk_outer, kernel_width, iterations=1)
            sidewalk_outer = cv2.erode(sidewalk_outer, kernel_thin, iterations=1)
        
        # 3. SideWalks内边界（与Roads接壤）
        # 找到SideWalks和Roads的接触区域
        sidewalk_dilated_inner = cv2.dilate(sidewalk_mask, kernel_small, iterations=1)
        sidewalk_inner = cv2.bitwise_and(sidewalk_dilated_inner, road_mask)
        
        if boundary_width > 2:
            kernel_width = np.ones((boundary_width, boundary_width), np.uint8)
            sidewalk_inner = cv2.dilate(sidewalk_inner, kernel_width, iterations=1)
            # 确保内边界不超出Roads范围
            sidewalk_inner = cv2.bitwise_and(sidewalk_inner, road_mask)
        
        # 4. 精化道路边界：腐蚀去噪、平滑、补全空洞
        road_boundary = self._refine_road_boundary(road_boundary)
        
        print(f"[边界提取] Roads边界: {np.sum(road_boundary>0)}px, "
              f"SideWalks外边界: {np.sum(sidewalk_outer>0)}px, "
              f"SideWalks内边界: {np.sum(sidewalk_inner>0)}px (宽度={boundary_width}px)")
        
        return road_boundary, sidewalk_outer, sidewalk_inner
    
    def _refine_road_boundary(self, road_boundary):
        """
        精化道路边界：使用轮廓填充补全空洞，避免过度形态学操作导致边界粘连
        
        Args:
            road_boundary: 原始道路边界掩码
        
        Returns:
            refined_boundary: 精化后的边界掩码
        """
        if np.sum(road_boundary) == 0:
            return road_boundary
        
        # 1. 使用轮廓填充补全空洞（替代形态学操作）
        contours, _ = cv2.findContours(road_boundary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            # 填充所有轮廓（补全空洞）
            filled = np.zeros_like(road_boundary)
            cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
            
            # 2. 提取边界（使用轻微膨胀-减法，保持边界清晰）
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            filled_dilated = cv2.dilate(filled, kernel_dilate, iterations=1)
            refined_boundary = cv2.subtract(filled_dilated, filled)
            
            # 3. 轻微平滑（仅使用高斯模糊，不使用形态学操作）
            blurred = cv2.GaussianBlur(refined_boundary, (3, 3), 0.5)
            _, refined_boundary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
        else:
            refined_boundary = road_boundary
        
        pixels_before = np.sum(road_boundary > 0)
        pixels_after = np.sum(refined_boundary > 0)
        if pixels_before != pixels_after:
            print(f"  [边界精化] 像素数: {pixels_before} -> {pixels_after}（使用轮廓填充，避免边界粘连）")
        
        return refined_boundary
    
    def _extract_smooth_boundaries(self, road_mask, smoothing_sigma=2.0):
        """
        提取平滑的道路边界
        
        Args:
            road_mask: 道路掩码
            smoothing_sigma: 高斯平滑参数，越大越平滑
        
        Returns:
            boundary_mask: 边界掩码
            smoothed_contours: 平滑后的轮廓列表
        """
        # 1. 提取外轮廓（每个区域独立）
        contours, hierarchy = cv2.findContours(
            road_mask, 
            cv2.RETR_EXTERNAL,  # 只要外轮廓
            cv2.CHAIN_APPROX_NONE  # 保留所有点
        )
        
        # 2. 过滤太小的轮廓（噪声）
        min_perimeter = 50  # 最小周长（像素）
        valid_contours = [c for c in contours if cv2.arcLength(c, True) > min_perimeter]
        
        print(f"[边界提取] 找到 {len(contours)} 个轮廓，保留 {len(valid_contours)} 个有效轮廓")
        
        # 3. 平滑轮廓
        smoothed_contours = []
        for contour in valid_contours:
            # 方法1：多边形近似（减少点数，自然平滑）
            epsilon = 0.005 * cv2.arcLength(contour, True)  # 近似精度
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # 方法2：高斯滤波平滑坐标（保持点数）
            if smoothing_sigma > 0 and len(approx) > 10:
                try:
                    from scipy.ndimage import gaussian_filter1d
                    contour_smooth = gaussian_filter1d(approx.squeeze(), 
                                                       sigma=smoothing_sigma, 
                                                       axis=0, 
                                                       mode='wrap')
                    contour_smooth = contour_smooth.reshape(-1, 1, 2).astype(np.int32)
                    smoothed_contours.append(contour_smooth)
                except ImportError:
                    # scipy不可用时，使用多边形近似
                    smoothed_contours.append(approx)
            else:
                smoothed_contours.append(approx)
        
        # 4. 绘制平滑边界
        boundary_mask = np.zeros_like(road_mask)
        cv2.drawContours(boundary_mask, smoothed_contours, -1, 255, thickness=2)
        
        return boundary_mask, smoothed_contours
    
    def _identify_turn_indicators(self, semantic_frame, road_filtered):
        """
        识别渠化转向指示标识（箭头形状）
        
        策略：
        1. 提取RoadLine语义(24)或Roads上的其他标记
        2. 形态学操作提取细长区域
        3. 轮廓特征分析：
           - 长宽比 > 2.0（箭头通常较长）
           - 凸包面积/轮廓面积 < 0.7（箭头有凹陷）
           - 面积在50-500px之间（箭头大小范围）
        
        Args:
            semantic_frame: BEV语义帧
            road_filtered: Roads掩码
        
        Returns:
            turn_indicator_mask: 渠化转向指示标识掩码
        """
        # 1. 提取RoadLine语义
        roadline_mask = (semantic_frame == 24).astype(np.uint8) * 255
        roadline_on_road = cv2.bitwise_and(roadline_mask, road_filtered)
        
        if np.sum(roadline_on_road) == 0:
            print("  [转向标识] 未检测到RoadLine，跳过")
            return np.zeros_like(roadline_on_road)
        
        # 2. 连通域分析
        contours, _ = cv2.findContours(roadline_on_road, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        turn_indicator_mask = np.zeros_like(roadline_on_road)
        indicator_count = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # 面积范围：50-500px（箭头大小范围）
            if area < 50 or area > 500:
                continue
            
            # 长宽比分析
            rect = cv2.minAreaRect(contour)
            width, height = rect[1]
            if width == 0 or height == 0:
                continue
            aspect_ratio = max(width, height) / min(width, height)
            if aspect_ratio < 2.0:  # 不够细长，不是箭头
                continue
            
            # 凸包面积/轮廓面积（箭头有凹陷）
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0:
                continue
            solidity = area / hull_area
            if solidity > 0.7:  # 太饱满，不是箭头
                continue
            
            # 符合箭头特征，加入掩码
            cv2.drawContours(turn_indicator_mask, [contour], -1, 255, -1)
            indicator_count += 1
        
        if indicator_count > 0:
            print(f"  [转向标识] 识别到 {indicator_count} 处渠化转向箭头，总像素: {np.sum(turn_indicator_mask>0)}")
        else:
            print(f"  [转向标识] 未识别到转向箭头")
        
        return turn_indicator_mask
    
    def _identify_crosswalks(self, semantic_frame, road_filtered):
        """
        识别斑马线（从RoadLine语义中提取）
        
        策略：
        1. 提取RoadLine语义（24）
        2. 连通域分析，面积较大的为斑马线
        3. 面积较小的可能是车道标线
        
        Args:
            semantic_frame: BEV语义帧
            road_filtered: Roads掩码
        
        Returns:
            crosswalk_mask: 斑马线掩码
        """
        # 提取RoadLine语义（24）
        roadline_mask = (semantic_frame == 24).astype(np.uint8) * 255
        
        if np.sum(roadline_mask) == 0:
            print("  [斑马线] 未检测到RoadLine，跳过")
            return np.zeros_like(roadline_mask)
        
        # 连通域分析
        contours, _ = cv2.findContours(roadline_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        crosswalk_mask = np.zeros_like(roadline_mask)
        crosswalk_count = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # 斑马线特征：面积较大（>50px）
            # 车道标线通常较小（降低阈值从100到50以捕获更多斑马线）
            if area > 50:
                cv2.drawContours(crosswalk_mask, [contour], -1, 255, -1)
                crosswalk_count += 1
        
        if crosswalk_count > 0:
            print(f"  [斑马线] 识别到 {crosswalk_count} 处斑马线，总像素: {np.sum(crosswalk_mask>0)}")
        else:
            print(f"  [斑马线] 未识别到斑马线（RoadLine面积过小）")
        
        return crosswalk_mask
    
    def _identify_all_road_lines(self, semantic_frame, road_filtered):
        """
        识别所有RoadLine（包括实线和虚线）
        
        策略：
        1. 直接从RoadLine语义(24)提取
        2. 不再区分实线和虚线，全部保留
        3. 后续通过位置判断风险值
        
        Args:
            semantic_frame: BEV语义帧
            road_filtered: Roads掩码
        
        Returns:
            roadline_mask: RoadLine掩码
        """
        # 提取RoadLine语义(24)
        roadline_mask = (semantic_frame == 24).astype(np.uint8) * 255
        
        # 只保留在Roads上的RoadLine
        roadline_on_road = cv2.bitwise_and(roadline_mask, road_filtered)
        
        roadline_pixels = np.sum(roadline_on_road > 0)
        if roadline_pixels > 0:
            print(f"[道路标线] 识别到 {roadline_pixels} 个RoadLine像素")
        else:
            print(f"[道路标线] 未检测到RoadLine")
        
        return roadline_on_road
    
    def _identify_lane_dividers(self, road_boundary, ego_transform, map_obj):
        """
        识别车道中心虚线（区别于道路边界实线）- 已弃用
        
        策略：
        1. 从地图获取Waypoint车道中心线
        2. 将车道线投影到BEV网格
        3. 与road_boundary匹配
        4. 只有中间车道的分隔线才标记（非最外侧）
        
        Args:
            road_boundary: Roads边界掩码
            ego_transform: 自车变换
            map_obj: CARLA地图对象
        
        Returns:
            lane_divider_mask: 车道虚线掩码
        """
        if map_obj is None:
            print("[车道虚线] 地图对象为空，跳过识别")
            return np.zeros_like(road_boundary)
        
        from coordinate_utils import CoordinateConverter
        
        lane_divider_mask = np.zeros_like(road_boundary)
        ego_location = ego_transform.location
        
        # 1. 采样周围的Waypoints（±30米范围）
        waypoints_collected = []
        sampling_step = 5.0  # 每5米采样一次
        
        for x_offset in np.arange(-30, 31, sampling_step):
            for y_offset in np.arange(-30, 31, sampling_step):
                # 世界坐标
                sample_location = carla.Location(
                    ego_location.x + x_offset,
                    ego_location.y + y_offset,
                    ego_location.z
                )
                
                # 获取该位置的Waypoint
                try:
                    waypoint = map_obj.get_waypoint(
                        sample_location, 
                        lane_type=carla.LaneType.Driving,
                        project_to_road=True
                    )
                    
                    if waypoint:
                        waypoints_collected.append(waypoint)
                except:
                    continue
        
        if len(waypoints_collected) == 0:
            print("[车道虚线] 未采集到Waypoint，跳过识别")
            return lane_divider_mask
        
        # 2. 提取中间车道的分隔线位置
        lane_center_points = []
        
        for wp in waypoints_collected:
            # 检查是否有左右相邻车道
            try:
                left_lane = wp.get_left_lane()
                right_lane = wp.get_right_lane()
                
                # 只处理中间车道（两侧都有车道）
                if left_lane and right_lane:
                    # 检查左右车道类型也是Driving
                    if (left_lane.lane_type == carla.LaneType.Driving and 
                        right_lane.lane_type == carla.LaneType.Driving):
                        
                        # 转换到自车坐标
                        ego_x, ego_y, _ = CoordinateConverter.world_to_ego(
                            wp.transform.location, ego_transform
                        )
                        
                        # 转换到BEV索引
                        bev_x, bev_y = CoordinateConverter.ego_to_bev_indices(
                            ego_x, ego_y, self.bev_config
                        )
                        
                        # 检查是否在BEV范围内
                        if (0 <= bev_x < self.bev_config['width'] and 
                            0 <= bev_y < self.bev_config['height']):
                            lane_center_points.append((bev_x, bev_y))
            except:
                continue
        
        if len(lane_center_points) == 0:
            print("[车道虚线] 未找到中间车道，跳过识别")
            return lane_divider_mask
        
        print(f"[车道虚线] 采集到 {len(lane_center_points)} 个车道中心点")
        
        # 3. 在lane_divider_mask上绘制车道中心点
        for bev_x, bev_y in lane_center_points:
            # 绘制小圆点（半径2像素）
            cv2.circle(lane_divider_mask, (bev_x, bev_y), 2, 255, -1)
        
        # 4. 膨胀形成车道中心条带（宽度约5像素）
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        lane_divider_mask = cv2.dilate(lane_divider_mask, kernel, iterations=1)
        
        # 5. 与road_boundary匹配，只保留重叠区域
        # 这样只有真正的边界线且位于车道中心的部分才会被标记为虚线
        lane_divider_mask = cv2.bitwise_and(lane_divider_mask, road_boundary)
        
        divider_pixels = np.sum(lane_divider_mask > 0)
        print(f"[车道虚线] 识别到 {divider_pixels} 个车道虚线像素")
        
        return lane_divider_mask
    
    def _filter_roadside_vegetation(self, semantic_frame, road_filtered, sidewalk_filtered):
        """
        增强版Plus：过滤所有从路侧延伸到道路的物体，并补全边界
        
        策略（方案A+）：
        1. 处理跨区域Vegetation（从SideWalks延伸到Roads）
        2. 处理Roads上孤立的小片Vegetation
        3. 处理Roads边缘的非道路语义噪声
        4. 处理其他路侧延伸物体（Pole, TrafficSign等）
        5. 补全因过滤导致的边界缺失
        
        Args:
            semantic_frame: BEV语义帧
            road_filtered: Roads掩码
            sidewalk_filtered: SideWalks掩码
        
        Returns:
            clean_road: 清理并补全后的Roads掩码
        """
        clean_road = road_filtered.copy()
        total_removed = 0
        
        # === 处理1：跨区域Vegetation（原有逻辑）===
        vegetation_mask = (semantic_frame == 9).astype(np.uint8) * 255
        
        if np.sum(vegetation_mask) > 0:
            # 连通域分析：找到跨区域的Vegetation
            contours, _ = cv2.findContours(vegetation_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            removed_pixels_1 = 0
            filtered_count_1 = 0
            
            for contour in contours:
                # 创建该连通域的掩码
                single_veg = np.zeros_like(vegetation_mask)
                cv2.drawContours(single_veg, [contour], -1, 255, -1)
                
                # 检查该连通域是否同时覆盖SideWalk和Road
                on_sidewalk = np.sum(cv2.bitwise_and(single_veg, sidewalk_filtered)) > 0
                on_road = np.sum(cv2.bitwise_and(single_veg, road_filtered)) > 0
                
                if on_sidewalk and on_road:
                    # 跨区域Vegetation，移除Road部分
                    road_part = cv2.bitwise_and(single_veg, clean_road)
                    pixels_removed = np.sum(road_part > 0)
                    clean_road = cv2.subtract(clean_road, road_part)
                    removed_pixels_1 += pixels_removed
                    filtered_count_1 += 1
            
            if filtered_count_1 > 0:
                print(f"  [路侧过滤-跨区域] 移除{filtered_count_1}处延伸树冠，{removed_pixels_1}像素")
                total_removed += removed_pixels_1
        
        # === 处理2：Roads上孤立的小片Vegetation（新增）===
        veg_on_road = (semantic_frame == 9) & (clean_road > 0)
        
        if np.sum(veg_on_road) > 0:
            # 连通域分析
            contours, _ = cv2.findContours(veg_on_road.astype(np.uint8), 
                                            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            removed_pixels_2 = 0
            filtered_count_2 = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # 小片Vegetation（<50px）视为悬空，移除
                if area < 50:
                    single_veg = np.zeros_like(veg_on_road, dtype=np.uint8)
                    cv2.drawContours(single_veg, [contour], -1, 1, -1)
                    clean_road[single_veg > 0] = 0
                    removed_pixels_2 += int(area)
                    filtered_count_2 += 1
            
            if filtered_count_2 > 0:
                print(f"  [路侧过滤-孤立小片] 移除{filtered_count_2}处小片Vegetation，{removed_pixels_2}像素")
                total_removed += removed_pixels_2
        
        # === 处理3：Roads边缘的噪声（新增）===
        # 腐蚀Roads获取核心区域
        kernel_edge = np.ones((3, 3), np.uint8)
        road_core = cv2.erode(clean_road, kernel_edge, iterations=1)
        
        # 边缘区域 = 原始Roads - 核心
        edge_region = cv2.subtract(clean_road, road_core)
        
        # 检查边缘区域的非道路语义
        non_road_in_edge = ((semantic_frame != 1) & (semantic_frame != 2) & 
                            (semantic_frame != 0) & (semantic_frame != 24) &  # 保留RoadLine
                            (edge_region > 0))
        
        removed_pixels_3 = np.sum(non_road_in_edge)
        if removed_pixels_3 > 0:
            # 移除边缘的非道路语义
            clean_road[non_road_in_edge] = 0
            print(f"  [路侧过滤-边缘噪声] 移除边缘非道路语义，{removed_pixels_3}像素")
            total_removed += removed_pixels_3
        
        # === 处理4：其他路侧延伸物体（Pole, TrafficSign, Fence, GuardRail等）===
        ROADSIDE_OBJECTS = {
            6: 25,   # Pole: <25px视为悬空（从30降低到25）
            8: 25,   # TrafficSign: <25px
            5: 40,   # Fence: <40px
            28: 35,  # GuardRail: <35px（新增）
        }
        
        for semantic_id, area_threshold in ROADSIDE_OBJECTS.items():
            obj_mask = (semantic_frame == semantic_id).astype(np.uint8) * 255
            
            if np.sum(obj_mask) > 0:
                contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                removed_pixels_4 = 0
                filtered_count_4 = 0
                
                for contour in contours:
                    single_obj = np.zeros_like(obj_mask)
                    cv2.drawContours(single_obj, [contour], -1, 255, -1)
                    area = cv2.contourArea(contour)
                    
                    # 检查是否同时覆盖SideWalk和Road
                    on_sidewalk = np.sum(cv2.bitwise_and(single_obj, sidewalk_filtered)) > 0
                    on_road = np.sum(cv2.bitwise_and(single_obj, clean_road)) > 0
                    
                    # 情况1：跨区域物体，移除Road部分
                    if on_sidewalk and on_road:
                        road_part = cv2.bitwise_and(single_obj, clean_road)
                        pixels_removed = np.sum(road_part > 0)
                        clean_road = cv2.subtract(clean_road, road_part)
                        removed_pixels_4 += pixels_removed
                        filtered_count_4 += 1
                    # 情况2：完全在Road上但面积小于阈值（杆状物体），也移除
                    elif on_road and not on_sidewalk and area < area_threshold:
                        road_part = cv2.bitwise_and(single_obj, clean_road)
                        pixels_removed = np.sum(road_part > 0)
                        clean_road = cv2.subtract(clean_road, road_part)
                        removed_pixels_4 += pixels_removed
                        filtered_count_4 += 1
                
                if filtered_count_4 > 0:
                    obj_name = {6: 'Pole', 8: 'TrafficSign', 5: 'Fence', 28: 'GuardRail'}.get(semantic_id, str(semantic_id))
                    print(f"  [路侧过滤-{obj_name}] 移除{filtered_count_4}处物体，{removed_pixels_4}像素")
                    total_removed += removed_pixels_4
        
        # === 处理5：补全因过滤导致的边界缺失 ===
        # 使用形态学闭运算填补小缺口
        kernel_fill = np.ones((5, 5), np.uint8)
        clean_road = cv2.morphologyEx(clean_road, cv2.MORPH_CLOSE, kernel_fill, iterations=1)
        
        # 计算补全的像素数
        filled_pixels = np.sum(clean_road > 0) - (np.sum(road_filtered > 0) - total_removed)
        if filled_pixels > 0:
            print(f"  [边界补全] 填充了 {filled_pixels} 像素的边界缺口")
        
        if total_removed == 0:
            print(f"  [路侧过滤] 未检测到需要清理的内容")
        else:
            print(f"  [路侧过滤] 总计清理 {total_removed} 像素")
        
        return clean_road
    
    def _filter_road_noise(self, semantic_frame, road_filtered):
        """
        【需求4】过滤可行驶车道内部的小型噪点
        
        策略：
        1. 检测Roads内部的非道路语义
        2. 根据面积阈值过滤小型噪点
        3. 保留大型障碍物（可能是真实障碍）
        
        Args:
            semantic_frame: BEV语义帧
            road_filtered: Roads掩码
        
        Returns:
            clean_road: 清理后的Roads掩码
        """
        clean_road = road_filtered.copy()
        
        # 白名单：需要保留的真实障碍物（即使在Roads上）
        KEEP_ON_ROAD = {3, 4, 5, 20, 28}  # Building(3), Wall(4), Fence(5), Static(20), GuardRail(28)
        
        # 需要过滤的噪点类型及其面积阈值（大幅降低阈值）
        NOISE_TYPES = {
            # Vegetation(9)已移除，因为Foliage图层已卸载
            6: 8,    # Pole: <8px视为噪点（从15降低，更激进过滤路灯）
            7: 12,   # TrafficLight: <12px视为噪点（新增：过滤高空投影）
            8: 8,    # TrafficSign: <8px视为噪点
            22: 10,  # Other: <10px视为噪点
        }
        
        total_removed = 0
        
        for noise_label, area_threshold in NOISE_TYPES.items():
            # 检测Roads内部的该类型语义
            noise_on_road = (semantic_frame == noise_label) & (clean_road > 0)
            
            if np.sum(noise_on_road) == 0:
                continue
            
            # 连通域分析
            contours, _ = cv2.findContours(noise_on_road.astype(np.uint8), 
                                            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            removed_pixels = 0
            filtered_count = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # 小面积噪点，移除
                if area < area_threshold:
                    single_noise = np.zeros_like(noise_on_road, dtype=np.uint8)
                    cv2.drawContours(single_noise, [contour], -1, 1, -1)
                    clean_road[single_noise > 0] = 0
                    removed_pixels += int(area)
                    filtered_count += 1
            
            if filtered_count > 0:
                noise_name = {6: 'Pole', 8: 'TrafficSign', 22: 'Other'}.get(noise_label, f'Label{noise_label}')
                print(f"  [车道噪点-{noise_name}] 移除{filtered_count}处噪点，{removed_pixels}像素")
                total_removed += removed_pixels
        
        # === 通用小物体过滤：使用白名单机制 ===
        # 对于不在白名单中的语义，只要面积<50px就移除
        UNIFIED_NOISE_THRESHOLD = 50  # 统一阈值提高到50px
        
        # 获取所有非道路语义（排除Roads, SideWalks, Unlabeled, RoadLine）
        all_non_road = ((semantic_frame != 1) & (semantic_frame != 2) & 
                        (semantic_frame != 0) & (semantic_frame != 24) &
                        (clean_road > 0))
        
        # 排除已处理的类型（避免重复处理）
        processed_types = set(NOISE_TYPES.keys())
        for label_id in processed_types:
            all_non_road = all_non_road & (semantic_frame != label_id)
        
        # 排除动态对象（由其他模块处理）
        for label_id in self.DYNAMIC_LABELS:
            all_non_road = all_non_road & (semantic_frame != label_id)
        
        # 排除白名单中的真实障碍物（保留）
        for label_id in KEEP_ON_ROAD:
            all_non_road = all_non_road & (semantic_frame != label_id)
        
        if np.sum(all_non_road) > 0:
            # 连通域分析
            contours, _ = cv2.findContours(all_non_road.astype(np.uint8), 
                                            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            removed_pixels_unified = 0
            filtered_count_unified = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # 小于统一阈值且不在白名单中，移除
                if area < UNIFIED_NOISE_THRESHOLD:
                    single_noise = np.zeros_like(all_non_road, dtype=np.uint8)
                    cv2.drawContours(single_noise, [contour], -1, 1, -1)
                    clean_road[single_noise > 0] = 0
                    removed_pixels_unified += int(area)
                    filtered_count_unified += 1
            
            if filtered_count_unified > 0:
                print(f"  [车道噪点-通用过滤] 移除{filtered_count_unified}处其他小物体，{removed_pixels_unified}像素")
                total_removed += removed_pixels_unified
        
        if total_removed == 0:
            print(f"  [车道噪点过滤] 未检测到噪点")
        else:
            print(f"  [车道噪点过滤] 总计清理 {total_removed} 像素")
        
        return clean_road
    
    def _filter_small_aerial_objects(self, semantic_frame, road_filtered):
        """
        过滤道路上的小型悬空物体（路灯、树叶等）
        
        策略：
        1. 检测Roads内部的非道路语义
        2. 根据语义类型和面积判断是否为悬空物体
        3. 过滤小面积的Vegetation、Pole等（可能悬空）
        4. 保留大面积和必须保留的语义（树干、建筑等）
        
        Args:
            semantic_frame: BEV语义帧
            road_filtered: Roads掩码
        
        Returns:
            filtered_mask: 过滤后的障碍物掩码（需要保留的障碍物）
        """
        # 定义"动态对象"语义类别（完全排除，不应出现在静态风险中）
        DYNAMIC_OBJECTS = self.DYNAMIC_LABELS  # 使用统一定义
        
        # 定义"可能悬空"的语义类别及其最小保留面积（像素）
        # 注意：Vegetation(9)已移除，因为Foliage图层已卸载
        POTENTIALLY_AERIAL = {
            6: 20,    # Pole（杆子）- 小于20px可能是路灯顶部
            7: 15,    # TrafficLight（红绿灯）- 小于15px可能是悬挂臂投影
            8: 15,    # TrafficSign（交通标志）- 小于15px可能是悬空部分
        }
        
        # 定义"必须保留"的语义类别（无论大小）
        MUST_KEEP = {3, 5, 20, 28, 11}  # Building, Fence, Static, GuardRail, Wall
        
        # 1. 找到Roads内部的非道路语义（潜在障碍物）
        road_area = road_filtered > 0
        obstacles_in_road = np.zeros_like(semantic_frame, dtype=np.uint8)
        
        # 排除Roads(1)、SideWalks(2)和动态对象
        for label_id in np.unique(semantic_frame):
            if label_id in [0, 1, 2]:  # 排除Unlabeled、Roads、SideWalks
                continue
            
            # 排除动态对象（车辆、行人等）
            if label_id in DYNAMIC_OBJECTS:
                print(f"  [物体过滤] 排除动态对象语义{label_id}（由动态风险场处理）")
                continue
            
            label_mask = (semantic_frame == label_id) & road_area
            
            if not np.any(label_mask):
                continue
            
            # 2. 必须保留的语义，直接加入
            if label_id in MUST_KEEP:
                obstacles_in_road[label_mask] = 255
                print(f"  [物体过滤] 保留语义{label_id}（必须保留类别），像素数: {np.sum(label_mask)}")
                continue
            
            # 3. 可能悬空的语义，进行连通域分析
            if label_id in POTENTIALLY_AERIAL:
                min_area = POTENTIALLY_AERIAL[label_id]
                
                # 连通域分析
                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                    label_mask.astype(np.uint8), connectivity=8
                )
                
                kept_count = 0
                filtered_count = 0
                
                for i in range(1, num_labels):  # 跳过背景(0)
                    area = stats[i, cv2.CC_STAT_AREA]
                    
                    if area >= min_area:
                        # 保留大面积（可能是树干、柱子等）
                        obstacles_in_road[labels == i] = 255
                        kept_count += 1
                    else:
                        # 过滤小面积（可能是树叶、悬空部分）
                        filtered_count += 1
                
                if kept_count > 0 or filtered_count > 0:
                    print(f"  [物体过滤] 语义{label_id}: 保留{kept_count}个, 过滤{filtered_count}个 (阈值{min_area}px)")
            
            else:
                # 4. 其他语义（如车辆等），全部保留
                obstacles_in_road[label_mask] = 255
        
        return obstacles_in_road
    
    def _generate_graded_static_risk_v3(self, semantic_frame, road_filtered, sidewalk_filtered,
                                        road_boundary, sidewalk_outer, sidewalk_inner, traffic_islands, 
                                        all_road_lines, crosswalks, turn_indicators):
        """
        生成统一的“连续能量场”静态风险场（V3+ 精制版）
        
        策略：
        1. 建立基于道路主权的全局连续场，消灭碎片化“补丁”感。
        2. 风险从路缘向外自然辐射，不受局部视觉缺失限制。
        3. 强力清理路面纹理（斑马线/标线），确保标签纯净。
        """
        height, width = self.bev_config['height'], self.bev_config['width']
        res = self.bev_config['resolution']
        
        # 1. 核心底座：基于道路主权的连续能量场
        # 计算到最近路面像素的距离
        dist_from_road = distance_transform_edt(road_filtered == 0) * res
        
        # 基础场：路面为0，非路面区域从 0.6 开始随距离自然辐射到 0.8
        # 这保证了即使视觉检测不到Sidewalk，只要路面范围确定，风险场就是自洽的
        static_risk = np.where(
            road_filtered > 0,
            0.0,
            0.6 + 0.2 * np.clip(dist_from_road / 6.0, 0, 1)
        )
        
        # 2. 局部精细化：过滤高空悬浮物投影（交通灯臂、路灯顶部等）
        print(f"\n[小物体过滤] 开始清理高空悬浮投影...")
        filtered_obstacles = self._filter_small_aerial_objects(semantic_frame, road_filtered)
        
        # 3. 叠加硬约束（1.0 风险极值点）
        hard_mask = np.zeros((height, width), dtype=bool)
        
        # 3.1 道路物理边界（路缘、护栏）
        hard_mask |= (road_boundary > 0)
        hard_mask |= (sidewalk_outer > 0)
        hard_mask |= (sidewalk_inner > 0)
        
        # 3.2 交通安全岛（实心化）
        if np.any(traffic_islands > 0):
            island_uint8 = (traffic_islands > 0).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(island_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.fillPoly(hard_mask.view(np.uint8), cnts, 1)
        
        # 3.3 视觉检测到的实体障碍物（建筑、墙等）
        building_labels = {3, 4, 5, 20, 28} # Building, Wall, Fence, Static, GuardRail
        hard_mask |= np.isin(semantic_frame, list(building_labels))
        
        # 3.4 过滤后的保留障碍物（确保路灯杆等被保留，但过滤了横臂）
        hard_mask |= (filtered_obstacles > 0)
        
        # 应用硬约束
        static_risk[hard_mask] = 1.0
        
        # 4. 道路主权保护：彻底清理路面内部纹理
        # 在设置了硬约束后，再次确保可行驶区域（斑马线/车道线等）为零风险
        # 使用收缩后的 mask，避免干扰路缘线
        pure_road_mask = cv2.erode(road_filtered.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3).astype(bool)
        static_risk[pure_road_mask] = 0.0
        
        # 4.1 特殊处理：斑马线和车道线（即使在路缘附近也设为0.1以示区别）
        static_risk[crosswalks > 0] = 0.1
        static_risk[all_road_lines > 0] = 0.1
        
        # 5. 动态对象保护（绝对禁区，防止风险场侵染）
        for label_id in self.DYNAMIC_LABELS:
            dynamic_mask = (semantic_frame == label_id)
            if np.sum(dynamic_mask) > 0:
                static_risk[dynamic_mask] = 0.0
        
        # 6. 平滑处理，增加视觉和谐感
        static_risk = gaussian_filter(static_risk, sigma=0.5)
        
        # 7. 恢复硬约束强度（平滑后可能变弱）
        static_risk[hard_mask] = 1.0
        static_risk[pure_road_mask] = 0.0
        static_risk[crosswalks > 0] = 0.1
        
        return np.clip(static_risk, 0.0, 1.0).astype(np.float32)
        
        # 13. 统计信息
        zero_risk = np.sum(static_risk == 0.0)
        low_risk = np.sum(static_risk == 0.1)  # 兼容统计：理论上应接近0
        high_risk = np.sum(static_risk == 1.0)
        boundary_risk = np.sum(road_boundary > 0) + np.sum(sidewalk_outer > 0) + np.sum(sidewalk_inner > 0)
        island_risk = np.sum(traffic_islands > 0)
        turn_indicator_pixels = np.sum(turn_indicators > 0)
        crosswalk_pixels = np.sum(crosswalks > 0)
        roadline_pixels = np.sum(all_road_lines > 0)
        total = static_risk.size
        
        print(f"[分级风险场V3+ Final]")
        print(f"  安全区域(Roads+SideWalks内部+转向标识, 0.0): {zero_risk} 像素 ({zero_risk/total*100:.1f}%) [转向标识:{turn_indicator_pixels}px]")
        print(f"  非硬性约束线(0.1): {low_risk} 像素 ({low_risk/total*100:.1f}%)")
        print(f"  道路标线派生掩码像素(应为0风险): {roadline_pixels} 像素 ({roadline_pixels/total*100:.1f}%)")
        print(f"  边界线(1.0): {boundary_risk} 像素 ({boundary_risk/total*100:.1f}%)")
        print(f"  交通安全岛(1.0): {island_risk} 像素 ({island_risk/total*100:.1f}%)")
        print(f"  其他障碍(1.0): {high_risk} 像素 ({high_risk/total*100:.1f}%)")
        
        return static_risk
    
    def detect_dynamic_objects_bev(self, semantic_frame=None):
        """
        基于BEV语义的三层可见性检测（向后兼容接口）
        
        注意：此方法现在委托给 DynamicObjectDetector 处理
        
        Args:
            semantic_frame: BEV语义帧（必须是原始帧，不能是清理后的）
        
        Returns:
            list: 可见对象列表，每个对象包含 actor 和 visibility_info
        """
        # 委托给动态检测器
        return self.dynamic_detector.detect(semantic_frame)
    
    def _save_boundary_debug_images(self, semantic_frame, road_core, sidewalk,
                                    road_filled, sidewalk_filled, road_filtered,
                                    sidewalk_filtered, boundary_mask, static_risk, frame_id):
        """
        保存边界提取的详细调试图像
        
        生成完整的处理流程可视化：
        1. 原始语义
        2. 原始掩码
        3. 填补孔洞后
        4. 连通域过滤后
        5. 提取的边界
        6. 分级风险场
        7. 边界叠加验证
        8. 前后对比
        """
        try:
            debug_dir = './debug_boundary_extraction'
            os.makedirs(debug_dir, exist_ok=True)
            
            # 1. 原始语义（只显示Roads和SideWalks）
            semantic_vis = np.zeros((semantic_frame.shape[0], semantic_frame.shape[1], 3), dtype=np.uint8)
            semantic_vis[semantic_frame == 1] = [128, 64, 128]   # Roads - 紫色
            semantic_vis[semantic_frame == 2] = [244, 35, 232]   # SideWalks - 粉色
            semantic_vis[semantic_frame == 3] = [70, 70, 70]     # Building - 深灰
            semantic_vis[semantic_frame == 14] = [0, 0, 142]     # Car - 深蓝
            semantic_vis[semantic_frame == 20] = [110, 190, 160] # Static - 青绿
            cv2.imwrite(f"{debug_dir}/{frame_id}_1_semantic.png", 
                       cv2.cvtColor(semantic_vis, cv2.COLOR_RGB2BGR))
            
            # 2. 原始掩码（Roads + SideWalks）
            cv2.imwrite(f"{debug_dir}/{frame_id}_2_original_masks.png", 
                       cv2.bitwise_or(road_core, sidewalk))
            
            # 3. 填补孔洞后
            cv2.imwrite(f"{debug_dir}/{frame_id}_3_filled_masks.png", 
                       cv2.bitwise_or(road_filled, sidewalk_filled))
            
            # 4. 连通域过滤后
            cv2.imwrite(f"{debug_dir}/{frame_id}_4_filtered_masks.png", 
                       cv2.bitwise_or(road_filtered, sidewalk_filtered))
            
            # 5. 提取的边界
            cv2.imwrite(f"{debug_dir}/{frame_id}_5_boundary.png", boundary_mask)
            
            # 6. 分级风险场（彩色热力图）
            risk_colored = np.zeros((static_risk.shape[0], static_risk.shape[1], 3), dtype=np.uint8)
            risk_colored[static_risk == 0.0] = [0, 255, 0]     # 绿色 - 安全
            risk_colored[static_risk == 0.5] = [255, 255, 0]   # 黄色 - 中等
            risk_colored[static_risk == 1.0] = [255, 0, 0]     # 红色 - 危险
            cv2.imwrite(f"{debug_dir}/{frame_id}_6_graded_risk.png", 
                       cv2.cvtColor(risk_colored, cv2.COLOR_RGB2BGR))
            
            # 7. 叠加对比（边界+语义）
            overlay = semantic_vis.copy()
            overlay[boundary_mask > 0] = [0, 255, 0]  # 绿色边界
            cv2.imwrite(f"{debug_dir}/{frame_id}_7_overlay.png", 
                       cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            
            # 8. 统计对比图（前后对比）
            if road_core.shape[1] * 3 <= 2048:  # 确保不超过合理尺寸
                comparison = np.hstack([
                    cv2.cvtColor(road_core, cv2.COLOR_GRAY2BGR),
                    cv2.cvtColor(road_filled, cv2.COLOR_GRAY2BGR),
                    cv2.cvtColor(road_filtered, cv2.COLOR_GRAY2BGR)
                ])
                cv2.putText(comparison, "Original", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(comparison, "Filled", (road_core.shape[1] + 10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(comparison, "Filtered", (road_core.shape[1]*2 + 10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imwrite(f"{debug_dir}/{frame_id}_8_comparison.png", comparison)
            
            print(f"[调试图像] 已保存到 {debug_dir}/")
            
        except Exception as e:
            print(f"[调试图像] 保存失败: {e}")
            import traceback
            traceback.print_exc()
    
    def _semantic_to_color(self, semantic_frame):
        """语义ID转伪彩色"""
        color_map = {
            0: [0, 0, 0],        # Unlabeled
            1: [70, 70, 70],     # Building
            4: [220, 20, 60],    # Pedestrian - 红
            6: [157, 234, 50],   # RoadLine - 绿
            7: [128, 64, 128],   # Road - 紫
            8: [244, 35, 232],   # SideWalk - 粉
            9: [107, 142, 35],   # Vegetation
            10: [0, 0, 142],     # Vehicles - 深蓝
            20: [0, 0, 230],     # Dynamic - 蓝
        }
        
        h, w = semantic_frame.shape
        colored = np.zeros((h, w, 3), dtype=np.uint8)
        
        for label, color in color_map.items():
            mask = (semantic_frame == label)
            colored[mask] = color
        
        return colored


# ============================================================================
# Phase 0 safety override
# ============================================================================
#
# This repository previously accumulated multiple legacy implementations inside
# `bev_semantic_processor.py`. Even if old code remains below/above, we force the
# exported symbols to point to the clean implementation used by the pipeline.
try:
    from bev_semantic_processor_impl import (  # type: ignore
        BEVSemanticProcessor as _CleanBEVSemanticProcessor,
        normalize_bev_semantic_ids as _clean_normalize_bev_semantic_ids,
    )

    BEVSemanticProcessor = _CleanBEVSemanticProcessor  # noqa: N816
    normalize_bev_semantic_ids = _clean_normalize_bev_semantic_ids  # type: ignore[assignment]
except Exception:
    # If anything goes wrong, fall back to the definitions in this file.
    pass

