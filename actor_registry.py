"""
Actor Registry -- Phase 2 (Strict Spatiotemporal Alignment)

Bridges CARLA's Actor API with the BEV grid.
Maintains a history of actor snapshots indexed by CARLA frame ID to ensure
strict alignment with asynchronous sensor data (BEV semantic/depth).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import BEV_CONFIG, RISK_CONFIG, VISIBILITY_CONFIG
from coordinate_utils import CoordinateConverter


# ---------------------------------------------------------------------------
# Data class returned for each actor
# ---------------------------------------------------------------------------
@dataclass
class ActorState:
    """Immutable per-frame snapshot of one dynamic actor."""

    actor_id: int
    type_id: str                     # e.g. "vehicle.tesla.model3"
    category: str                    # "vehicle" | "pedestrian" | "cyclist"

    # Ego-centric position (x=fwd, y=right, z=up) in metres
    ego_x: float
    ego_y: float
    ego_z: float

    # Ego-centric velocity in m/s
    vx: float
    vy: float
    vz: float
    speed: float

    # Heading
    yaw_world: float                 # degrees, CARLA convention
    yaw_ego: float                   # degrees, relative to ego forward

    # 3-D bounding-box half-extents (length, width, height) in metres
    half_length: float
    half_width: float
    half_height: float

    # BEV pixel centre (x_px, y_px)
    bev_cx: int
    bev_cy: int

    # OBB corners in BEV pixel coordinates, shape (4, 2), order: FL FR RR RL
    bev_obb_corners: np.ndarray = field(repr=False)

    # 3-D BBox corners in ego-centric coordinates (metres), shape (8, 3)
    # Order: Bottom(FL, FR, RR, RL), Top(FL, FR, RR, RL)
    bbox_corners_ego: np.ndarray = field(default=None, repr=False)
    
    # 新增：BBox 中心和 6 个面的中心点坐标 (Ego系)，形状 (7, 3)
    # 顺序：Center, Front, Rear, Left, Right, Top, Bottom
    bbox_probes_ego: np.ndarray = field(default=None, repr=False)

    # 可见性状态 (由数据采集器回填)
    visibility_raw: float = 1.0
    visibility_ema: float = 1.0
    best_camera: Optional[str] = None
    sampled_pixel: Optional[Tuple[int, int]] = None # 用于调试：采样 ID 的图像坐标
    camera_visibility_scores: Optional[dict] = field(default=None, repr=False)
    camera_sampled_pixels: Optional[dict] = field(default=None, repr=False)
    camera_pixel_ids: Optional[dict] = field(default=None, repr=False)

    # V9: 三态可见性 (visible | partial | hidden | none)
    visibility_state: str = "none"
    occluded_by_id: Optional[int] = None # 主要遮挡者 ID
    target_id_ratio: float = 0.0        # 目标 ID 在 ROI 中的命中率

    # Distance from ego in metres (2-D, ignoring z)
    dist_ego: float = 0.0


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
class ActorRegistry:
    """
    Frame-indexed actor index.

    Maintains a rolling buffer of actor snapshots. Use ``update(frame_id)`` 
    every tick to record the current state, and ``get_snapshot(frame_id)`` 
    to retrieve data aligned with a specific sensor frame.
    """

    def __init__(
        self,
        carla_world,        # CarlaWorld wrapper (has .world, .ego_vehicle)
        ego_vehicle,        # carla.Vehicle reference
        bev_config: Optional[dict] = None,
        risk_config: Optional[dict] = None,
        max_history: int = 20
    ):
        self.carla_world = carla_world
        self.ego_vehicle = ego_vehicle
        self.bev_config = bev_config or BEV_CONFIG
        self.risk_config = risk_config or RISK_CONFIG
        
        # History buffer: frame_id -> List[ActorState]
        self._history: Dict[int, List[ActorState]] = {}
        self._max_history = max_history

        # 可见性 EMA 状态缓存: actor_id -> visibility_ema
        self._visibility_ema_states: Dict[int, float] = {}

        # Current active snapshot (most recent update)
        self._latest_frame: int = -1
        self._latest_snapshot: List[ActorState] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def update_visibility_ema(self, actor_id: int, vis_raw: float):
        """更新特定 actor 的可见性 EMA 状态。"""
        alpha = float(VISIBILITY_CONFIG.get('ema_alpha', 0.7))
        old_ema = self._visibility_ema_states.get(actor_id, vis_raw)
        new_ema = alpha * old_ema + (1.0 - alpha) * vis_raw
        self._visibility_ema_states[actor_id] = new_ema
        return new_ema

    def update(self, frame_id: Optional[int] = None) -> List[ActorState]:
        """
        Record a new snapshot of the CARLA world for the given frame_id.
        If frame_id is None, uses the current world frame.
        """
        if frame_id is None:
            frame_id = self.carla_world.world.get_snapshot().frame
        
        ego_tf = self.ego_vehicle.get_transform()
        ego_yaw_rad = math.radians(ego_tf.rotation.yaw)
        cos_y = math.cos(-ego_yaw_rad)
        sin_y = math.sin(-ego_yaw_rad)

        max_range = max(self.bev_config["range_x"], self.bev_config["range_y"]) * 1.5

        entries: List[ActorState] = []

        # Collect vehicles + walkers from CARLA world
        actor_lists = [
            self.carla_world.world.get_actors().filter("vehicle.*"),
            self.carla_world.world.get_actors().filter("walker.pedestrian.*"),
        ]

        for actor_group in actor_lists:
            for actor in actor_group:
                if actor.id == self.ego_vehicle.id:
                    continue

                try:
                    entry = self._build_entry(actor, ego_tf, cos_y, sin_y, max_range)
                except Exception:
                    continue

                if entry is not None:
                    entries.append(entry)

        entries.sort(key=lambda e: e.dist_ego)
        
        # Update history
        self._history[frame_id] = entries
        self._latest_frame = frame_id
        self._latest_snapshot = entries

        # Cleanup old history
        if len(self._history) > self._max_history:
            oldest_frames = sorted(self._history.keys())[:-self._max_history]
            for f in oldest_frames:
                self._history.pop(f)

        return entries

    def get_snapshot(self, frame_id: int) -> List[ActorState]:
        """
        Retrieve the actor snapshot for a specific frame ID.
        If the exact frame is missing, returns the closest available frame.
        """
        if frame_id in self._history:
            return self._history[frame_id]
        
        if not self._history:
            return []

        # Fallback to closest frame if exact match not found
        available_frames = sorted(self._history.keys())
        closest_f = min(available_frames, key=lambda f: abs(f - frame_id))
        
        # Optional: warn if the desync is too large (> 2 frames)
        if abs(closest_f - frame_id) > 2:
            print(f"[ActorRegistry] Warning: Large desync detected. Requested {frame_id}, using {closest_f}")
            
        return self._history[closest_f]

    def get(self, actor_id: int, frame_id: Optional[int] = None) -> Optional[ActorState]:
        """
        Convenience method to get a specific actor's state at a specific frame.
        If frame_id is None, uses the latest snapshot.
        """
        snapshot = self.get_snapshot(frame_id) if frame_id is not None else self._latest_snapshot
        for state in snapshot:
            if state.actor_id == actor_id:
                return state
        return None

    @property
    def snapshot(self) -> List[ActorState]:
        """Returns the most recently recorded snapshot."""
        return self._latest_snapshot

    def __len__(self) -> int:
        return len(self._latest_snapshot)

    @staticmethod
    def _is_two_wheeler(type_id: str) -> bool:
        """根据 type_id 判断是否为两轮车（自行车/摩托车等）。"""
        if not type_id:
            return False
        t = type_id.lower()
        return (
            'bicycle' in t or 'motorcycle' in t or 'harley' in t or 'kawasaki' in t
            or 'yamaha' in t or 'vespa' in t or 'bh.' in t or 'diamondback' in t or 'gazelle' in t
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _build_entry(
        self,
        actor,
        ego_tf,
        cos_y: float,
        sin_y: float,
        max_range: float,
    ) -> Optional[ActorState]:

        tf = actor.get_transform()
        vel = actor.get_velocity()
        bbox = actor.bounding_box

        # ---- Ego position ----
        ego_x, ego_y, ego_z = CoordinateConverter.world_to_ego(tf.location, ego_tf)
        dist = math.hypot(ego_x, ego_y)
        if dist > max_range:
            return None

        # ---- Ego velocity ----
        vx = cos_y * vel.x - sin_y * vel.y
        vy = sin_y * vel.x + cos_y * vel.y
        vz = vel.z
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)

        # ---- Heading ----
        yaw_world = tf.rotation.yaw
        yaw_ego = (yaw_world - ego_tf.rotation.yaw + 180) % 360 - 180

        # ---- Category ----
        tid = actor.type_id
        if "vehicle" in tid:
            category = "vehicle"
        elif "walker" in tid:
            category = "pedestrian"
        else:
            category = "other"

        # ---- Half extents ----
        hl = float(bbox.extent.x)   # half-length (CARLA x = forward)
        hw = float(bbox.extent.y)   # half-width  (CARLA y = right)
        hh = float(bbox.extent.z)   # half-height

        # 两轮车尺寸补偿：CARLA bbox 仅包含轮距，此处补足物理合理尺寸
        if self._is_two_wheeler(tid):
            # 优先从配置读取，若读取失败则使用硬编码物理常数（0.75m / 0.30m）
            min_hl = float(self.risk_config.get('body_mask_two_wheeler_min_half_length_m', 0.75))
            min_hw = float(self.risk_config.get('body_mask_two_wheeler_min_half_width_m', 0.30))
            hl = max(hl, min_hl)
            hw = max(hw, min_hw)

        # ---- BEV centre ----
        bev_cx, bev_cy = CoordinateConverter.ego_to_bev_indices(ego_x, ego_y, self.bev_config)
        w = self.bev_config["width"]
        h = self.bev_config["height"]
        bev_cx = int(np.clip(bev_cx, 0, w - 1))
        bev_cy = int(np.clip(bev_cy, 0, h - 1))

        # ---- OBB corners in BEV pixels ----
        bev_obb = self._compute_bev_obb(ego_x, ego_y, yaw_ego, hl, hw)

        # ---- 3-D BBox corners in ego-centric coordinates ----
        bbox_corners_ego, bbox_probes_ego = self._compute_bbox_corners_ego(tf, bbox, ego_tf)

        # ---- 可见性 EMA 回填 ----
        vis_ema = self._visibility_ema_states.get(actor.id, 1.0)

        return ActorState(
            actor_id=actor.id,
            type_id=tid,
            category=category,
            ego_x=ego_x,
            ego_y=ego_y,
            ego_z=ego_z,
            vx=vx,
            vy=vy,
            vz=vz,
            speed=speed,
            yaw_world=yaw_world,
            yaw_ego=yaw_ego,
            half_length=hl,
            half_width=hw,
            half_height=hh,
            bev_cx=bev_cx,
            bev_cy=bev_cy,
            bev_obb_corners=bev_obb,
            bbox_corners_ego=bbox_corners_ego,
            bbox_probes_ego=bbox_probes_ego,
            visibility_ema=vis_ema,
            dist_ego=dist,
        )

    # ------------------------------------------------------------------
    def _compute_bbox_corners_ego(self, actor_tf, bbox, ego_tf) -> np.ndarray:
        """计算 3D BBox 的 8 个角点并在 ego 系下返回。"""
        # 1. 获取 BBox 局部坐标下的 8 个顶点（考虑 bbox.location 带来的中心点偏移）
        ext = bbox.extent
        loc = bbox.location # BBox 中心相对于 Actor 中心的偏移
        
        # 8个顶点在 Actor 坐标系下的坐标
        corners = np.array([
            [ loc.x + ext.x,  loc.y + ext.y, loc.z - ext.z], [ loc.x + ext.x,  loc.y - ext.y, loc.z - ext.z],
            [ loc.x - ext.x,  loc.y - ext.y, loc.z - ext.z], [ loc.x - ext.x,  loc.y + ext.y, loc.z - ext.z],
            [ loc.x + ext.x,  loc.y + ext.y, loc.z + ext.z], [ loc.x + ext.x,  loc.y - ext.y, loc.z + ext.z],
            [ loc.x - ext.x,  loc.y - ext.y, loc.z + ext.z], [ loc.x - ext.x,  loc.y + ext.y, loc.z + ext.z]
        ])
        
        # 2. 批量转换到世界坐标再到 ego 坐标
        import carla
        world_corners = []
        for c in corners:
            # 构造 Actor 坐标系下的位置
            corner_loc = carla.Location(x=float(c[0]), y=float(c[1]), z=float(c[2]))
            # 转世界坐标
            world_loc = actor_tf.transform(corner_loc)
            # 转 ego 坐标
            ex, ey, ez = CoordinateConverter.world_to_ego(world_loc, ego_tf)
            world_corners.append([ex, ey, ez])
        
        corners_ego = np.array(world_corners, dtype=np.float32)

        # 3. 计算 7 个探测点 (Center + 6 Faces)
        # 在 Actor 系下定义面中心
        probes_local = [
            loc, # Center
            loc + carla.Location(x=ext.x, y=0, z=0), # Front
            loc + carla.Location(x=-ext.x, y=0, z=0), # Rear
            loc + carla.Location(x=0, y=-ext.y, z=0), # Left (Right side in CARLA y)
            loc + carla.Location(x=0, y=ext.y, z=0), # Right (Left side in CARLA y)
            loc + carla.Location(x=0, y=0, z=ext.z), # Top
            loc + carla.Location(x=0, y=0, z=-ext.z), # Bottom
        ]
        world_probes = []
        for p in probes_local:
            w_p = actor_tf.transform(p)
            ex, ey, ez = CoordinateConverter.world_to_ego(w_p, ego_tf)
            world_probes.append([ex, ey, ez])
            
        return corners_ego, np.array(world_probes, dtype=np.float32)

    def _compute_bev_obb(
        self,
        ego_x: float,
        ego_y: float,
        yaw_ego_deg: float,
        half_length: float,
        half_width: float,
    ) -> np.ndarray:
        yaw_rad = math.radians(yaw_ego_deg)
        cos_a = math.cos(yaw_rad)
        sin_a = math.sin(yaw_rad)

        fwd_dx = half_length * cos_a
        fwd_dy = half_length * sin_a
        rgt_dx = half_width * sin_a
        rgt_dy = -half_width * cos_a

        corners_ego = np.array([
            [ego_x + fwd_dx - rgt_dx, ego_y + fwd_dy - rgt_dy],   # front-left
            [ego_x + fwd_dx + rgt_dx, ego_y + fwd_dy + rgt_dy],   # front-right
            [ego_x - fwd_dx + rgt_dx, ego_y - fwd_dy + rgt_dy],   # rear-right
            [ego_x - fwd_dx - rgt_dx, ego_y - fwd_dy - rgt_dy],   # rear-left
        ], dtype=np.float64)

        corners_bev = np.zeros((4, 2), dtype=np.float64)
        for i in range(4):
            px, py = CoordinateConverter.ego_to_bev_indices(
                corners_ego[i, 0], corners_ego[i, 1], self.bev_config
            )
            corners_bev[i, 0] = px
            corners_bev[i, 1] = py

        corners_bev = _ensure_min_obb_size_px(corners_bev, min_pixels=2) # 仅保留 2 像素极小保底
        return corners_bev


def _ensure_min_obb_size_px(corners_bev: np.ndarray, min_pixels: int = 5) -> np.ndarray:
    if min_pixels <= 0:
        return corners_bev
    px_min = corners_bev[:, 0].min()
    px_max = corners_bev[:, 0].max()
    py_min = corners_bev[:, 1].min()
    py_max = corners_bev[:, 1].max()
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


# ---------------------------------------------------------------------------
def render_obb_mask(
    snapshot: List[ActorState],
    height: int,
    width: int,
    value: float = 1.0,
) -> Optional[np.ndarray]:
    import cv2

    if not snapshot:
        return None

    mask = np.zeros((height, width), dtype=np.float32)
    for entry in snapshot:
        pts = entry.bev_obb_corners.astype(np.int32)
        cv2.fillConvexPoly(mask, pts, value)

    return mask if np.any(mask) else None
