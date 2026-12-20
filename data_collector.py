import carla
import numpy as np
import os
import time
import math
import json
import cv2
from collections import deque
from config import BEV_CONFIG, STATIC_RISK_CONFIG, VISIBILITY_CONFIG, BEV_FILTER_CONFIG, DEBUG_FUSION, TRIPLET_CONFIG, DATA_SAVE_CONFIG
from coordinate_utils import CoordinateConverter


# ============================================================================
# Triplet Buffer — rolling buffer with continuity validation
# ============================================================================

class TripletBuffer:
    """
    Rolling buffer that validates object continuity across frames before
    committing a (t-1, t, t+1) triplet to disk.
    """

    def __init__(self, cfg: dict):
        # V32: 增加 buffer_size 以支持 Stride=5 的回溯 (5+5+1=11)
        self._buf_size  = 15 
        self._tri_size  = int(cfg.get('triplet_size', 3))
        self._threshold = float(cfg.get('overlap_threshold', 0.80))
        self._min_veh   = int(cfg.get('min_vehicles', 1))
        self._slide     = int(cfg.get('slide_after_commit', 1))
        self._val_peds  = bool(cfg.get('validate_pedestrians', False))
        self._max_skip  = int(cfg.get('max_skip_before_reset', 20))
        self._buf: deque = deque()
        self._skip_cnt  = 0

    def push(self, frame: dict) -> None:
        self._buf.append(frame)
        while len(self._buf) > self._buf_size:
            self._buf.popleft()

    def try_commit(self):
        if len(self._buf) < self._tri_size:
            return None

        frames = [self._buf[i] for i in range(self._tri_size)]

        if self._check_continuity(frames):
            self._skip_cnt = 0
            for _ in range(self._slide):
                if self._buf:
                    self._buf.popleft()
            return frames
        else:
            self._skip_cnt += 1
            if self._skip_cnt >= self._max_skip:
                self._skip_cnt = 0
                self._buf.clear()
            else:
                if self._buf:
                    self._buf.popleft()
            return None

    def _check_continuity(self, frames: list) -> bool:
        base_ids = self._vehicle_ids(frames[0])
        if self._val_peds:
            base_ids |= self._ped_ids(frames[0])

        if len(base_ids) == 0:
            return True             
        if len(base_ids) < self._min_veh:
            return False            

        for frame in frames[1:]:
            cur_ids = self._vehicle_ids(frame)
            if self._val_peds:
                cur_ids |= self._ped_ids(frame)
            overlap = len(base_ids & cur_ids) / max(len(base_ids), 1)
            if overlap < self._threshold:
                return False
        return True

    @staticmethod
    def _vehicle_ids(frame: dict) -> set:
        return {o['actor_id'] for o in frame['objects'] if o['type'] == 'vehicle'}

    @staticmethod
    def _ped_ids(frame: dict) -> set:
        return {o['actor_id'] for o in frame['objects'] if o['type'] == 'pedestrian'}

    @staticmethod
    def compute_overlaps(frames: list) -> list:
        base_ids = TripletBuffer._vehicle_ids(frames[0])
        overlaps = []
        for frame in frames[1:]:
            cur_ids = TripletBuffer._vehicle_ids(frame)
            ov = len(base_ids & cur_ids) / max(len(base_ids), 1)
            overlaps.append(round(ov, 3))
        return overlaps


# ============================================================================
# DataCollector
# ============================================================================

class DataCollector:
    """
    Collects triplet frames (t-1, t, t+1) at 10 Hz (every 2 CARLA ticks).
    """

    def __init__(self, carla_world):
        self.world = carla_world
        self.triplet_count   = self._resume_progress()
        self.candidate_count = 0
        self.last_candidate_frame = 0
        self.tracked_objects = {}
        self.latest_static_risk = None
        self.latest_visibility_mask = None
        self.actor_registry = None

        cfg = TRIPLET_CONFIG
        self._cand_interval = int(cfg.get('candidate_every_frames', 2))
        self.triplet_buffer = TripletBuffer(cfg)
        
        # V13: 时序锁状态 (Actor ID -> {vis, frames_left, locked_by_occlusion})
        self._temporal_visibility_lock = {}
        # V16: 迟滞身份映射 (Actor ID -> {ue_id, potential_id, candidate_frames, consecutive_misses, last_frame})
        self._actor_to_instance_map = {}

    def _resume_progress(self) -> int:
        import re
        meta_dir = os.path.join(DATA_SAVE_CONFIG['base_dir'], 'triplet_meta')
        if not os.path.exists(meta_dir):
            return 0
            
        max_id = -1
        pattern = re.compile(r'^(\d+)\.json$')
        
        for filename in os.listdir(meta_dir):
            match = pattern.match(filename)
            if match:
                tid = int(match.group(1))
                if tid > max_id:
                    max_id = tid
        
        next_id = max_id + 1
        if next_id > 0:
            print(f"\n[Resume] 检测到已有数据，将从 Triplet ID {next_id:06d} 开始接续采集...")
        return next_id

    @property
    def sample_count(self) -> int:
        return self.triplet_count

    def collect_data(self):
        current_frame = self.world.get_frame_count()

        if self.last_candidate_frame == 0:
            self.last_candidate_frame = current_frame
            return False

        # V32: 采集端改为 10Hz 基准 (每 2 帧触发，对应 0.1s)
        if current_frame - self.last_candidate_frame < 2:
            return False

        if not self._wait_for_sensors():
            return False

        self.last_candidate_frame = current_frame
        self.candidate_count += 1

        candidate = self._collect_candidate_frame()
        if candidate is None:
            return False

        self.triplet_buffer.push(candidate)
        
        # V32: 多尺度采样逻辑 (40% Stride=1, 40% Stride=5, 20% Stride=2/3/4)
        import random
        r = random.random()
        if r < 0.40:
            # 密集组: {t-2, t-1, t} (Stride=1)
            strides = [1, 1]
        elif r < 0.80:
            # 稀疏组: {t-10, t-5, t} (Stride=5)
            strides = [5, 5]
        else:
            # 随机组: Stride 2, 3, 4
            s = random.choice([2, 3, 4])
            strides = [s, s]

        # 检查 buffer 是否足够覆盖所需的最大回溯深度
        max_needed = sum(strides) + 1
        if len(self.triplet_buffer._buf) < max_needed:
            return False

        # 从 buffer 尾部向前取样
        # t_idx = -1 (current), t_idx = -1 - strides[1] (prev), t_idx = -1 - strides[1] - strides[0] (prev2)
        idx_t2 = -1
        idx_t1 = -1 - strides[1]
        idx_t0 = -1 - strides[1] - strides[0]
        
        triplet_frames = [
            self.triplet_buffer._buf[idx_t0],
            self.triplet_buffer._buf[idx_t1],
            self.triplet_buffer._buf[idx_t2]
        ]

        if not self.triplet_buffer._check_continuity(triplet_frames):
            return False
            
        # V19: Triplet Consensus Purge
        # ... (后续 Purge 逻辑保持不变)
        # V20: 改为 mark_as_purged，不物理剔除，以便调试
        triplet_id = self.triplet_count
        all_actor_ids = set()
        for f in triplet_frames:
            for obj in f['objects']:
                all_actor_ids.add(obj['actor_id'])
        
        for aid in all_actor_ids:
            states = []
            actor_objs = []
            for f in triplet_frames:
                matching_obj = next((o for o in f['objects'] if o['actor_id'] == aid), None)
                if matching_obj:
                    states.append(matching_obj.get('visibility_state', 'none'))
                    actor_objs.append(matching_obj)
                else:
                    states.append('none')
            
            # V20.1: 如果三帧全 hidden/none，先检查反证豁免，避免误清理
            if all(s in ['hidden', 'none'] for s in states):
                has_counter_evidence = any([
                    obj.get('max_effective_vis', 0.0) > 0.08
                    or obj.get('max_group_sem_pixels', 0) >= 20
                    or (obj.get('best_camera') not in [None, 'NONE/MATCH', 'NONE/GATE'] and obj.get('best_camera') != '')
                    for obj in actor_objs
                ])
                # V20.11: 近场 Purge 保护 (10m 内物体不物理删除，仅转 GHOST)
                is_near_field = any(obj.get('dist_ego', 99) < 10.0 for obj in actor_objs)
                
                for f in triplet_frames:
                    matching_obj = next((o for o in f['objects'] if o['actor_id'] == aid), None)
                    if matching_obj:
                        if has_counter_evidence or is_near_field:
                            matching_obj['is_ghost'] = True
                        else:
                            matching_obj['is_purged'] = True
                if has_counter_evidence or is_near_field:
                    tag = "GHOST (counter evidence found)" if has_counter_evidence else "GHOST (near-field protect)"
                    print(f"[V21.1 PurgeGuard] Actor {aid} (type={actor_objs[0].get('type_id')}) hidden-all-frames but kept as {tag}")
                else:
                    print(f"[V21.1 Purge] Actor {aid} (type={actor_objs[0].get('type_id')}) purged (hidden across triplet, no counter evidence)")
            else:
                # 即使没被 purged，如果是瞬时遮挡，打上 ghost 标记
                for f in triplet_frames:
                    matching_obj = next((o for o in f['objects'] if o['actor_id'] == aid), None)
                    if matching_obj and matching_obj.get('visibility_state') in ['hidden', 'none']:
                        matching_obj['is_ghost'] = True

        # V32: 记录采样步长信息
        for f_idx, f in enumerate(triplet_frames):
            f['stride_to_next'] = strides[f_idx] if f_idx < 2 else 0

        self.triplet_count += 1
        self._save_triplet(triplet_frames, triplet_id)

        overlaps      = TripletBuffer.compute_overlaps(triplet_frames)
        base_veh_ids  = TripletBuffer._vehicle_ids(triplet_frames[0])

        print(
            f"[Triplet] id={triplet_id:06d}  "
            f"strides={strides}  "
            f"carla_frames=[{triplet_frames[0]['carla_frame']},"
            f"{triplet_frames[1]['carla_frame']},"
            f"{triplet_frames[2]['carla_frame']}]  "
            f"vehicles_t0={len(base_veh_ids)}  "
            f"overlap={overlaps}"
        )

        return {
            'triplet_id':   triplet_id,
            'frames':       triplet_frames,
            'overlap_t0_t1': overlaps[0] if len(overlaps) > 0 else 1.0,
            'overlap_t0_t2': overlaps[1] if len(overlaps) > 1 else 1.0,
            'n_vehicles_t0': len(base_veh_ids),
        }

    def _collect_candidate_frame(self):
        """
        Collect all data for one candidate frame (V15: Guarded Multi-Vote).
        """
        try:
            packet = self.world.get_aligned_sensor_packet()
            if packet is None: return None
            
            fid = packet['frame_id']
            sem_raw = packet['bev_semantic']
            dep_raw = packet['bev_depth']
            images = packet['rgb']
            instances = packet.get('instance')

            # --- V15: 物理对齐偏移 ---
            offset = TRIPLET_CONFIG.get('alignment_offset', 1)
            aligned_snapshot = []
            if self.actor_registry is not None:
                raw_snap = self.actor_registry.get_snapshot(fid - offset)
                if raw_snap:
                    unique_dict = {}
                    for state in raw_snap:
                        if state.actor_id not in unique_dict or state.dist_ego < unique_dict[state.actor_id].dist_ego:
                            unique_dict[state.actor_id] = state
                    aligned_snapshot = list(unique_dict.values())

            # P0: Semantic Integrity Check (数据齐全度断言)
            sem_maps = packet.get('semantic')
            if sem_maps is None or len(sem_maps) < 4:
                missing = 4 - (len(sem_maps) if sem_maps else 0)
                print(f"  [SemanticProbe] WARNING: frame={fid} is missing {missing} semantic maps! Visibility will degrade.")
            
            # 4. Process semantic for visibility fallback
            from bev_semantic_processor_impl import BEVSemanticProcessor, normalize_bev_semantic_ids
            if not hasattr(self, 'bev_processor'):
                self.bev_processor = BEVSemanticProcessor(self.world, self.world.ego_vehicle)
            
            semantic_normalized = normalize_bev_semantic_ids(sem_raw)

            # 5. Compute visibility using V20 Rigorous & Motion-Compensated Logic
            if instances is not None and VISIBILITY_CONFIG.get('use_instance_verification', False):
                sem_maps = packet.get('semantic')
                self._compute_actor_visibility_v20(aligned_snapshot, instances, sem_maps, fid, semantic_normalized)

            # 6. Convert to objects_data
            objects_data = []
            for state in aligned_snapshot:
                objects_data.append({
                    'type': state.category,
                    'location': [state.ego_x, state.ego_y, state.ego_z],
                    'velocity': [state.vx, state.vy, state.vz],
                    'speed': state.speed,
                    'size': [state.half_length * 2, state.half_width * 2, state.half_height * 2],
                    'yaw': state.yaw_ego,
                    'actor_id': state.actor_id,
                    'type_id': state.type_id,
                    'bev_obb_corners': state.bev_obb_corners,
                    'visibility_raw': state.visibility_raw,
                    'visibility_ema': state.visibility_ema,
                    'visibility_state': state.visibility_state,
                    'occluded_by_id': state.occluded_by_id,
                    'target_id_ratio': state.target_id_ratio,
                    'best_camera': state.best_camera,
                    'sampled_pixel': state.sampled_pixel,
                    'camera_visibility_scores': state.camera_visibility_scores,
                    'camera_sampled_pixels': state.camera_sampled_pixels,
                    'camera_pixel_ids': state.camera_pixel_ids,
                    'bbox_probes_ego': state.bbox_probes_ego,
                    'max_effective_vis': getattr(state, 'max_effective_vis', 0.0),
                    'max_group_sem_pixels': getattr(state, 'max_group_sem_pixels', 0),
                })

            # 7. Process static risk (V15: 移除 1.05x 膨胀，使用 1.0x 物理强刷)
            semantic_static, dynamic_mask = self.bev_processor.dynamic_detector.remove_dynamic_objects(semantic_normalized, aligned_snapshot)
            static_risk = self.bev_processor.static_processor.process(
                semantic_static,
                depth_frame=dep_raw,
                dynamic_objects_mask=dynamic_mask,
                frame_id=str(fid).zfill(6),
                physical_snapshot=aligned_snapshot
            )

            ego_tf = self.world.ego_vehicle.get_transform()
            ego_v  = self.world.ego_vehicle.get_velocity()
            ego_ang = self.world.ego_vehicle.get_angular_velocity()
            
            yaw_rad = math.radians(ego_tf.rotation.yaw)
            cos_y, sin_y = math.cos(-yaw_rad), math.sin(-yaw_rad)
            
            # 速度转换为自车坐标系
            ego_velocity = [cos_y * ego_v.x - sin_y * ego_v.y, sin_y * ego_v.x + cos_y * ego_v.y, ego_v.z]
            # 角速度 (CARLA 返回的是世界系 deg/s，转为 rad/s)
            # 注意：对于 BEV 投影，我们主要关心绕 Z 轴的旋转 (yaw_rate)
            yaw_rate = math.radians(ego_ang.z)

            bev_semantic_debug = semantic_normalized.copy() if DEBUG_FUSION.get('enable') else None

            return {
                'images':          images,
                'objects':         objects_data,
                'static_risk':     static_risk,
                'visibility_mask': None,
                'ego_velocity':    ego_velocity,
                'yaw_rate':        yaw_rate,
                'carla_frame':     fid,
                'bev_semantic_debug': bev_semantic_debug,
            }
        except Exception as e:
            print(f"  [候选帧] 采集失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _compute_actor_visibility_v20(self, snapshot, camera_instances, camera_semantic, frame_id, bev_semantic):
        """
        V20: Motion-Compensated & State-Downgraded (运动补偿与状态降级)
        包含：运动补偿投影、时序锁状态降级、两轮车家族多ID、联合分选相机。
        """
        calibs = {}
        for cam in ['front', 'left', 'right', 'rear']:
            K, M_ego_cam, P = self.world.get_camera_calibration(cam, frame_id)
            if P is None: continue
            R, t = M_ego_cam[:3, :3].astype(np.float64), M_ego_cam[:3, 3].astype(np.float64)
            calibs[cam] = {'P': P, 'origin': -R.T @ t, 'fwd': R[2, :3]}

        # 配置加载
        from config import SYNC_CONFIG
        fixed_dt = float(SYNC_CONFIG.get('fixed_delta_seconds', 0.05))
        offset = int(TRIPLET_CONFIG.get('alignment_offset', 1))
        # 0.8 为保守补偿系数，仅对速度 > 1.0 m/s 的目标开启
        comp_dt = fixed_dt * offset * 0.8

        z_min = float(VISIBILITY_CONFIG.get('z_clip_min', 0.1))
        min_corners = int(VISIBILITY_CONFIG.get('min_valid_corners', 2))
        base_shrink = float(VISIBILITY_CONFIG.get('roi_shrink_factor', 0.05))
        filling_factors = VISIBILITY_CONFIG.get('category_filling_factors', {'default': 0.5})
        low_th = float(VISIBILITY_CONFIG.get('hard_occlusion_threshold', 0.15))
        bike_low_th = float(VISIBILITY_CONFIG.get('hard_occlusion_threshold_bicycle', 0.07))
        high_th = float(VISIBILITY_CONFIG.get('full_visible_threshold', 0.5))
        bike_high_th = float(VISIBILITY_CONFIG.get('visible_threshold_bicycle', 0.25))
        skeleton_score_scale = float(VISIBILITY_CONFIG.get('skeleton_score_roi_scale', 1.0))
        skeleton_boot_px = int(VISIBILITY_CONFIG.get('skeleton_bootstrap_min_px', 8))
        skeleton_boot_center = float(VISIBILITY_CONFIG.get('skeleton_bootstrap_center_dist_px', 18.0))
        skeleton_boot_confirm = int(VISIBILITY_CONFIG.get('skeleton_bootstrap_confirm_frames', 2))
        
        groups = VISIBILITY_CONFIG.get('semantic_groups', {})
        group_4w = set(groups.get('group_4w', (14, 15, 16, 17)))
        group_human = set(groups.get('group_human', (12, 13, 18, 19)))
        # V20.14: 扩展人类组，Vespa 经常被标为 13
        group_human.add(13)
        # V20.9: 语义容错辅助组 (Other=3, Buildings=1, Fences=2)
        group_human_soft = {3}
        group_human_corrupted = {1, 2}
        
        lock_max_f = int(VISIBILITY_CONFIG.get('temporal_lock_frames', 5))
        lock_decay = float(VISIBILITY_CONFIG.get('temporal_lock_decay', 0.75))
        hysteresis_th = int(VISIBILITY_CONFIG.get('remapping_hysteresis_frames', 3))
        evict_th = int(VISIBILITY_CONFIG.get('forced_eviction_frames', 2))
        near_clamp = float(VISIBILITY_CONFIG.get('near_field_clamped_weight', 0.7))
        near_radius = float(VISIBILITY_CONFIG.get('near_field_radius', 8.0))
        min_match_w = float(VISIBILITY_CONFIG.get('azimuth_min_match_weight', 0.1))
        instant_remap_th = float(VISIBILITY_CONFIG.get('instant_remap_ratio', 0.5))
        # V20.2: 两轮车轻微放宽 remap 门槛（B 的小幅放宽）
        hysteresis_th_skeleton = max(1, hysteresis_th - 1)
        instant_remap_th_skeleton = max(0.25, instant_remap_th - 0.2)

        # 1. 深度排序与运动补偿预处理 (同前)
        actor_rois = {cam: {} for cam in calibs}
        for state in snapshot:
            # 运动补偿：预测当前相机帧的物理位置
            speed_sq = state.vx**2 + state.vy**2
            use_comp = speed_sq > 1.0 # 速度门槛：1.0 m/s
            pred_x = state.ego_x + state.vx * comp_dt if use_comp else state.ego_x
            pred_y = state.ego_y + state.vy * comp_dt if use_comp else state.ego_y
            obj_pos = np.array([pred_x, pred_y, state.ego_z])
            
            for cam_name, calib in calibs.items():
                if state.bbox_corners_ego is None: continue
                dx, dy = pred_x - state.ego_x, pred_y - state.ego_y
                comp_corners = state.bbox_corners_ego.copy()
                comp_corners[:, 0] += dx
                comp_corners[:, 1] += dy
                
                corners_hom = np.vstack([comp_corners.T, np.ones((1, 8))])
                pts_c = calib['P'] @ corners_hom
                zc = pts_c[2, :]
                if np.count_nonzero(zc > z_min) < min_corners: continue
                uc, vc = pts_c[0, zc>z_min] / zc[zc>z_min], pts_c[1, zc>z_min] / zc[zc>z_min]
                hull = cv2.convexHull(np.stack([uc, vc], axis=1).astype(np.float32)).astype(np.int32)
                rx, ry, rw, rh = cv2.boundingRect(hull)
                
                group_tag = 'human' if (state.category in ['pedestrian', 'cyclist'] or 'bicycle' in state.type_id or 'motorcycle' in state.type_id) else '4w'
                actor_rois[cam_name][state.actor_id] = {
                    'rect': (rx, ry, rw, rh), 'dist': np.linalg.norm(obj_pos - calib['origin']),
                    'group': group_tag, 'pred_pos': obj_pos, 'center_img': ((rx+rw/2), (ry+rh/2))
                }

        # V20.13: UID 全局排他性归属预处理 (UID Ownership) - 深度优先
        # 解决多人“分食”同一两轮车像素导致的误检，同时支持深度排序
        uid_ownership = {cam: {} for cam in calibs} # (cam, uid) -> (actor_id, dist_3d)
        for cam_name in calibs:
            ins_img = camera_instances[cam_name]
            if ins_img is None: continue
            for aid, roi_info in actor_rois[cam_name].items():
                rx, ry, rw, rh = roi_info['rect']
                h_img, w_img = ins_img.shape
                ix1, iy1 = max(0, rx), max(0, ry)
                ix2, iy2 = min(w_img, rx + rw), min(h_img, ry + rh)
                if ix2 <= ix1 or iy2 <= iy1: continue
                
                sx, sy, sw, sh = ix1, iy1, ix2 - ix1, iy2 - iy1
                roi_ins_small = ins_img[int(sy):int(sy+sh), int(sx):int(sx+sw)]
                u_ids = np.unique(roi_ins_small)
                dist_3d = roi_info['dist']
                cx_roi, cy_roi = roi_info['center_img']
                
                for uid in u_ids:
                    if uid == 0: continue
                    # V20.14: 深度优先，但增加“中心偏离”惩罚，防止大 ROI 边缘劫持
                    ys, xs = np.where(roi_ins_small == uid)
                    if xs.size == 0: continue
                    uid_cx, uid_cy = np.mean(xs) + sx, np.mean(ys) + sy
                    dist_to_center = math.hypot(uid_cx - cx_roi, uid_cy - cy_roi)
                    
                    # 归属权得分：越小越优先。10像素偏离相当于 0.5米深度
                    score_depth = dist_3d + (dist_to_center * 0.05)
                    
                    if uid not in uid_ownership[cam_name] or score_depth < uid_ownership[cam_name][uid][1]:
                        uid_ownership[cam_name][uid] = (aid, score_depth)

        for state in snapshot:
            best_cam_evidence = {"vis": 0.0, "cam": None, "px": None, "state": "hidden", "weight": -1.0, "score": -1.0}
            camera_scores = {}
            camera_diag = {}
            
            type_id_lower = state.type_id.lower()
            sub_cat = 'default'
            if 'truck' in type_id_lower: sub_cat = 'truck'
            # V20.6: 极大扩展示范型号，作为初始先验暗示
            elif any(k in type_id_lower for k in [
                'bicycle', 'motorcycle', 'rider', 'cyclist', 'vespa', 'scooter', 
                'yamaha', 'kawasaki', 'harley', 'diamondback', 'bh', 'gazelle', 'crossbike'
            ]):
                sub_cat = 'bicycle'
            elif state.category == 'vehicle': sub_cat = 'vehicle'
            elif state.category == 'pedestrian': sub_cat = 'pedestrian'
            
            # 初始判定（后续会被像素证据动态修正）
            is_skeleton_initial = sub_cat in ['bicycle', 'pedestrian', 'motorcycle']
            if any(k in type_id_lower for k in ['rider', 'cyclist']): is_skeleton_initial = True
            # 与 is_skeleton_initial 对齐；每路相机循环开头会再次重置，避免上一相机动态结果污染 ROI
            is_skeleton = is_skeleton_initial
            filling = float(filling_factors.get(sub_cat, filling_factors.get('default', 0.5)))
            curr_high_th = bike_high_th if sub_cat == 'bicycle' else high_th
            curr_low_th = bike_low_th if sub_cat in ['bicycle', 'motorcycle'] else low_th
            curr_group_name = 'human' if is_skeleton_initial else '4w'
            max_group_sem_pixels = 0
            max_effective_vis = 0.0

            state.visibility_state, state.occluded_by_id, state.target_id_ratio = "none", None, 0.0
            map_entry = self._actor_to_instance_map.get(
                state.actor_id,
                {'ue_id': None, 'ue_ids': [], 'potential_id': None, 'candidate_frames': 0, 'consecutive_misses': 0, 'last_cam': None, 'human_fingerprint': False}
            )
            mapped_ue_id = map_entry.get('ue_id')
            mapped_ue_ids = list(map_entry.get('ue_ids', []))
            if mapped_ue_id is not None and mapped_ue_id not in mapped_ue_ids:
                mapped_ue_ids.insert(0, mapped_ue_id)
            prev_best_cam = map_entry.get('last_cam')

            dist_ego = np.linalg.norm([state.ego_x, state.ego_y])
            bootstrap_state = "none"

            for cam_name, calib in calibs.items():
                ins_img, sem_img = camera_instances[cam_name], camera_semantic.get(cam_name)
                if ins_img is None: continue
                h, w = ins_img.shape
                if cam_name not in actor_rois or state.actor_id not in actor_rois[cam_name]: continue
                
                # 每路相机独立：ROI/padding 先按先验，再在语义块内用证据更新 is_skeleton
                is_skeleton = is_skeleton_initial
                
                # 2. 权重门控 (使用补偿后的位置)
                roi_data = actor_rois[cam_name][state.actor_id]
                obj_pos_pred = roi_data['pred_pos']
                to_obj = obj_pos_pred - calib['origin']
                dist_c = roi_data['dist']
                cos_val = np.dot(calib['fwd'], to_obj) / max(dist_c, 1e-6)
                cam_weight = max(cos_val, min(near_clamp, 1.0 - dist_c / near_radius))
                cam_weight = max(cam_weight, min_match_w)
                if cos_val < -0.2: continue # 严格剔除背后物体

                # V20.10: 给予前视相机“主权加成”，解决重叠区相机调用跳变问题
                # 对于前方 60 度以内的物体，前视相机权重额外增加，使其在证据相等时胜出
                cam_priority_bonus = 0.15 if (cam_name == 'front' and cos_val > 0.5) else 0.0
                
                # 3. 自适应 ROI Padding
                rx, ry, rw, rh = roi_data['rect']
                vel_padding = int(np.linalg.norm([state.vx, state.vy]) * 0.15)
                padding = int(np.clip(25.0 / (dist_ego + 1.0), 4, 12)) + vel_padding if is_skeleton else vel_padding
                ix1, iy1, ix2, iy2 = max(0, rx-padding), max(0, ry-padding), min(w, rx+rw+padding), min(h, ry+rh+padding)
                if ix2 <= ix1 or iy2 <= iy1: continue
                
                iw, ih = ix2 - ix1, iy2 - iy1
                if not is_skeleton:
                    sx = int(ix1 + iw * base_shrink)
                    sy = int(iy1 + ih * base_shrink)
                    sw = int(iw * (1 - 2 * base_shrink))
                    sh = int(ih * (1 - 2 * base_shrink))
                else:
                    sx, sy = ix1, iy1
                    sw, sh = iw, ih
                if sw <= 0 or sh <= 0: continue
                roi_ins, roi_sem = ins_img[sy:sy+sh, sx:sx+sw], sem_img[sy:sy+sh, sx:sx+sw] if sem_img is not None else None

                # 4. 精确共生豁免 (V18: 仅 Human 内部豁免)
                blacklist_ids = set()
                for other_id, other_roi in actor_rois[cam_name].items():
                    if other_id == state.actor_id: continue
                    if curr_group_name == 'human' and other_roi['group'] == 'human':
                        continue
                    
                    if other_roi['dist'] < dist_c - 0.5:
                        ox1, oy1, ow, oh = other_roi['rect']
                        inter_x1, inter_y1 = max(rx, ox1), max(ry, oy1)
                        inter_x2, inter_y2 = min(rx+rw, ox1+ow), min(ry+rh, oy1+oh)
                        if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                            inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                            if inter_area / (rw * rh) > 0.1:
                                other_ue_id = self._actor_to_instance_map.get(other_id, {}).get('ue_id')
                                if other_ue_id: blacklist_ids.add(other_ue_id)

                # 5. 语义计算 (V20.9: 身份锚定与语义容错)
                u_ids, u_counts = np.unique(roi_ins, return_counts=True)
                px_4w, px_human = 0, 0
                matched_counts_4w, matched_counts_human = [], []
                raw_uid_counts = [] # (uid, total_count, h_px, 4w_px)
                cx_img, cy_img = (ix1+ix2)/2, (iy1+iy2)/2
                
                # 获取历史指纹：该 Actor 之前是否被确认过是人类
                is_historically_human = map_entry.get('human_fingerprint', False)

                for uid, count in zip(u_ids, u_counts):
                    if uid == 0 or uid in blacklist_ids: continue
                    
                    # V20.14: UID 排他性归属验证 (逻辑松绑)
                    # 1. 身份豁免：如果本来就是我的 ID，永远计入。
                    # 2. 自由探索：如果我还没建立任何映射，允许查看所有像素以点火。
                    # 3. 归属劫持：只有当我已有了身份，且别人离这个 ID 更近时，才跳过。
                    is_my_id = (uid == mapped_ue_id or uid in mapped_ue_ids)
                    is_searching = (mapped_ue_id is None and not mapped_ue_ids)
                    owner_aid, _ = uid_ownership[cam_name].get(uid, (None, 999))
                    
                    if not is_my_id and not is_searching and owner_aid is not None and owner_aid != state.actor_id:
                        continue

                    if roi_sem is not None:
                        uid_mask_raw = (roi_ins == uid)
                        uid_sem_raw = roi_sem[uid_mask_raw]
                        if uid_sem_raw.size == 0: continue
                        
                        # 统计各类像素
                        u_px_human_real = np.count_nonzero(np.isin(uid_sem_raw, list(group_human)))
                        u_px_4w = np.count_nonzero(np.isin(uid_sem_raw, list(group_4w)))
                        u_px_other = np.count_nonzero(np.isin(uid_sem_raw, list(group_human_soft)))
                        u_px_corrupted = np.count_nonzero(np.isin(uid_sem_raw, list(group_human_corrupted)))
                        
                        raw_uid_counts.append((int(uid), int(count), int(u_px_human_real), int(u_px_4w)))

                        # V20.9: 身份锚定判定
                        is_currently_human = (u_px_human_real >= 2)
                        is_strong_mapped = (uid in mapped_ue_ids)
                        
                        # 两轮车证据：只有具备身份锚定（现在是人或曾经是人）或强绑定映射时，才允许辅助证据
                        if is_currently_human or is_historically_human or (is_skeleton and is_strong_mapped):
                            u_px_evidence = u_px_human_real + u_px_other
                            # 如果已经映射上且是骨架物体，甚至允许计入被误标为建筑/围栏的像素（Act 74 案例）
                            if is_skeleton and is_strong_mapped:
                                u_px_evidence += u_px_corrupted
                            
                            if u_px_evidence >= 5 or (u_px_evidence / count > 0.15):
                                # 对骨架类执行膨胀验证
                                kernel = np.ones((3, 3), np.uint8)
                                dilated_mask = cv2.dilate(uid_mask_raw.astype(np.uint8), kernel, iterations=1).astype(bool)
                                uid_sem_dilated = roi_sem[dilated_mask]
                                sem_ratio = np.count_nonzero(np.isin(uid_sem_dilated, list(group_human))) / len(uid_sem_dilated)
                                px_human += u_px_evidence
                                matched_counts_human.append((int(uid), int(u_px_evidence), sem_ratio))
                                
                                # 更新历史指纹：如果本帧抓到了真实的人类语义，固化身份
                                if u_px_human_real >= 3:
                                    map_entry['human_fingerprint'] = True
                        
                        # 四轮车证据 (保持原样)
                        if u_px_4w >= 15 or (u_px_4w / count > 0.4):
                            sem_ratio = u_px_4w / count
                            px_4w += u_px_4w
                            matched_counts_4w.append((int(uid), int(u_px_4w), sem_ratio))
                    else:
                        raw_uid_counts.append((int(uid), int(count), 0, 0))

                # V20.9: 动态决定本帧通道
                is_skeleton = is_skeleton_initial
                if px_human > px_4w * 1.2 and px_human >= 5:
                    is_skeleton = True
                elif px_4w > px_human * 2.0 and px_4w >= 15:
                    is_skeleton = False
                
                # 设置当前通道参数
                curr_high_th = bike_high_th if is_skeleton else high_th
                curr_low_th = bike_low_th if is_skeleton else low_th
                filling = float(filling_factors.get('bicycle' if is_skeleton else 'vehicle', 0.5))
                group_sem_pixels = px_human if is_skeleton else px_4w
                matched_uid_counts = matched_counts_human if is_skeleton else matched_counts_4w
                candidate_ids = [uid for uid, _, _ in sorted(matched_uid_counts, key=lambda x: x[1], reverse=True)[:2]]
                candidate_id = candidate_ids[0] if candidate_ids else None
                max_group_sem_pixels = max(max_group_sem_pixels, int(group_sem_pixels))

                # V20.8: 鲁棒的语义受限 Bootstrap
                if not candidate_ids and raw_uid_counts:
                    raw_uid_counts.sort(key=lambda x: x[1], reverse=True)
                    boot_uid, boot_total, boot_h_px, boot_4w_px = raw_uid_counts[0]
                    
                    # 提前计算中心距，解决变量未定义问题
                    boot_mask = (roi_ins == boot_uid)
                    ys, xs = np.where(boot_mask)
                    center_dist = 999.0
                    if xs.size > 0:
                        uid_cx, uid_cy = float(np.mean(xs) + sx), float(np.mean(ys) + sy)
                        center_dist = math.hypot(uid_cx - cx_img, uid_cy - cy_img)

                    # V20.10: 几何优先点火 (Geometry-First Ignition)
                    # V21.1: 近场“盲信点火”(3m以内)，只要有极少量像素即点火，保住近场静止目标
                    is_human_sem = (boot_h_px >= 5)
                    is_near_field_trust = (is_skeleton and dist_c < 3.0 and boot_total >= 5)
                    is_geometry_match = (is_skeleton and boot_total >= 15 and center_dist <= 12.0)
                    is_missing_sem = (roi_sem is None)
                    
                    can_ignite = False
                    if is_human_sem or is_geometry_match or is_near_field_trust:
                        can_ignite = True
                        if is_geometry_match or is_near_field_trust:
                            map_entry['human_fingerprint'] = True # 几何匹配或近场盲信即固化指纹
                    elif is_missing_sem:
                        if boot_total >= (skeleton_boot_px * 2) and center_dist <= (skeleton_boot_center * 0.7):
                            can_ignite = True
                    
                    if can_ignite:
                        if boot_total >= skeleton_boot_px or is_near_field_trust:
                            candidate_id = int(boot_uid)
                            candidate_ids = [candidate_id]
                            group_sem_pixels = int(boot_total * 0.85)
                            matched_uid_counts = [(candidate_id, int(boot_total), -2.0)] # -2 表示 bootstrap
                            bootstrap_state = f"seed(uid={candidate_id},h_px={boot_h_px},geo={is_geometry_match},trust={is_near_field_trust})"

                # 6. 强证据瞬时重映射 (V18)
                # V20.1: 搜索 ROI 与评分 ROI 分离，避免两轮车分母过大
                score_scale = skeleton_score_scale if is_skeleton else 1.0
                score_w = max(1, min(sw, int(max(1, rw) * score_scale)))
                score_h = max(1, min(sh, int(max(1, rh) * score_scale)))
                expected_pixels = score_w * score_h * filling
                group_ratio_dense = group_sem_pixels / max(expected_pixels, 1e-6)
                # V20.1: 两轮车稀疏通道评分（对骨架目标更稳健）
                sparse_norm = max(24.0, math.sqrt(max(score_w * score_h, 1.0)) * 6.0)
                group_ratio_sparse = group_sem_pixels / sparse_norm if is_skeleton else 0.0
                group_ratio = max(group_ratio_dense, group_ratio_sparse if is_skeleton else group_ratio_dense)
                
                if is_skeleton:
                    if candidate_ids:
                        candidate_id = candidate_ids[0]
                        is_bootstrap_candidate = bool(matched_uid_counts and matched_uid_counts[0][2] <= -1.0)
                        current_px = sum(np.count_nonzero(roi_ins == uid) for uid in mapped_ue_ids) if mapped_ue_ids else 0
                        if is_bootstrap_candidate and not mapped_ue_ids:
                            if candidate_id == map_entry.get('potential_id'):
                                map_entry['candidate_frames'] += 1
                            else:
                                map_entry.update({'potential_id': candidate_id, 'candidate_frames': 1})
                            if map_entry.get('candidate_frames', 0) >= skeleton_boot_confirm:
                                mapped_ue_ids = [candidate_id]
                                mapped_ue_id = candidate_id
                                map_entry.update({'ue_id': mapped_ue_id, 'ue_ids': mapped_ue_ids, 'potential_id': None, 'candidate_frames': 0, 'consecutive_misses': 0})
                                bootstrap_state = f"confirm(uid={candidate_id})"
                        elif current_px == 0 and group_ratio > instant_remap_th_skeleton:
                            mapped_ue_ids = list(dict.fromkeys(candidate_ids[:2]))
                            mapped_ue_id = mapped_ue_ids[0]
                            map_entry.update({'ue_id': mapped_ue_id, 'ue_ids': mapped_ue_ids, 'potential_id': None, 'candidate_frames': 0, 'consecutive_misses': 0})
                        elif candidate_id == map_entry.get('potential_id'):
                            map_entry['candidate_frames'] += 1
                            if map_entry['candidate_frames'] >= hysteresis_th_skeleton:
                                mapped_ue_ids = list(dict.fromkeys(candidate_ids[:2]))
                                mapped_ue_id = mapped_ue_ids[0]
                                map_entry.update({'ue_id': mapped_ue_id, 'ue_ids': mapped_ue_ids, 'consecutive_misses': 0})
                        else:
                            map_entry.update({'potential_id': candidate_id, 'candidate_frames': 1})
                elif candidate_id is not None:
                    if mapped_ue_id is None:
                        mapped_ue_id = candidate_id
                        map_entry.update({'ue_id': mapped_ue_id, 'potential_id': None, 'candidate_frames': 0, 'consecutive_misses': 0})
                    elif candidate_id != mapped_ue_id:
                        current_px = np.count_nonzero(roi_ins == mapped_ue_id) if mapped_ue_id else 0
                        if current_px == 0 and group_ratio > instant_remap_th:
                            print(f"[V19 Switch] Actor {state.actor_id} INSTANT switched {mapped_ue_id}->{candidate_id} (ratio={group_ratio:.2f})")
                            mapped_ue_id = candidate_id
                            map_entry.update({'ue_id': mapped_ue_id, 'candidate_frames': 0, 'consecutive_misses': 0})
                        elif candidate_id == map_entry.get('potential_id'):
                            map_entry['candidate_frames'] += 1
                            if map_entry['candidate_frames'] >= hysteresis_th:
                                mapped_ue_id = candidate_id
                                map_entry.update({'ue_id': mapped_ue_id, 'consecutive_misses': 0})
                        else:
                            map_entry.update({'potential_id': candidate_id, 'candidate_frames': 1})

                if is_skeleton and mapped_ue_ids:
                    target_pixels = sum(np.count_nonzero(roi_ins == uid) for uid in mapped_ue_ids)
                else:
                    target_pixels = np.count_nonzero(roi_ins == mapped_ue_id) if mapped_ue_id else 0
                target_ratio = target_pixels / max(expected_pixels, 1e-6)
                
                if (mapped_ue_id or (is_skeleton and mapped_ue_ids)) and target_pixels == 0:
                    map_entry['consecutive_misses'] += 1
                    if is_skeleton and map_entry['consecutive_misses'] >= evict_th and candidate_ids and group_ratio > 0.2:
                        mapped_ue_ids = list(dict.fromkeys(candidate_ids[:2]))
                        mapped_ue_id = mapped_ue_ids[0]
                        map_entry.update({'ue_id': mapped_ue_id, 'ue_ids': mapped_ue_ids, 'consecutive_misses': 0})
                    elif (not is_skeleton) and map_entry['consecutive_misses'] >= evict_th and group_ratio > 0.3:
                        mapped_ue_id = candidate_id
                        map_entry.update({'ue_id': mapped_ue_id, 'consecutive_misses': 0})
                else:
                    map_entry['consecutive_misses'] = 0

                effective_vis = max(target_ratio, group_ratio * (1.0 if is_skeleton else 0.8))
                
                # V20.13: 精准近场补偿 (放宽至“含金量”点火)
                if is_skeleton and dist_c < 3.5:
                    if target_pixels > 0 or group_sem_pixels > 8:
                        effective_vis = max(effective_vis, 1.2)
                
                effective_vis = float(np.clip(effective_vis, 0.0, 1.5))
                max_effective_vis = max(max_effective_vis, effective_vis)
                
                # V20.12: 最佳相机选择优先级重构 (Pixel-First Priority)
                # 优先级排序：1. 抓到真身 ID (权重 10)； 2. 抓到语义组证据 (权重 2)； 3. 几何/主权得分
                has_target = 1.0 if target_pixels > 0 else 0.0
                has_group = 1.0 if group_sem_pixels > 5 else 0.0
                evidence_priority = (has_target * 10.0) + (has_group * 2.0)
                
                # V20.13: 状态更新逻辑下移，确保补偿后的最终分数参与状态判定
                current_state = "hidden"
                if effective_vis > curr_high_th: current_state = "visible"
                elif effective_vis > curr_low_th: current_state = "partial"

                camera_score = (effective_vis * (cam_weight + cam_priority_bonus)) + evidence_priority
                if effective_vis > 0.001:
                    camera_score += (0.05 if prev_best_cam == cam_name else 0.0)
                
                camera_scores[cam_name] = camera_score
                camera_diag[cam_name] = {
                    'weight': round(float(cam_weight), 3), 'group_px': int(group_sem_pixels), 'target_px': int(target_pixels),
                    'exp': round(float(expected_pixels), 1), 'dense': round(float(group_ratio_dense), 3),
                    'sparse': round(float(group_ratio_sparse), 3) if is_skeleton else 0.0, 'target': round(float(target_ratio), 3),
                    'eff': round(float(effective_vis), 3), 'score': round(float(camera_score), 3),
                    'cand': int(candidate_id) if candidate_id is not None else None, 'top3': matched_uid_counts[:3],
                }

                # [SemanticProbe] 针对 GPX==0 的 actor 打印 ROI 内真实的语义/实例分布
                if group_sem_pixels == 0 and cam_weight > 0.4 and roi_sem is not None:
                    u_sems, sem_counts = np.unique(roi_sem, return_counts=True)
                    sem_dist = dict(zip(u_sems.tolist(), sem_counts.tolist()))
                    if is_skeleton_initial or sub_cat != 'default':
                        u_ins_dbg, ins_counts_dbg = np.unique(roi_ins, return_counts=True)
                        ins_dist = sorted(zip(u_ins_dbg.tolist(), ins_counts_dbg.tolist()), key=lambda x: x[1], reverse=True)[:3]
                        fingerprint = "Human" if map_entry.get('human_fingerprint') else "None"
                        print(f"  [SemanticProbe] Act:{state.actor_id} Cam:{cam_name} GPX:0 | Labels: {sem_dist} | TopIns: {ins_dist} | Hist: {fingerprint}")

                if cam_weight > 0.1 and camera_score > best_cam_evidence["score"]:
                    best_cam_evidence = {
                        "vis": effective_vis, "cam": cam_name, "px": (int(cx_img), int(cy_img)),
                        "state": current_state, "ratio": target_ratio, "weight": cam_weight, "score": camera_score
                    }
                elif best_cam_evidence["cam"] is None or cam_weight > best_cam_evidence["weight"]:
                    best_cam_evidence["weight"] = cam_weight
                    if best_cam_evidence["vis"] <= 0: best_cam_evidence["cam"] = cam_name

            # 7. Final Update & Lock (V20: 时序锁状态降级)
            final_vis = 0.0
            is_memory_evidence = False
            if best_cam_evidence["vis"] > 0:
                final_vis = best_cam_evidence["vis"]
                map_entry['last_frame'] = frame_id
                self._temporal_visibility_lock[state.actor_id] = {'vis': final_vis, 'frames_left': lock_max_f}
            else:
                if state.actor_id in self._temporal_visibility_lock:
                    lock = self._temporal_visibility_lock[state.actor_id]
                    if lock['frames_left'] > 0:
                        lock['vis'] *= lock_decay
                        lock['frames_left'] -= 1
                        final_vis = lock['vis']
                        is_memory_evidence = True
            
            # V20: 状态降级逻辑 —— 如果证据来自 Memory，强制设为 HIDDEN，加速 Purge 触发
            if is_memory_evidence:
                best_cam_evidence["state"] = "hidden"

            map_entry['last_cam'] = best_cam_evidence["cam"] or map_entry.get('last_cam')
            if is_skeleton:
                map_entry['ue_ids'] = list(dict.fromkeys(mapped_ue_ids[:2]))
                if map_entry['ue_ids'] and map_entry.get('ue_id') not in map_entry['ue_ids']:
                    map_entry['ue_id'] = map_entry['ue_ids'][0]
            self._actor_to_instance_map[state.actor_id] = map_entry

            state.visibility_raw = final_vis
            state.best_camera = best_cam_evidence["cam"] or "NONE/MATCH"
            state.visibility_state = best_cam_evidence["state"]
            state.target_id_ratio = best_cam_evidence.get("ratio", 0.0)
            state.sampled_pixel = best_cam_evidence.get("px")
            state.camera_visibility_scores = camera_scores
            state.max_effective_vis = float(max_effective_vis)
            state.max_group_sem_pixels = int(max_group_sem_pixels)
            state.visibility_ema = self.actor_registry.update_visibility_ema(state.actor_id, state.visibility_raw)
            if not VISIBILITY_CONFIG.get('use_ema_for_decision', False):
                state.visibility_ema = state.visibility_raw

            # V20.5: 放宽诊断打印限制，只要是两轮车关键字或处于 low_vis 状态，强制打印
            is_suspicious = (state.visibility_raw < high_th and best_cam_evidence["weight"] > 0.3)
            if (is_skeleton or is_suspicious) and VISIBILITY_CONFIG.get('debug_log_per_camera', False):
                diag_chunks = []
                for cam_name, dv in camera_diag.items():
                    diag_chunks.append(
                        f"{cam_name}|W:{dv['weight']:.2f} GPX:{dv['group_px']} SC:{dv['score']:.2f} "
                        f"D:{dv['dense']:.2f} S:{dv['sparse']:.2f} T:{dv['target']:.2f} V:{dv['eff']:.2f}"
                    )
                diag_text = " ; ".join(diag_chunks) if diag_chunks else "no-camera-evidence"
                print(
                    f"[Diag V21.1] act={state.actor_id} sub={sub_cat} cam={state.best_camera} "
                    f"state={state.visibility_state} vis={state.visibility_raw:.3f} "
                    f"low={curr_low_th:.3f} boot={bootstrap_state} mapped={map_entry.get('ue_id')} "
                    f"family={map_entry.get('ue_ids', [])} | {diag_text}"
                )


    # ------------------------------------------------------------------
    # Triplet disk I/O (Remains Same)
    # ------------------------------------------------------------------
    def _save_triplet(self, frames: list, triplet_id: int) -> None:
        """仅负责保存图像和标定，JSON 由 main.py 统一管理"""
        for t_idx, frame in enumerate(frames):
            fid = f"{triplet_id:06d}_t{t_idx}"
            self._save_images_from_buffer(frame['images'], fid)
            self._save_calibration(fid)

    def _save_images_from_buffer(self, images: dict, frame_id: str) -> None:
        for cam_name, arr in images.items():
            filename  = f"{frame_id}.{DATA_SAVE_CONFIG['image_format']}"
            save_path = os.path.join(DATA_SAVE_CONFIG['base_dir'], f'image_{cam_name}', filename)
            cv2.imwrite(save_path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

    def _save_calibration(self, frame_id: str) -> None:
        calib_data = []
        K_list, M_ego_cam_list = {}, {}
        for i, camera_name in enumerate(['front', 'left', 'right', 'rear']):
            try:
                K, M_ego_cam, P = self.world.get_camera_calibration(camera_name)
                calib_data.append(f"P{i}: {' '.join(f'{x:.6f}' for x in P.flatten())}\n")
                K_list[camera_name], M_ego_cam_list[camera_name] = K, M_ego_cam
            except:
                calib_data.append(f"P{i}: {' '.join(['0']*12)}\n")
        calib_data.append(f"R0_rect: {' '.join(['0']*9)}\n")
        calib_data.append(f"Tr_velo_to_cam: {' '.join(['0']*12)}\n")
        for i, cam in enumerate(['front', 'left', 'right', 'rear']):
            if cam in M_ego_cam_list:
                calib_data.append(f"Tr_ego_to_cam{i}: {' '.join(f'{x:.6f}' for x in M_ego_cam_list[cam][:3, :].flatten())}\n")
            if cam in K_list:
                calib_data.append(f"K_cam{i}: {' '.join(f'{x:.6f}' for x in K_list[cam].flatten())}\n")
        with open(os.path.join(DATA_SAVE_CONFIG['base_dir'], 'calib', f"{frame_id}.txt"), 'w') as f:
            f.writelines(calib_data)

    def _wait_for_sensors(self, timeout: float = 2.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if len(self.world.camera_images) == 4 and getattr(self.world, 'bev_semantic', None) is not None:
                return True
            time.sleep(0.01)
        return False

    def _get_scene_objects(self):
        objects_data, static_risk = [], None
        try:
            if VISIBILITY_CONFIG.get('use_bev_detection', True) and getattr(self.world, 'bev_semantic', None) is not None:
                objects_data, static_risk = self._get_objects_via_bev_semantic()
        except: pass
        return objects_data, static_risk

    def _get_objects_via_bev_semantic(self):
        from bev_semantic_processor_impl import BEVSemanticProcessor
        if not hasattr(self, 'bev_processor'):
            self.bev_processor = BEVSemanticProcessor(self.world, self.world.ego_vehicle)
        visible_objects_info, static_risk, visibility_mask = self.bev_processor.process_frame()
        self.latest_static_risk, self.latest_visibility_mask = static_risk, visibility_mask
        objects_data, ego_tf = [], self.world.ego_vehicle.get_transform()
        for obj_info in visible_objects_info:
            obj_data = self._extract_object_data(obj_info['actor'], ego_tf.location, obj_info['type'])
            if obj_data:
                obj_data['bev_visibility'] = obj_info['visibility']
                objects_data.append(obj_data)
        return objects_data, static_risk

    def _extract_object_data(self, actor, ego_location, obj_type):
        try:
            tf, vel, ego_tf = actor.get_transform(), actor.get_velocity(), self.world.ego_vehicle.get_transform()
            rel_x, rel_y, rel_z = CoordinateConverter.world_to_ego(tf.location, ego_tf)
            ey = math.radians(ego_tf.rotation.yaw)
            c, s = math.cos(-ey), math.sin(-ey)
            vx_e, vy_e = c * vel.x - s * vel.y, s * vel.x + c * vel.y
            bbox = actor.bounding_box
            return {
                'type': obj_type, 'location': [rel_x, rel_y, rel_z], 'velocity': [vx_e, vy_e, vel.z],
                'speed': math.sqrt(vx_e**2 + vy_e**2 + vel.z**2),
                'size': [bbox.extent.x * 2, bbox.extent.y * 2, bbox.extent.z * 2],
                'yaw': (tf.rotation.yaw - ego_tf.rotation.yaw + 180) % 360 - 180,
                'actor_id': actor.id, 'type_id': getattr(actor, 'type_id', ''),
                'world_location': tf.location,
            }
        except: return None
