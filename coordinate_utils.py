import math
import cv2
import numpy as np
from config import *


class CoordinateConverter:
    """
    统一坐标转换工具

    坐标系约定：
    - 自车坐标系: x=前方(Forward), y=右方(Right), z=上方(Up)
    - BEV 图像: 原点左上角, x轴向右=ego_y, y轴向下=-ego_x
    """

    @staticmethod
    def world_to_ego(world_location, ego_transform):
        """世界坐标 → 自车坐标 (ego_x=前, ego_y=右, ego_z=上)"""
        dx = world_location.x - ego_transform.location.x
        dy = world_location.y - ego_transform.location.y
        dz = world_location.z - ego_transform.location.z

        ego_yaw = math.radians(ego_transform.rotation.yaw)
        cos_y = math.cos(-ego_yaw)
        sin_y = math.sin(-ego_yaw)

        ego_x = cos_y * dx - sin_y * dy   # 前方
        ego_y = sin_y * dx + cos_y * dy   # 右方
        ego_z = dz
        return ego_x, ego_y, ego_z

    @staticmethod
    def ego_to_bev_indices(ego_x, ego_y, bev_config):
        """自车坐标 → BEV 网格索引 (x_index, y_index)"""
        bev_x = ego_y   # 右方 → 图像 x
        bev_y = ego_x   # 前方 → 图像 y（需反向）

        range_x = bev_config['range_x']
        range_y = bev_config['range_y']
        width = bev_config['width']
        height = bev_config['height']

        x_index = int((bev_x + range_x) / (2 * range_x) * (width - 1))
        y_index = int((range_y - bev_y) / (2 * range_y) * (height - 1))
        return x_index, y_index

    @staticmethod
    def is_within_bev_bounds(x_idx, y_idx, width, height):
        return 0 <= x_idx < width and 0 <= y_idx < height

    @staticmethod
    def ego_to_bev_indices_safe(ego_x, ego_y, bev_config):
        """安全版本：超出范围返回 (None, None)"""
        x_idx, y_idx = CoordinateConverter.ego_to_bev_indices(ego_x, ego_y, bev_config)
        if CoordinateConverter.is_within_bev_bounds(x_idx, y_idx, bev_config['width'], bev_config['height']):
            return x_idx, y_idx
        return None, None

    @staticmethod
    def ego_to_bev_coords(ego_x, ego_y, bev_config):
        """自车坐标 → BEV 连续坐标"""
        return ego_y, ego_x  # bev_x=右方, bev_y=前方

    @staticmethod
    def bev_indices_to_ego(x_index, y_index, bev_config):
        """BEV 网格索引 → 自车坐标"""
        range_x = bev_config['range_x']
        range_y = bev_config['range_y']
        width = bev_config['width']
        height = bev_config['height']

        bev_x = (x_index / (width - 1)) * (2 * range_x) - range_x
        bev_y = range_y - (y_index / (height - 1)) * (2 * range_y)

        ego_x = bev_y  # 前方
        ego_y = bev_x  # 右方
        return ego_x, ego_y

    @staticmethod
    def get_camera_fov_mask(bev_config, camera_configs):
        """生成四路相机的 BEV 视野掩码"""
        width = bev_config['width']
        height = bev_config['height']
        mask = np.zeros((height, width), dtype=np.uint8)

        for cam_id, cfg in camera_configs.items():
            yaw = cfg['rotation'][1]
            fov = cfg['fov']
            start_angle = yaw - fov / 2
            end_angle = yaw + fov / 2

            center = (width // 2, height // 2)
            cv2_base_angle = -90  # 0度从"右"转到"上"

            points = [center]
            num_points = 20
            for i in range(num_points + 1):
                angle_deg = start_angle + (end_angle - start_angle) * i / num_points
                rad = math.radians(cv2_base_angle + angle_deg)
                r = max(width, height)
                px = center[0] + int(r * math.cos(rad))
                py = center[1] + int(r * math.sin(rad))
                points.append((px, py))

            pts = np.array([points], dtype=np.int32)
            cv2.fillPoly(mask, pts, 1)

        return mask.astype(bool)
