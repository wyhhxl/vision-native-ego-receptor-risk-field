"""调试工具 - 坐标对齐验证和风险场融合可视化"""
import numpy as np
import cv2
import os
from coordinate_utils import CoordinateConverter
from config import BEV_CONFIG


# 语义ID → 伪彩色
_SEMANTIC_COLORMAP = {
    0: [0, 0, 0], 1: [128, 64, 128], 2: [244, 35, 232],
    3: [70, 70, 70], 4: [102, 102, 156], 5: [190, 153, 153],
    9: [107, 142, 35], 10: [152, 251, 152], 12: [220, 20, 60],
    14: [0, 0, 142], 15: [0, 0, 70], 20: [110, 190, 160],
    21: [170, 120, 50], 24: [157, 234, 50],
}


def _semantic_to_color(semantic_frame):
    h, w = semantic_frame.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    for label, color in _SEMANTIC_COLORMAP.items():
        colored[semantic_frame == label] = color
    return colored


def visualize_coordinate_alignment(bev_semantic, visible_objects, ego_transform,
                                   save_path='debug_coordinate_alignment.png'):
    """在 BEV 语义图上叠加检测到的对象位置，验证坐标对齐"""
    bev_vis = _semantic_to_color(bev_semantic)

    # 自车标注
    ego_bev_x, ego_bev_y = CoordinateConverter.ego_to_bev_indices(0, 0, BEV_CONFIG)
    cv2.circle(bev_vis, (ego_bev_x, ego_bev_y), 12, (0, 0, 255), -1)
    cv2.circle(bev_vis, (ego_bev_x, ego_bev_y), 15, (255, 255, 255), 2)
    cv2.putText(bev_vis, "EGO", (ego_bev_x - 15, ego_bev_y - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # 可见对象标注
    for i, obj in enumerate(visible_objects):
        if obj is None:
            continue
        ego_x, ego_y, _ = obj['location']
        bev_x, bev_y = CoordinateConverter.ego_to_bev_indices(ego_x, ego_y, BEV_CONFIG)
        if not (0 <= bev_x < BEV_CONFIG['width'] and 0 <= bev_y < BEV_CONFIG['height']):
            continue

        color = (0, 255, 0) if obj['type'] == 'vehicle' else (255, 255, 0)
        cv2.circle(bev_vis, (bev_x, bev_y), 6, color, -1)
        cv2.circle(bev_vis, (bev_x, bev_y), 8, (255, 255, 255), 1)

        semantic_label = bev_semantic[bev_y, bev_x]
        label_text = f"{obj['type'][0]}{i}:{semantic_label}"
        cv2.putText(bev_vis, label_text, (bev_x + 10, bev_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
    cv2.imwrite(save_path, cv2.cvtColor(bev_vis, cv2.COLOR_RGB2BGR))


def visualize_risk_fusion(risk_matrix, bev_semantic, frame_id='000000'):
    """保存动态+静态融合热力图，叠加道路边界轮廓"""
    debug_dir = './debug_fusion'
    os.makedirs(debug_dir, exist_ok=True)

    risk_normalized = (risk_matrix * 255).astype(np.uint8)
    risk_colored = cv2.applyColorMap(risk_normalized, cv2.COLORMAP_JET)

    road_mask = ((bev_semantic == 1) | (bev_semantic == 2)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(risk_colored, contours, -1, (255, 255, 255), 2)

    save_path = os.path.join(debug_dir, f"{frame_id}_fusion_heatmap.png")
    cv2.imwrite(save_path, risk_colored)
