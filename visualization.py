import matplotlib.pyplot as plt
import numpy as np
import os
from config import BEV_CONFIG, DATA_SAVE_CONFIG, VISIBILITY_CONFIG, DEBUG_VISIBILITY


class RiskVisualizer:
    def __init__(self):
        self.bev_config = BEV_CONFIG
        self.x_range = np.linspace(-self.bev_config['range_x'], self.bev_config['range_x'], self.bev_config['width'])
        self.y_range = np.linspace(self.bev_config['range_y'], -self.bev_config['range_y'], self.bev_config['height'])
        self.X, self.Y = np.meshgrid(self.x_range, self.y_range)

    def save_heatmap(self, risk_matrix, frame_count, objects_data=None):
        """保存纯净的风险场热力图 (用于训练真值核验)"""
        frame_str = str(frame_count).zfill(6)
        filename = f"{frame_str}.png"
        save_path = os.path.join(DATA_SAVE_CONFIG['base_dir'], 'heatmap', filename)
        self._create_heatmap(risk_matrix, frame_count, save_path)
        return save_path

    def _create_heatmap(self, risk_matrix, frame_count, save_path):
        fig, ax = plt.subplots(figsize=(12, 10))
        cmap = plt.cm.get_cmap('jet')

        im = ax.imshow(risk_matrix, cmap=cmap, origin='upper', interpolation='nearest',
                        extent=[-self.bev_config['range_x'], self.bev_config['range_x'],
                                -self.bev_config['range_y'], self.bev_config['range_y']],
                        vmin=0, vmax=1, alpha=0.8, aspect='equal')

        if risk_matrix.max() > 0:
            levels = np.linspace(0.1, 0.9, 9)
            contour = ax.contour(self.X, self.Y, risk_matrix, levels=levels,
                                 colors='white', linewidths=0.8, alpha=0.7)
            ax.clabel(contour, inline=True, fontsize=8, fmt='%.2f')

        cbar = plt.colorbar(im, ax=ax, label='Risk Level')
        cbar.set_ticks(np.linspace(0, 1, 11))

        frame_str = str(frame_count).zfill(6)
        ax.set_title(f'Risk Field Heatmap - {frame_str}', fontsize=14, pad=20)

        # 自车指示
        ax.arrow(0, 0.5, 0, 1.5, head_width=0.5, head_length=0.6,
                 fc='white', ec='white', alpha=0.9, overhang=0.3)
        ax.plot(0, 0, 'w+', markersize=10, alpha=0.8, markeredgewidth=1.5)

        ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        ax.axvline(x=0, color='k', linestyle='-', alpha=0.3)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-self.bev_config['range_x'], self.bev_config['range_x'])
        ax.set_ylim(-self.bev_config['range_y'], self.bev_config['range_y'])
        ax.set_xlabel('X Position (m) - Right Direction', fontsize=12)
        ax.set_ylabel('Y Position (m) - Forward Direction', fontsize=12)

        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

    def _bev_indices_to_ego(self, x_index, y_index):
        """BEV 网格索引 → 自车坐标 (复用逻辑)"""
        range_x = self.bev_config['range_x']
        range_y = self.bev_config['range_y']
        width = self.bev_config['width']
        height = self.bev_config['height']

        bev_x = (x_index / (width - 1)) * (2 * range_x) - range_x
        bev_y = range_y - (y_index / (height - 1)) * (2 * range_y)

        ego_x = bev_y  # 前方
        ego_y = bev_x  # 右方
        return ego_x, ego_y

    def save_visibility_debug(self, risk_matrix, objects_data, frame_id):
        """保存专门用于可见性诊断的调试图 (独立于 heatmap 文件夹)"""
        if not DEBUG_VISIBILITY.get('enable'):
            return
            
        fig, ax = plt.subplots(figsize=(12, 10))
        cmap = plt.cm.get_cmap('jet')

        # 1. 绘制背景风险场 (较低 Alpha)
        ax.imshow(risk_matrix, cmap=cmap, origin='upper', interpolation='nearest',
                  extent=[-self.bev_config['range_x'], self.bev_config['range_x'],
                          -self.bev_config['range_y'], self.bev_config['range_y']],
                  vmin=0, vmax=1, alpha=0.5, aspect='equal')

        # 2. 绘制车辆 OBB 和可见性分级
        low = float(VISIBILITY_CONFIG.get('hard_occlusion_threshold', 0.3))
        high = float(VISIBILITY_CONFIG.get('full_visible_threshold', 0.7))
        use_ema = bool(VISIBILITY_CONFIG.get('use_ema_for_decision', False))
        
        for obj in objects_data:
            vis_ema = obj.get('visibility_ema', 1.0)
            vis_raw = obj.get('visibility_raw', 1.0)
            # V5.1: 颜色判定严格基于 RAW，除非配置强制要求使用 EMA
            vis_display = vis_ema if use_ema else vis_raw
            
            # 选取颜色 (根据 vis_display)
            if obj.get('is_purged', False):
                color = 'gray'    # 被剔除的对象显示灰色
            elif vis_display > high:
                color = 'lime'    # 绿色
            elif vis_display > low:
                color = 'yellow'  # 黄色
            else:
                color = 'red'     # 红色
            
            # 绘制 OBB
            if 'bev_obb_corners' in obj:
                corners_bev = obj['bev_obb_corners']
                corners_ego = []
                for pt in corners_bev:
                    ex, ey = self._bev_indices_to_ego(pt[0], pt[1])
                    corners_ego.append([ey, ex])
                
                # V20: 被 Purged 的对象使用更虚的填充
                alpha_val = 0.1 if obj.get('is_purged', False) else 0.3
                poly = plt.Polygon(corners_ego, fill=True, facecolor=color, alpha=alpha_val, label='_nolegend_')
                ax.add_patch(poly)
                # 虚线边框表示 Purged
                ls = '--' if obj.get('is_purged', False) else '-'
                poly_edge = plt.Polygon(corners_ego, fill=False, edgecolor=color, linewidth=2, linestyle=ls)
                ax.add_patch(poly_edge)
            
            # 绘制采样中心点 (探测点)
            if obj.get('bbox_probes_ego') is not None:
                # 绘制 7 个探测点中的中心点 (index 0)
                lx, ly, _ = obj['location']
                ax.plot(ly, lx, 'o', color=color, markersize=4, markeredgecolor='white', alpha=0.5 if obj.get('is_purged', False) else 1.0)
            
            # 标注数值 (V20: 增加 PURGED/GHOST 状态显示)
            if DEBUG_VISIBILITY.get('show_text', True):
                lx, ly, _ = obj['location']
                best_cam = obj.get('best_camera')
                vis_state = obj.get('visibility_state', 'none')
                target_ratio = obj.get('target_id_ratio', 0.0)
                occ_id = obj.get('occluded_by_id')
                
                if best_cam is None or best_cam == "None":
                    best_cam = "NONE/GATE"
                
                # 构建标签
                state_label = vis_state.upper()
                if obj.get('is_purged', False):
                    state_label = "PURGED"
                elif obj.get('is_ghost', False):
                    state_label = f"GHOST({state_label})"

                vis_label = (f"{best_cam}\n"
                             f"{state_label}\n"
                             f"ID:{target_ratio:.2f}")
                
                if occ_id:
                    vis_label += f"\nOcc:{occ_id}"
                
                ax.text(ly, lx, vis_label, color='white', 
                        fontsize=6, fontweight='bold', ha='center', va='center',
                        bbox=dict(facecolor=color, alpha=0.7, edgecolor='none', pad=1))

        # 3. 辅助线与样式
        ax.set_title(f'Visibility Debug View - {frame_id}', fontsize=14)
        ax.axhline(y=0, color='k', linestyle='-', alpha=0.2)
        ax.axvline(x=0, color='k', linestyle='-', alpha=0.2)
        ax.set_xlim(-self.bev_config['range_x'], self.bev_config['range_x'])
        ax.set_ylim(-self.bev_config['range_y'], self.bev_config['range_y'])
        
        save_path = os.path.join(DEBUG_VISIBILITY['base_dir'], f"{frame_id}.png")
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close()
