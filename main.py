import time
import sys
import os
import math
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from carla_world import CarlaWorld
from data_collector import DataCollector
from risk_field import RiskFieldModel
from visualization import RiskVisualizer
from actor_registry import ActorRegistry
from config import (
    WARMUP_SECONDS, TOTAL_SAMPLES, SYNC_CONFIG, TRIPLET_CONFIG, 
    DEBUG_FUSION, DEBUG_VISIBILITY, DATA_SAVE_CONFIG
)


def main():
    print("开始CARLA数据采集和风险场生成（Triplet 模式）...")

    carla_world    = CarlaWorld()
    data_collector = DataCollector(carla_world)
    risk_model     = RiskFieldModel()
    visualizer     = RiskVisualizer()

    try:
        if not carla_world.connect():
            print("无法连接到CARLA服务器")
            return

        carla_world.setup_weather()

        if not carla_world.spawn_ego_vehicle():
            print("自车生成失败")
            return

        if not carla_world.setup_cameras():
            print("相机设置失败")
            return

        # BEV 语义/深度预热
        t0 = time.time()
        while (time.time() - t0) < 1.5 and (
            getattr(carla_world, 'bev_semantic', None) is None
            or getattr(carla_world, 'bev_depth', None) is None
        ):
            carla_world.tick()
            time.sleep(0.01)

        if not carla_world.spawn_traffic():
            print("交通参与者生成失败")
            return

        # ---- Actor Registry ----
        actor_registry = ActorRegistry(carla_world, carla_world.ego_vehicle)
        risk_model.set_actor_registry(actor_registry)
        data_collector.actor_registry = actor_registry
        print("[ActorRegistry] 已初始化并连接至 RiskFieldModel")

        # ---- Ego dimensions for elliptical risk ----
        ego_bbox = carla_world.ego_vehicle.bounding_box
        hl = float(ego_bbox.extent.x)
        hw = float(ego_bbox.extent.y)
        risk_model.set_ego_dimensions(hl, hw)
        print("[Phase4] 自车尺寸已设置 (half_L=%.2f, half_W=%.2f)" % (hl, hw))

        # 系统预热
        print(f"系统预热中（{WARMUP_SECONDS}s）...")
        warmup_end = time.time() + WARMUP_SECONDS
        while time.time() < warmup_end:
            carla_world.tick()
            time.sleep(SYNC_CONFIG['fixed_delta_seconds'])
        carla_world.camera_images.clear()
        carla_world.camera_depths.clear()

        dt_s = (
            TRIPLET_CONFIG.get('candidate_every_frames', 2)
            * SYNC_CONFIG['fixed_delta_seconds']
        )
        print(
            f"开始 Triplet 采集 | 目标 {TOTAL_SAMPLES} 个 triplet "
            f"| 当前起始 ID {data_collector.triplet_count:06d} "
            f"| 候选帧间隔 {TRIPLET_CONFIG['candidate_every_frames']} ticks "
            f"({dt_s*1000:.0f} ms / 帧) "
            f"| overlap 阈值 {TRIPLET_CONFIG['overlap_threshold']:.0%}"
        )
        if DEBUG_FUSION.get('enable'):
            n = max(1, int(DEBUG_FUSION.get('every_n_calls', 5)))
            print(f"[debug_fusion] 已启用 → ./debug_fusion/ ，每 {n} 次风险计算保存一张叠加图")

        while data_collector.triplet_count < TOTAL_SAMPLES:
            frame_id = carla_world.tick()
            # 关键：使用 tick 返回的 frame_id 作为 Registry 的索引，确保与传感器 buffer 步调一致
            actor_registry.update(frame_id)

            result = data_collector.collect_data()
            if result is False:
                continue

            triplet_id = result['triplet_id']
            frames     = result['frames']

            # 对三联帧中的每一帧分别计算风险场并保存
            for t_idx, frame_data in enumerate(frames):
                fid = f"{triplet_id:06d}_t{t_idx}"

                risk_matrix = risk_model.calculate_risk_field(
                    frame_data['objects'],
                    static_risk=frame_data['static_risk'],
                    bev_semantic=frame_data.get('bev_semantic_debug'),
                    visibility_mask=frame_data['visibility_mask'],
                    ego_velocity=frame_data['ego_velocity'],
                )

                risk_model.save_risk_matrix(risk_matrix, fid)
                visualizer.save_heatmap(risk_matrix, fid)
                
                # 新增：独立保存可见性调试图
                if DEBUG_VISIBILITY.get('enable'):
                    visualizer.save_visibility_debug(risk_matrix, frame_data['objects'], fid)

            # Triplet 元数据 JSON (V32: 包含运动与多尺度信息)
            meta = {
                'triplet_id': triplet_id,
                'frames': [
                    {
                        't':              t,
                        'carla_frame':    frames[t]['carla_frame'],
                        'frame_id':       f"{triplet_id:06d}_t{t}",
                        'n_objects':      len(frames[t]['objects']),
                        'ego_velocity':   frames[t]['ego_velocity'],
                        'yaw_rate':       frames[t].get('yaw_rate', 0.0),
                        'stride_to_next': frames[t].get('stride_to_next', 0)
                    }
                    for t in range(len(frames))
                ],
                'n_vehicles_t0':     result['n_vehicles_t0'],
                'overlap_t0_t1':     result['overlap_t0_t1'],
                'overlap_t0_t2':     result['overlap_t0_t2'],
            }
            meta_path = os.path.join(
                DATA_SAVE_CONFIG['base_dir'],
                'triplet_meta',
                f"{triplet_id:06d}.json",
            )
            with open(meta_path, 'w') as f:
                json.dump(meta, f, indent=2)

            print(
                f"已完成 triplet {triplet_id:06d} / {TOTAL_SAMPLES}  "
                f"(候选帧累计={data_collector.candidate_count})"
            )

        print(f"数据采集完成！共保存 {data_collector.triplet_count} 个 triplet")

    except KeyboardInterrupt:
        print("用户中断数据采集")
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        carla_world.cleanup()
        print("程序结束")


if __name__ == "__main__":
    main()
