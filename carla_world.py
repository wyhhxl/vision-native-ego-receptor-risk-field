import os
import sys
import carla
import random
import time
import math
import numpy as np
from config import *

_PLANNING_EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "planning_eval")
if _PLANNING_EVAL not in sys.path:
    sys.path.append(_PLANNING_EVAL)
from carla_map_load import load_world_by_name


class CarlaWorld:
    def __init__(self, host=None, port=None):
        self.host = CARLA_HOST if host is None else host
        self.port = CARLA_PORT if port is None else port
        self.client = None
        self.world = None
        self.ego_vehicle = None
        self.cameras = {}
        self.seg_cameras = {}
        self.depth_cameras = {}
        self.instance_cameras = {}  # 实例分割相机
        self.actors = []
        self.camera_images = {}
        self.camera_depths = {}
        self.camera_seg_labels = {}
        self.camera_instances = {}  # 实例分割数据
        self.frame_count = 0  # 添加帧计数器
        self.bev_semantic = None  # 顶置BEV语义分割帧（H×W，uint8 类别ID）
        self.bev_depth = None  # 顶置BEV深度图（H×W，float32，单位：米）
        self.bev_semantic_camera = None  # BEV语义相机引用
        self.bev_depth_camera = None  # BEV深度相机引用

        # --- BEV 同步：按 frame_id 对齐语义与深度（避免错位导致高度过滤无效/边缘伪影） ---
        self.bev_semantic_frame = None
        self.bev_depth_frame = None
        self._bev_semantic_buffer = {}  # frame_id -> semantic(np.uint8)
        self._bev_depth_buffer = {}     # frame_id -> depth_m(np.float32)
        
        # --- 环视同步：按 frame_id 缓存 RGB 和实例分割数据 ---
        self._camera_rgb_buffers = {cam: {} for cam in ['front', 'left', 'right', 'rear']}
        self._camera_ins_buffers = {cam: {} for cam in ['front', 'left', 'right', 'rear']}
        # 与 RGB 同位姿的语义分割（Cityscapes 标签），按 frame 对齐供可见性语义分支使用
        self._camera_seg_buffers = {cam: {} for cam in ['front', 'left', 'right', 'rear']}
        self._buffer_maxlen = 15  # 适当增大缓存窗口以提高对齐成功率

        # V9: 姿态缓存，确保投影几何与图像帧严格对齐
        self._ego_transform_buffer = {}
        self._cam_transform_buffers = {cam: {} for cam in ['front', 'left', 'right', 'rear']}
    
    def _unload_interfering_layers(self):
        """根据 V3.0 要求，彻底卸载干扰图层以消除 BEV 投影污染"""
        # 您提供的正确指令列表
        layers_to_unload = [
            'ParkedVehicles',
            'StreetLights',
            'Decals',
            'Foliage',
            'Particles',
            'Props',
            'Walls'
        ]
        
        print("[图层过滤] 开始执行深度清理以消除投影干扰...")
        for layer_name in layers_to_unload:
            try:
                if hasattr(carla.MapLayer, layer_name):
                    layer_attr = getattr(carla.MapLayer, layer_name)
                    self.world.unload_map_layer(layer_attr)
                    print(f"  [✓] 已成功卸载图层: {layer_name}")
            except Exception as e:
                print(f"  [X] 尝试卸载 {layer_name} 失败: {e}")

    def _configure_after_world(self):
        """Bind map objects and enable sync on the current world."""
        self.blueprint_library = self.world.get_blueprint_library()
        self.spawn_points = self.world.get_map().get_spawn_points()
        self._unload_interfering_layers()
        self.optimize_traffic_lights()
        settings = self.world.get_settings()
        settings.synchronous_mode = SYNC_CONFIG['synchronous_mode']
        settings.fixed_delta_seconds = SYNC_CONFIG['fixed_delta_seconds']
        self.world.apply_settings(settings)
        self.traffic_manager = self.client.get_trafficmanager()
        self.traffic_manager.set_synchronous_mode(True)

    def connect(self, requested_map=None):
        """连接到CARLA服务器。默认只校验当前图，不在进程内切图。"""
        try:
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(max(float(CARLA_TIMEOUT), 20.0))
            self.world = self.client.get_world()
            if requested_map:
                self.world = load_world_by_name(
                    self.client, requested_map, timeout=120.0, world=self.world,
                )
            self._configure_after_world()
            print("成功连接到CARLA服务器，同步模式已启用")
            if requested_map:
                print(f"[*] 当前地图: {self.world.get_map().name}")
            return True

        except Exception as e:
            print(f"连接CARLA服务器失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def tick(self):
        """推进一帧，并记录姿态快照"""
        fid = self.world.tick()
        self.frame_count += 1
        
        # V9: 记录当前帧的姿态，用于后续传感器对齐时的标定重构
        if self.ego_vehicle:
            self._ego_transform_buffer[fid] = self.ego_vehicle.get_transform()
            for cam_name, cam_obj in self.cameras.items():
                self._cam_transform_buffers[cam_name][fid] = cam_obj.get_transform()
        
        # 清理旧姿态缓存
        if len(self._ego_transform_buffer) > self._buffer_maxlen:
            oldest = min(self._ego_transform_buffer.keys())
            self._ego_transform_buffer.pop(oldest)
            for cam_name in self._cam_transform_buffers:
                self._cam_transform_buffers[cam_name].pop(oldest, None)

        return fid

    def get_frame_count(self):
        """获取当前帧数"""
        return self.frame_count

    def setup_weather(self):
        """设置天气条件"""
        weather = carla.WeatherParameters(
            cloudiness=random.uniform(0, 60),
            precipitation=0,
            sun_altitude_angle=random.uniform(30, 80)
        )
        self.world.set_weather(weather)

    def spawn_ego_vehicle(self):
        """生成自车"""
        try:
            vehicle_bp = self.blueprint_library.filter('model3')[0]
            # 随机打乱spawn点，逐个尝试避免碰撞
            candidate_points = list(self.spawn_points)
            random.shuffle(candidate_points)

            # 首轮：直接尝试
            for sp in candidate_points:
                vehicle = self.world.try_spawn_actor(vehicle_bp, sp)
                if vehicle is not None:
                    self.ego_vehicle = vehicle
                    self.actors.append(vehicle)
                    # 关键：将自车交给 Traffic Manager 自动驾驶，否则自车会原地不动
                    try:
                        if hasattr(self, 'traffic_manager') and self.traffic_manager is not None:
                            self.ego_vehicle.set_autopilot(True, self.traffic_manager.get_port())
                            print(f"自车已启用Traffic Manager autopilot (tm_port={self.traffic_manager.get_port()})")
                    except Exception as e:
                        print(f"[警告] 启用自车autopilot失败: {e}")
                    print("自车生成成功")
                    return True

            # 次轮：对Z增加微小偏移后再试，缓解地形微差导致的碰撞检测
            for sp in candidate_points:
                sp_offset = carla.Transform(
                    carla.Location(sp.location.x, sp.location.y, sp.location.z + 0.5),
                    sp.rotation
                )
                vehicle = self.world.try_spawn_actor(vehicle_bp, sp_offset)
                if vehicle is not None:
                    self.ego_vehicle = vehicle
                    self.actors.append(vehicle)
                    # 关键：将自车交给 Traffic Manager 自动驾驶，否则自车会原地不动
                    try:
                        if hasattr(self, 'traffic_manager') and self.traffic_manager is not None:
                            self.ego_vehicle.set_autopilot(True, self.traffic_manager.get_port())
                            print(f"自车已启用Traffic Manager autopilot (tm_port={self.traffic_manager.get_port()})")
                    except Exception as e:
                        print(f"[警告] 启用自车autopilot失败: {e}")
                    print("自车生成成功（使用Z偏移0.5m）")
                    return True

            print("自车生成失败：所有spawn点均被占用或碰撞")
            return False

        except Exception as e:
            print(f"自车生成失败: {e}")
            return False

    def setup_cameras(self):
        """设置四个环视相机（RGB + 语义分割）"""
        try:
            # 基础蓝图引用（用于统一设置分辨率）
            base_rgb_bp = self.blueprint_library.find('sensor.camera.rgb')
            base_seg_bp = self.blueprint_library.find('sensor.camera.semantic_segmentation')
            base_ins_bp = self.blueprint_library.find('sensor.camera.instance_segmentation')

            # 打印配置信息，用于核验
            print(f"[相机设置] 目标分辨率: {ORIG_IMG_WIDTH}x{ORIG_IMG_HEIGHT}")

            for camera_name, config in CAMERA_CONFIG.items():
                transform = carla.Transform(
                    carla.Location(*config['location']),
                    carla.Rotation(*config['rotation'])
                )

                # --- 1. RGB 相机配置 ---
                rgb_bp = self.blueprint_library.find('sensor.camera.rgb')
                rgb_bp.set_attribute('image_size_x', str(ORIG_IMG_WIDTH))
                rgb_bp.set_attribute('image_size_y', str(ORIG_IMG_HEIGHT))
                rgb_bp.set_attribute('fov', str(config['fov']))

                camera = self.world.spawn_actor(
                    rgb_bp,
                    transform,
                    attach_to=self.ego_vehicle
                )
                self.cameras[camera_name] = camera
                self.actors.append(camera)
                camera.listen(lambda image, name=camera_name: self._camera_callback(image, name))

                # --- 2. 语义分割相机配置 ---
                seg_bp = self.blueprint_library.find('sensor.camera.semantic_segmentation')
                seg_bp.set_attribute('image_size_x', str(ORIG_IMG_WIDTH))
                seg_bp.set_attribute('image_size_y', str(ORIG_IMG_HEIGHT))
                seg_bp.set_attribute('fov', str(config['fov']))

                seg_cam = self.world.spawn_actor(
                    seg_bp,
                    transform,
                    attach_to=self.ego_vehicle
                )
                self.seg_cameras[camera_name] = seg_cam
                self.actors.append(seg_cam)
                seg_cam.listen(lambda image, name=camera_name: self._seg_callback(image, name))
                
                # --- 3. 实例分割相机配置 ---
                if VISIBILITY_CONFIG.get('use_instance_verification', False):
                    ins_bp = self.blueprint_library.find('sensor.camera.instance_segmentation')
                    ins_bp.set_attribute('image_size_x', str(ORIG_IMG_WIDTH))
                    ins_bp.set_attribute('image_size_y', str(ORIG_IMG_HEIGHT))
                    ins_bp.set_attribute('fov', str(config['fov']))

                    instance_cam = self.world.spawn_actor(
                        ins_bp,
                        transform,
                        attach_to=self.ego_vehicle
                    )
                    self.instance_cameras[camera_name] = instance_cam
                    self.actors.append(instance_cam)
                    instance_cam.listen(lambda image, name=camera_name: self._instance_callback(image, name))

                print(f"  [✓] 已生成环视相机: {camera_name} (FOV={config['fov']})")

            # 追加：顶置BEV语义分割相机（用于提取道路边界和动态对象检测）
            # 覆盖范围：±range_x/range_y（根据BEV_CONFIG配置）
            # 计算：要覆盖±range_x米，需要 tan(FOV/2) * height = range_x
            # 高度200m，FOV = 2 * arctan(range_x/200)
            bev_seg_bp = self.blueprint_library.find('sensor.camera.semantic_segmentation')
            bev_seg_bp.set_attribute('image_size_x', str(BEV_CONFIG['width']))
            bev_seg_bp.set_attribute('image_size_y', str(BEV_CONFIG['height']))
            # 根据BEV配置计算FOV
            bev_fov = 2 * math.degrees(math.atan(BEV_CONFIG['range_x'] / 200.0))
            bev_seg_bp.set_attribute('fov', str(bev_fov))

            bev_transform = carla.Transform(
                carla.Location(x=0.0, y=0.0, z=200.0),  # 无偏移，BEV中心严格对齐自车中心
                carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0)
            )
            bev_seg_cam = self.world.spawn_actor(
                bev_seg_bp,
                bev_transform,
                attach_to=self.ego_vehicle
            )
            self.seg_cameras['bev_top'] = bev_seg_cam
            self.actors.append(bev_seg_cam)
            self.bev_semantic_camera = bev_seg_cam  # 保存引用
            bev_seg_cam.listen(lambda image: self._bev_semantic_callback(image))
            
            # 追加：顶置BEV深度相机（与语义相机参数完全一致，用于高度过滤）
            bev_depth_bp = self.blueprint_library.find('sensor.camera.depth')
            bev_depth_bp.set_attribute('image_size_x', str(BEV_CONFIG['width']))
            bev_depth_bp.set_attribute('image_size_y', str(BEV_CONFIG['height']))
            bev_depth_bp.set_attribute('fov', str(bev_fov))  # FOV与语义相机一致
            
            bev_depth_cam = self.world.spawn_actor(
                bev_depth_bp,
                bev_transform,  # 使用与语义相机完全相同的变换
                attach_to=self.ego_vehicle
            )
            self.depth_cameras['bev_top'] = bev_depth_cam
            self.actors.append(bev_depth_cam)
            self.bev_depth_camera = bev_depth_cam  # 保存引用
            bev_depth_cam.listen(lambda image: self._bev_depth_callback(image))

            print(f"相机设置成功（含BEV语义分割相机和BEV深度相机，FOV={bev_fov:.2f}°，严格同步）")
            return True

        except Exception as e:
            print(f"相机设置失败: {e}")
            return False

    def _camera_callback(self, image, camera_name):
        """相机数据回调"""
        try:
            # 初始帧打印一次分辨率，用于核验
            if self.frame_count % 100 == 1:
                print(f"[Sensor] {camera_name} received image: {image.width}x{image.height}")

            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((image.height, image.width, 4))
            array = array[:, :, :3]  # 移除alpha通道
            array = array[:, :, ::-1]  # BGR to RGB

            self.camera_images[camera_name] = {
                'array': array,
                'frame': image.frame
            }
            # 写入对齐 buffer
            self._camera_rgb_buffers[camera_name][image.frame] = array
            if len(self._camera_rgb_buffers[camera_name]) > self._buffer_maxlen:
                oldest = sorted(self._camera_rgb_buffers[camera_name].keys())[:-self._buffer_maxlen]
                for f in oldest:
                    self._camera_rgb_buffers[camera_name].pop(f, None)
        except Exception as e:
            print(f"相机回调错误 {camera_name}: {e}")

    def _depth_callback(self, image, camera_name):
        pass

    def _seg_callback(self, image, camera_name):
        """语义分割回调：保存类别ID矩阵（uint8）"""
        try:
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((image.height, image.width, 4))
            # 语义分割ID在蓝色通道（CARLA标准编码）
            seg_ids = array[:, :, 2].copy()
            self.camera_seg_labels[camera_name] = {
                'array': seg_ids,
                'frame': image.frame
            }
            self._camera_seg_buffers[camera_name][image.frame] = seg_ids
            if len(self._camera_seg_buffers[camera_name]) > self._buffer_maxlen:
                oldest = sorted(self._camera_seg_buffers[camera_name].keys())[:-self._buffer_maxlen]
                for f in oldest:
                    self._camera_seg_buffers[camera_name].pop(f, None)
        except Exception as e:
            print(f"语义分割回调错误 {camera_name}: {e}")
    
    def _instance_callback(self, image, camera_name):
        """实例分割回调：保存实例ID矩阵"""
        try:
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((image.height, image.width, 4))
            
            # CARLA实例分割编码：R=actor_id & 0xFF, G=(actor_id>>8) & 0xFF, B=(actor_id>>16) & 0xFF
            # 解码为完整的actor ID。由于传感器 raw_data 为 BGRA 顺序：
            # array[:, :, 0] 是 B (高位), array[:, :, 1] 是 G (中位), array[:, :, 2] 是 R (低位)
            instance_ids = (array[:, :, 2].astype(np.uint32) + 
                           (array[:, :, 1].astype(np.uint32) << 8) + 
                           (array[:, :, 0].astype(np.uint32) << 16))
            
            self.camera_instances[camera_name] = {
                'array': instance_ids,
                'frame': image.frame
            }
            # 写入对齐 buffer
            self._camera_ins_buffers[camera_name][image.frame] = instance_ids
            if len(self._camera_ins_buffers[camera_name]) > self._buffer_maxlen:
                oldest = sorted(self._camera_ins_buffers[camera_name].keys())[:-self._buffer_maxlen]
                for f in oldest:
                    self._camera_ins_buffers[camera_name].pop(f, None)
        except Exception as e:
            print(f"实例分割回调错误 {camera_name}: {e}")

    def _bev_semantic_callback(self, image):
        """BEV语义分割回调：保存顶置语义类别ID矩阵（uint8）"""
        try:
            raw = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = raw.reshape((image.height, image.width, 4))
            # CARLA语义分割：类别ID在蓝色通道
            seg_blue = array[:, :, 2].copy()

            self.bev_semantic = seg_blue
            self.bev_semantic_frame = image.frame

            # 写入 buffer，用于 frame 对齐
            self._bev_semantic_buffer[image.frame] = seg_blue
            if len(self._bev_semantic_buffer) > self._buffer_maxlen:
                for k in sorted(self._bev_semantic_buffer.keys())[:-self._buffer_maxlen]:
                    self._bev_semantic_buffer.pop(k, None)
        except Exception as e:
            print(f"BEV语义分割回调错误: {e}")
    
    def _bev_depth_callback(self, image):
        """
        BEV深度回调：保存顶置深度图（单位：米）
        
        CARLA深度图编码：
        - RGB三通道编码归一化深度：(R + G * 256 + B * 256 * 256) / (256**3 - 1)
        - 真实深度 = normalized_depth * 1000 米
        """
        try:
            raw = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = raw.reshape((image.height, image.width, 4))
            
            # 重要：CARLA raw_data 为 BGRA 顺序（B,G,R,A）
            # 深度解码公式使用 (R + G*256 + B*256^2) / (256^3 - 1)
            B = array[:, :, 0].astype(np.float32)
            G = array[:, :, 1].astype(np.float32)
            R = array[:, :, 2].astype(np.float32)
            
            # CARLA深度图解码公式
            normalized_depth = (R + G * 256.0 + B * 256.0 * 256.0) / (256.0**3 - 1.0)
            depth_meters = normalized_depth * 1000.0  # 单位：米
            
            self.bev_depth = depth_meters
            self.bev_depth_frame = image.frame

            # 写入 buffer，用于 frame 对齐
            self._bev_depth_buffer[image.frame] = depth_meters
            if len(self._bev_depth_buffer) > self._buffer_maxlen:
                for k in sorted(self._bev_depth_buffer.keys())[:-self._buffer_maxlen]:
                    self._bev_depth_buffer.pop(k, None)
        except Exception as e:
            print(f"BEV深度回调错误: {e}")

    def get_aligned_sensor_packet(self):
        """
        获取全路传感器同步数据包 (同一 frame_id)。
        包括：4路 RGB, 4路 Instance, BEV Semantic, BEV Depth。
        """
        try:
            # 1. 寻找所有传感器共有的最大 frame_id
            common_frames = set(self._bev_semantic_buffer.keys()) & set(self._bev_depth_buffer.keys())
            for cam in ['front', 'left', 'right', 'rear']:
                common_frames &= set(self._camera_rgb_buffers[cam].keys())
                if VISIBILITY_CONFIG.get('use_instance_verification', False):
                    common_frames &= set(self._camera_ins_buffers[cam].keys())
                    common_frames &= set(self._camera_seg_buffers[cam].keys())
            
            if not common_frames:
                return None
            
            fid = max(common_frames)
            
            # 2. 组装数据包
            packet = {
                'frame_id': fid,
                'bev_semantic': self._bev_semantic_buffer[fid].copy(),
                'bev_depth': self._bev_depth_buffer[fid].copy(),
                'rgb': {cam: self._camera_rgb_buffers[cam][fid].copy() for cam in ['front', 'left', 'right', 'rear']},
            }
            
            if VISIBILITY_CONFIG.get('use_instance_verification', False):
                packet['instance'] = {cam: self._camera_ins_buffers[cam][fid].copy() for cam in ['front', 'left', 'right', 'rear']}
                packet['semantic'] = {cam: self._camera_seg_buffers[cam][fid].copy() for cam in ['front', 'left', 'right', 'rear']}
            else:
                packet['instance'] = None
                packet['semantic'] = None
                
            return packet
        except Exception as e:
            print(f"[CarlaWorld] 对齐失败: {e}")
            return None

    def get_bev_semantic_depth_pair(self):
        """
        获取同一 frame_id 的 (bev_semantic, bev_depth, frame_id)。
        若当前 buffer 无法对齐，返回 (None, None, None)。
        """
        try:
            if not self._bev_semantic_buffer or not self._bev_depth_buffer:
                return None, None, None
            common = set(self._bev_semantic_buffer.keys()) & set(self._bev_depth_buffer.keys())
            if not common:
                return None, None, None
            fid = max(common)
            sem = self._bev_semantic_buffer.get(fid, None)
            dep = self._bev_depth_buffer.get(fid, None)
            if sem is None or dep is None:
                return None, None, None
            return sem.copy(), dep.copy(), fid
        except Exception:
            return None, None, None

    def spawn_traffic(self):
        """生成交通参与者"""
        try:
            # 生成车辆并启用交通管理器自动驾驶
            vehicle_blueprints = self.blueprint_library.filter('vehicle.*')
            random.shuffle(self.spawn_points)
            spawned = 0
            for sp in self.spawn_points:
                if spawned >= NUM_VEHICLES:
                    break
                veh_bp = random.choice(vehicle_blueprints)
                vehicle = self.world.try_spawn_actor(veh_bp, sp)
                if vehicle:
                    self.actors.append(vehicle)
                    vehicle.set_autopilot(True, self.traffic_manager.get_port())
                    spawned += 1

            # 生成行人并启动AI控制器
            walker_bps = self.blueprint_library.filter('walker.pedestrian.*')
            controller_bp = self.blueprint_library.find('controller.ai.walker')
            walker_list = []
            for i in range(NUM_PEDESTRIANS):
                ped_bp = random.choice(walker_bps)
                loc = carla.Location(x=random.uniform(-50, 50), y=random.uniform(-50, 50), z=0.5)
                ped = self.world.try_spawn_actor(ped_bp, carla.Transform(loc))
                if ped:
                    walker_list.append(ped)
                    self.actors.append(ped)
            controller_list = []
            for ped in walker_list:
                controller = self.world.try_spawn_actor(controller_bp, carla.Transform(), attach_to=ped)
                if controller:
                    controller_list.append(controller)
                    self.actors.append(controller)
            # 配置行人控制器
            for ctrl in controller_list:
                ctrl.start()
                ctrl.go_to_location(self.world.get_random_location_from_navigation())
                ctrl.set_max_speed(random.uniform(0.5, 1.5))

            print(f"交通参与者生成成功: {len(self.actors)} 个actors")
            return True

        except Exception as e:
            print(f"交通参与者生成失败: {e}")
            return False

    def get_camera_calibration(self, camera_name, frame_id=None):
        """获取相机标定参数: 返回K（3x3）、ego->cam（4x4，光学坐标）、以及P=K*[R|t]（3x4）"""
        camera = self.cameras[camera_name]
        
        # V9: 优先使用缓存的对齐姿态
        if frame_id is not None and frame_id in self._ego_transform_buffer and frame_id in self._cam_transform_buffers[camera_name]:
            cam_tf = self._cam_transform_buffers[camera_name][frame_id]
            ego_tf = self._ego_transform_buffer[frame_id]
        else:
            cam_tf = camera.get_transform()
            ego_tf = self.ego_vehicle.get_transform()

        # 内参矩阵（基于FOV和图像尺寸，主点为W/2, H/2）
        fov = CAMERA_CONFIG[camera_name]['fov']
        width = ORIG_IMG_WIDTH
        height = ORIG_IMG_HEIGHT
        focal_length = width / (2.0 * math.tan(math.radians(fov) / 2.0))
        K = np.array([
            [focal_length, 0, width / 2.0],
            [0, focal_length, height / 2.0],
            [0, 0, 1]
        ], dtype=np.float32)

        # --- V10: 修正外参逻辑 ---
        # 1. 计算 ego -> world
        M_world_ego = np.array(ego_tf.get_matrix())
        # 2. 计算 world -> camera (Unreal 系)
        M_camera_world = np.array(cam_tf.get_inverse_matrix())
        # 3. 计算 ego -> camera (Unreal 系)
        M_ego_cam_unreal = M_camera_world @ M_world_ego

        # 4. Unreal 系 (x=前, y=右, z=上) -> OpenCV 光学系 (x=右, y=下, z=前)
        T_UNREAL_TO_OPCV = np.array([
            [ 0,  1,  0, 0],   # x_opcv = +y_unreal (右)
            [ 0,  0, -1, 0],   # y_opcv = -z_unreal (下)
            [ 1,  0,  0, 0],   # z_opcv = +x_unreal (前)
            [ 0,  0,  0, 1],
        ], dtype=np.float32)

        M_ego_cam_optical = T_UNREAL_TO_OPCV @ M_ego_cam_unreal

        Rt = M_ego_cam_optical[:3, :]
        P = (K @ Rt).astype(np.float32)

        return K, M_ego_cam_optical, P

    def optimize_traffic_lights(self):
        """
        优化交通流动力：
        1. 恢复信号灯为默认配时逻辑，不再手动干预复杂的相位。
        2. 通过 Traffic Manager 赋予自车“见缝插针”的权利，彻底解决路口死锁。
        """
        import carla
        
        # 1. 恢复所有信号灯为默认状态（不冻结，不强制配时）
        all_traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
        for tl in all_traffic_lights:
            try:
                tl.freeze(False)
                tl.reset_group() # 尝试恢复默认组逻辑
            except:
                pass
        
        # 2. 核心：通过 Traffic Manager 赋予自车更高的通行优先级
        if hasattr(self, 'traffic_manager'):
            # 自车忽略红灯和 Stop 标志，但受碰撞检测约束
            # 这意味着：前方没车且安全时，自车会果断通过；前方有车排队时，自车依然会排队。
            self.traffic_manager.ignore_lights_percentage(self.ego_vehicle, 100)
            self.traffic_manager.ignore_signs_percentage(self.ego_vehicle, 100)
            
            # 允许自车在路口稍微激进一点，减少起步犹豫
            self.traffic_manager.set_route_lane_change_probability(self.ego_vehicle, 1.0)
            
            # 全局背景车提速，保持城市活跃度
            self.traffic_manager.set_global_percentage_speed_difference(-15)
            
        print(f"[TrafficFlow] 已启用自车优先通行逻辑，路口死锁风险已降至最低。")

    def cleanup(self):
        """清理所有actor（包括相机和传感器）- 完善的清理顺序防止崩溃"""
        print("清理CARLA世界...")
        
        import time
        
        # 第一步：停止所有相机和传感器的监听（防止回调函数在销毁后继续执行）
        all_cameras = []
        all_cameras.extend(self.cameras.values())
        all_cameras.extend(self.seg_cameras.values())
        all_cameras.extend(self.depth_cameras.values())
        all_cameras.extend(self.instance_cameras.values())
        
        # 清理BEV语义相机和深度相机
        if hasattr(self, 'bev_semantic_camera') and self.bev_semantic_camera is not None:
            all_cameras.append(self.bev_semantic_camera)
        if hasattr(self, 'bev_depth_camera') and self.bev_depth_camera is not None:
            all_cameras.append(self.bev_depth_camera)
        
        # 先停止所有相机的监听
        for camera in all_cameras:
            if camera and camera.is_alive:
                try:
                    camera.stop()
                except Exception as e:
                    print(f"  警告：停止相机监听失败 - {e}")
        
        # 第二步：等待一小段时间，确保所有回调函数完成执行
        time.sleep(0.5)
        
        # 第三步：销毁所有相机和传感器
        for camera in all_cameras:
            if camera and camera.is_alive:
                try:
                    camera.destroy()
                except Exception as e:
                    print(f"  警告：相机销毁失败 - {e}")
        
        # 第四步：清理所有其他actor（车辆、行人等）
        for actor in self.actors:
            if actor and actor.is_alive:
                try:
                    # 如果是车辆，先禁用autopilot
                    if hasattr(actor, 'set_autopilot'):
                        try:
                            actor.set_autopilot(False)
                        except:
                            pass
                    actor.destroy()
                except Exception as e:
                    print(f"  警告：Actor销毁失败 - {e}")

        # 第五步：恢复同步模式设置（必须在所有actor销毁后）
        if self.world:
            try:
                settings = self.world.get_settings()
                settings.synchronous_mode = False
                self.world.apply_settings(settings)
                # 等待设置生效
                time.sleep(0.1)
            except Exception as e:
                print(f"  警告：恢复同步模式设置失败 - {e}")
        
        print("清理完成")