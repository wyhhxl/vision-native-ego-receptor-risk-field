import os
import json
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF
from collections import OrderedDict

# 导入原始配置
import sys
# 确保能找到根目录下的 config.py
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.append(root_dir)
from config import ORIG_IMG_WIDTH, ORIG_IMG_HEIGHT, BEV_CONFIG

def cv2_imread_unicode(path):
    """支持中文路径的 cv2.imread"""
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None

class FastRiskDataset(Dataset):
    """
    FastRiskDataset v5 (Baseline-v4):
    1. 输入逻辑：原始 RGB 序列 [t0, t1, t2] -> [3, 12, H, W]
    2. 抽样率 50%：保持 sample_stride=2
    3. 目标：t2 时刻的 256x256 风险图
    """
    def __init__(self, base_dir, input_size=(768, 512), split='train', min_risk_ratio=0.005, mini_block_size=20, sample_stride=1):
        self.base_dir = os.path.abspath(base_dir)
        self.input_size = input_size # (W, H)
        self.split = split
        
        # 风险场分辨率 (与 BEV_CONFIG 对齐)
        self.risk_size = 256
        
        meta_dir = os.path.join(self.base_dir, 'triplet_meta')
        if not os.path.exists(meta_dir):
            raise FileNotFoundError(f"未找到元数据目录: {meta_dir}")

        all_triplets = sorted([f for f in os.listdir(meta_dir) if f.endswith('.json')])

        # 1. 抽样：按 sample_stride 缩减样本量 (50% 缩减则 stride=2)
        if sample_stride > 1:
            all_triplets = all_triplets[::sample_stride]
            print(f"执行抽样缩减: sample_stride={sample_stride}, 剩余元数据 {len(all_triplets)} 个")
        else:
            print(f"全量模式: 使用全部 {len(all_triplets)} 个元数据样本")

        # 2. 过滤
        self.valid_triplets = []
        print(f"正在扫描元数据并检查风险比例...")
        for f in all_triplets:
            with open(os.path.join(meta_dir, f), 'r') as j:
                meta = json.load(j)
                t2_id = meta['frames'][2]['frame_id']
                risk_path = os.path.join(self.base_dir, 'data', f"{t2_id}.npy")
                if os.path.exists(risk_path):
                    # 快速检查是否有足够的风险点
                    risk = np.load(risk_path)
                    risk_ratio = np.count_nonzero(risk > 0.05) / risk.size
                    if risk_ratio >= min_risk_ratio:
                        self.valid_triplets.append(f)
        
        print(f"筛选完成: {len(self.valid_triplets)} / {len(all_triplets)} 个样本满足门槛")

        # V22: 随机化微块采样 (Randomized Mini-Block Splitting)
        # 1. 将样本划分为大小为 mini_block_size 的连续块
        n = len(self.valid_triplets)
        if n == 0:
            return
            
        num_mini_blocks = int(np.ceil(n / mini_block_size))
        all_block_indices = list(range(num_mini_blocks))
        
        # 2. 随机抽取 10% 的块作为验证集 (固定种子)
        import random
        rng = random.Random(42)
        rng.shuffle(all_block_indices)
        
        val_split_idx = int(num_mini_blocks * 0.1)
        val_block_indices = set(all_block_indices[:val_split_idx])
        
        val_idx = []
        train_idx = []
        
        # 3. 根据块索引分配样本，确保同一块内的样本（时序相关）不跨集
        for b in range(num_mini_blocks):
            start = b * mini_block_size
            end = min(n, (b + 1) * mini_block_size)
            if b in val_block_indices:
                val_idx.extend(range(start, end))
            else:
                train_idx.extend(range(start, end))
        
        if split == 'train':
            self.triplets = [self.valid_triplets[i] for i in train_idx]
            print(f"训练集初始化完成: {len(self.triplets)} 样本 ({num_mini_blocks - len(val_block_indices)} 块)")
        else:
            self.triplets = [self.valid_triplets[i] for i in val_idx]
            print(f"验证集初始化完成: {len(self.triplets)} 样本 ({len(val_block_indices)} 块)")

        self._img_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self._img_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        
        if split == 'train':
            self.color_jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2)
        else:
            self.color_jitter = None

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        meta_path = os.path.join(self.base_dir, 'triplet_meta', self.triplets[idx])
        with open(meta_path, 'r') as f:
            meta = json.load(f)

        # 1. 预先确定增广因子 (确保 12 张图一致性)
        factors = None
        if self.color_jitter and self.split == 'train':
            # 获取随机变换的顺序和因子
            factors = self.color_jitter.get_params(
                self.color_jitter.brightness, self.color_jitter.contrast,
                self.color_jitter.saturation, self.color_jitter.hue
            )

        # 2. 加载全三帧 (t0, t1, t2)
        all_frames_tensors = []
        for frame_meta in meta['frames']:
            fid = frame_meta['frame_id']
            cams = []
            for cam_name in ['front', 'left', 'right', 'rear']:
                img_path = os.path.join(self.base_dir, f'image_{cam_name}', f"{fid}.png")
                img = cv2_imread_unicode(img_path)
                if img is None:
                    img = np.zeros((self.input_size[1], self.input_size[0], 3), dtype=np.uint8)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, self.input_size)
                
                img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                
                # 应用一致的增广 (factors: fn_idx, b, c, s, h)
                if factors is not None:
                    fn_idx, b_f, c_f, s_f, h_f = factors
                    for i in fn_idx:
                        if i == 0 and b_f is not None:
                            img_t = TF.adjust_brightness(img_t, b_f)
                        elif i == 1 and c_f is not None:
                            img_t = TF.adjust_contrast(img_t, c_f)
                        elif i == 2 and s_f is not None:
                            img_t = TF.adjust_saturation(img_t, s_f)
                        elif i == 3 and h_f is not None:
                            img_t = TF.adjust_hue(img_t, h_f)
                
                img_t = (img_t - self._img_mean) / self._img_std
                cams.append(img_t)
            
            # 每一帧拼接成 12 通道
            frame_tensor = torch.cat(cams, dim=0) # [12, H, W]
            all_frames_tensors.append(frame_tensor)
        
        # 每一帧拼接成 12 通道
        t0_t = all_frames_tensors[0]
        t1_t = all_frames_tensors[1]
        t2_t = all_frames_tensors[2]
            
        # 构造序列输入 [3, 12, H, W]
        input_tensor = torch.stack([t0_t, t1_t, t2_t], dim=0)
        
        # V32: 提取运动信息用于 Warping
        # 计算 t0->t2 和 t1->t2 的累积运动
        # 简化模型：dt 为采样步长 * 0.1s，速度取当前帧速度
        motion = {
            'dt': torch.zeros(3),
            'vx': torch.zeros(3),
            'vy': torch.zeros(3),
            'yaw_rate': torch.zeros(3)
        }
        
        # t2 是目标坐标系 (增加兼容性处理：如果旧数据没有速度，设为0)
        v2 = meta['frames'][2].get('ego_velocity', [0.0, 0.0, 0.0])
        y2 = meta['frames'][2].get('yaw_rate', 0.0)
        
        # 为所有帧填充运动状态 (作为条件输入)
        for i in range(3):
            motion['vx'][i] = v2[0]
            motion['vy'][i] = v2[1]
            motion['yaw_rate'][i] = y2
            
        # t0 -> t2 的时间差 (保留 dt 字段以备后用)
        s0 = meta['frames'][0].get('stride_to_next', 1)
        s1 = meta['frames'][1].get('stride_to_next', 1)
        motion['dt'][0] = (s0 + s1) * 0.1
        motion['dt'][1] = s1 * 0.1
        motion['dt'][2] = 0.0

        # 风险图真值 (取 t2 时刻)
        t2_fid = meta['frames'][2]['frame_id']
        risk_path = os.path.join(self.base_dir, 'data', f"{t2_fid}.npy")
        risk = np.load(risk_path).astype(np.float32)
        risk = np.clip(risk, 0.0, 1.0)
        
        if risk.shape != (256, 256):
            risk = cv2.resize(risk, (256, 256), interpolation=cv2.INTER_LINEAR)
            
        target_tensor = torch.from_numpy(risk).unsqueeze(0)
        
        return {
            'input': input_tensor,
            'target': target_tensor,
            'motion': motion,
            'triplet_id': meta['triplet_id']
        }
