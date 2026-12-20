import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

class ViewGatingModule(nn.Module):
    """
    方案 B: 空间视图门控模块
    学习 4 个相机的空间权重分配，解决衔接处突变
    """
    def __init__(self, in_channels):
        super().__init__()
        # 轻量级门控网络
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels * 4, in_channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, 4, kernel_size=1),
            nn.Softmax(dim=1) # 对 4 个视角生成归一化权重
        )

    def forward(self, x_list):
        # x_list: list of 4 tensors, each [B, C, H, W]
        stacked = torch.cat(x_list, dim=1) # [B, 4C, H, W]
        weights = self.gate(stacked) # [B, 4, H, W]

        # 内存友好的融合写法，避免构建 [B,4,C,H,W] 的大中间张量
        fused = (
            x_list[0] * weights[:, 0:1] +
            x_list[1] * weights[:, 1:2] +
            x_list[2] * weights[:, 2:3] +
            x_list[3] * weights[:, 3:4]
        )
        return fused

class EgoMotionModulator(nn.Module):
    """
    自车运动调制模块：将速度和角速度注入特征图
    代替复杂的 Warping，作为条件先验
    """
    def __init__(self, state_dim=3, feat_dim=512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, feat_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim // 4, feat_dim * 2) # 为每个通道生成 Scale 和 Shift
        )
        
    def forward(self, x, state):
        # x: [B, C, H, W]
        # state: [B, 3] (vx, vy, yaw_rate)
        modulation = self.mlp(state).unsqueeze(-1).unsqueeze(-1) # [B, 2C, 1, 1]
        scale, shift = torch.chunk(modulation, 2, dim=1)
        return x * (1 + scale) + shift

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias):
        super(ConvLSTMCell, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.bias = bias

        self.conv = nn.Conv2d(in_channels=self.input_dim + self.hidden_dim,
                              out_channels=4 * self.hidden_dim,
                              kernel_size=self.kernel_size,
                              padding=self.padding,
                              bias=self.bias)

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state
        combined = torch.cat([input_tensor, h_cur], dim=1)
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        return (torch.zeros(batch_size, self.hidden_dim, height, width, device=self.conv.weight.device),
                torch.zeros(batch_size, self.hidden_dim, height, width, device=self.conv.weight.device))

class GCBlock(nn.Module):
    def __init__(self, in_channels, ratio=0.25):
        super(GCBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = int(in_channels * ratio)
        self.conv_mask = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.softmax = nn.Softmax(dim=2)
        self.transform = nn.Sequential(
            nn.Conv2d(in_channels, self.out_channels, kernel_size=1),
            nn.LayerNorm([self.out_channels, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.out_channels, in_channels, kernel_size=1)
        )
        
    def forward(self, x):
        batch, channel, height, width = x.size()
        input_x = x.view(batch, channel, height * width)
        mask = self.conv_mask(x).view(batch, 1, height * width)
        mask = self.softmax(mask).transpose(1, 2)
        context = torch.matmul(input_x, mask).view(batch, channel, 1, 1)
        return x + self.transform(context)

class CVGTRRiskNet(nn.Module):
    """
    V40: CVG-TR-RiskNet (Cross-View Gated Temporal Risk Network)
    1. Shared Encoder: 4路相机共享 ResNet34 权重，提取纯净视觉特征
    2. Camera Embedding: 显式注入视角先验
    3. View-Gating Fusion: 空间层面的特征平滑缝合，解决衔接处破碎
    4. Ego-Motion Modulation: 运动信息条件化，代替高风险的 Warping
    5. ConvLSTM: 稳定的时序演化建模
    """
    def __init__(self, encoder_name='resnet34', out_channels=1):
        super().__init__()
        # 1. 基础架构 (使用 3 通道 Encoder)
        self.full_model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=out_channels,
            activation='sigmoid'
        )
        
        self.encoder = self.full_model.encoder
        self.encoder_channels = self.encoder.out_channels
        # DeepLabV3+ 默认使用 features[-4] 作为低层 skip 特征（ResNet34 通常为 64 通道）
        self.low_level_idx = -4
        low_channels = self.encoder_channels[self.low_level_idx]
        high_channels = self.encoder_channels[-1]
        
        # 2. Camera Embeddings (4个视角)
        # 为低层特征(idx=0)和高层特征(idx=-1)分别准备 embedding
        self.cam_emb_low = nn.Parameter(torch.randn(4, low_channels, 1, 1))
        self.cam_emb_high = nn.Parameter(torch.randn(4, high_channels, 1, 1))
        
        # 3. View-Gating 模块
        # 低层分辨率高，使用轻量融合避免显存爆炸
        self.gate_low = None
        self.gate_high = ViewGatingModule(high_channels)
        
        # 4. 运动调制模块
        self.motion_modulator = EgoMotionModulator(state_dim=3, feat_dim=high_channels)
        
        # 5. 全局增强与时序处理
        self.gc_block = GCBlock(in_channels=high_channels)
        self.conv_lstm = ConvLSTMCell(
            input_dim=high_channels,
            hidden_dim=256,
            kernel_size=3,
            bias=True
        )
        
        # 6. 融合层
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(256 + high_channels, high_channels, kernel_size=1),
            nn.BatchNorm2d(high_channels),
            nn.ReLU(inplace=True)
        )
        
        self.decoder = self.full_model.decoder
        self.segmentation_head = self.full_model.segmentation_head

    def forward(self, x, motion=None):
        """
        x: [B, T, 12, H, W] -> 内部拆分为 [B, T, 4, 3, H, W]
        motion: dict with 'vx', 'vy', 'yaw_rate' (each [B, T])
        """
        b, t, c, h, w = x.shape
        
        # 1. 拆分视角并共享 Encoder 处理
        # [B, T, 4, 3, H, W] -> [B*T*4, 3, H, W]
        x_views = x.view(b, t, 4, 3, h, w).reshape(-1, 3, h, w)
        
        # V41: 使用梯度检查点 (Gradient Checkpointing) 节省显存
        # 仅在训练阶段且输入需要梯度时启用
        if self.training and x_views.requires_grad:
            from torch.utils.checkpoint import checkpoint
            def create_custom_forward(module):
                def custom_forward(*inputs):
                    return module(*inputs)
                return custom_forward
            all_feats = checkpoint(create_custom_forward(self.encoder), x_views)
        else:
            all_feats = self.encoder(x_views)
        
        # 我们主要融合低层特征 (用于 Decoder) 和高层特征 (用于 ConvLSTM)
        feat_low = all_feats[self.low_level_idx]
        feat_high = all_feats[-1]
        
        # 2. 注入 Camera Embedding
        # 形状变换 [B*T, 4, C, H, W]
        feat_low = feat_low.view(b * t, 4, -1, feat_low.shape[-2], feat_low.shape[-1])
        feat_high = feat_high.view(b * t, 4, -1, feat_high.shape[-2], feat_high.shape[-1])
        
        # 使用广播机制代替原位循环加法 (Fix: Inplace Error)
        # self.cam_emb_low: [4, C, 1, 1] -> unsqueeze(0): [1, 4, C, 1, 1]
        feat_low = feat_low + self.cam_emb_low.unsqueeze(0)
        feat_high = feat_high + self.cam_emb_high.unsqueeze(0)
            
        # 3. View-Gating 空间融合 (4路 -> 1路)
        # 低层特征采用轻量融合：可学习 embedding 后做均值，显著降低显存
        fused_low = feat_low.mean(dim=1)
        # 融合高层特征
        fused_high = self.gate_high([feat_high[:, i] for i in range(4)]) # [B*T, 512, H/32, W/32]
        
        # 4. 全局增强
        fused_high = self.gc_block(fused_high)
        
        # 5. 运动调制 (仅作用于高层特征)
        if motion is not None:
            # 提取当前时刻的运动状态 [B*T, 3]
            vx = motion['vx'].reshape(-1)
            vy = motion['vy'].reshape(-1)
            yr = motion['yaw_rate'].reshape(-1)
            m_state = torch.stack([vx, vy, yr], dim=1)
            fused_high = self.motion_modulator(fused_high, m_state)
            
        # 6. 时序融合 (ConvLSTM)
        _, fh, fw = fused_high.shape[-3:]
        fused_high_seq = fused_high.view(b, t, -1, fh, fw)
        
        h_cur, c_cur = self.conv_lstm.init_hidden(b, (fh, fw))
        for i in range(t):
            h_cur, c_cur = self.conv_lstm(fused_high_seq[:, i], (h_cur, c_cur))
            
        # 7. 最终特征组装与解码
        # 取最后一帧的融合低层特征
        t2_low = fused_low.view(b, t, -1, fused_low.shape[-2], fused_low.shape[-1])[:, -1]
        # 拼接时序特征与最后一帧高层特征
        t2_high = fused_high_seq[:, -1]
        final_high = self.fusion_conv(torch.cat([h_cur, t2_high], dim=1))
        
        # 构造符合 Decoder 输入的特征列表：
        # 中间层使用四视角均值，避免默认偏向前视角，成本也远低于额外注意力模块
        decoder_feats = [f.view(b, t, 4, -1, f.shape[-2], f.shape[-1])[:, -1].mean(dim=1) for f in all_feats]
        
        # 替换为我们融合后的关键特征层
        decoder_feats[self.low_level_idx] = t2_low
        decoder_feats[-1] = final_high
        
        out = self.decoder(*decoder_feats)
        out = self.segmentation_head(out)
        
        if out.shape[-2:] != (256, 256):
            out = F.interpolate(out, size=(256, 256), mode='bilinear', align_corners=True)
            
        return out

def get_fast_model():
    """V40: 完全体 CVG-TR-RiskNet - 共享 Encoder + 视图门控 + 运动调制 + ConvLSTM"""
    return CVGTRRiskNet(encoder_name='resnet34', out_channels=1)


class CVGTRRiskNetNoLSTM(nn.Module):
    """
    V40 Ablation: CVG-TR-RiskNet (Single-Frame)
    保留共享 Encoder、Camera Embedding、View-Gating 和运动调制，去掉 ConvLSTM。
    只使用当前时刻 t2 的单帧特征，专门验证时序模块的贡献。
    """
    def __init__(self, encoder_name='resnet34', out_channels=1):
        super().__init__()
        self.full_model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=out_channels,
            activation='sigmoid'
        )

        self.encoder = self.full_model.encoder
        self.encoder_channels = self.encoder.out_channels
        self.low_level_idx = -4
        low_channels = self.encoder_channels[self.low_level_idx]
        high_channels = self.encoder_channels[-1]

        self.cam_emb_low = nn.Parameter(torch.randn(4, low_channels, 1, 1))
        self.cam_emb_high = nn.Parameter(torch.randn(4, high_channels, 1, 1))

        self.gate_high = ViewGatingModule(high_channels)
        self.motion_modulator = EgoMotionModulator(state_dim=3, feat_dim=high_channels)
        self.gc_block = GCBlock(in_channels=high_channels)

        self.decoder = self.full_model.decoder
        self.segmentation_head = self.full_model.segmentation_head

    def forward(self, x, motion=None):
        """
        x: [B, T, 12, H, W]，仅使用最后一帧 t2 的单帧特征
        motion: dict with 'vx', 'vy', 'yaw_rate' (each [B, T])
        """
        x_cur = x[:, -1]  # [B, 12, H, W]
        b, c, h, w = x_cur.shape

        # 单帧四视图拆分 + 共享 Encoder
        x_views = x_cur.view(b, 4, 3, h, w).reshape(-1, 3, h, w)
        all_feats = self.encoder(x_views)

        feat_low = all_feats[self.low_level_idx].view(
            b, 4, -1, all_feats[self.low_level_idx].shape[-2], all_feats[self.low_level_idx].shape[-1]
        )
        feat_high = all_feats[-1].view(
            b, 4, -1, all_feats[-1].shape[-2], all_feats[-1].shape[-1]
        )

        # camera embedding
        feat_low = feat_low + self.cam_emb_low.unsqueeze(0)
        feat_high = feat_high + self.cam_emb_high.unsqueeze(0)

        # 低层轻量融合：均值
        fused_low = feat_low.mean(dim=1)

        # 高层视图门控 + 全局增强
        fused_high = self.gate_high([feat_high[:, i] for i in range(4)])
        fused_high = self.gc_block(fused_high)

        # 运动调制：仅取当前时刻的运动信息
        if motion is not None:
            vx = motion['vx'][:, -1]
            vy = motion['vy'][:, -1]
            yr = motion['yaw_rate'][:, -1]
            current_state = torch.stack([vx, vy, yr], dim=1)
            fused_high = self.motion_modulator(fused_high, current_state)

        # 解码器输入：其它层做四视图均值，关键层替换为融合特征
        decoder_feats = [
            f.view(b, 4, -1, f.shape[-2], f.shape[-1]).mean(dim=1)
            for f in all_feats
        ]
        decoder_feats[self.low_level_idx] = fused_low
        decoder_feats[-1] = fused_high

        out = self.decoder(*decoder_feats)
        out = self.segmentation_head(out)

        if out.shape[-2:] != (256, 256):
            out = F.interpolate(out, size=(256, 256), mode='bilinear', align_corners=True)
        return out


def get_fast_model_ablation():
    """V40 Ablation: 单帧版 CVG-TR-RiskNet（去掉 ConvLSTM）"""
    return CVGTRRiskNetNoLSTM(encoder_name='resnet34', out_channels=1)


class CVGTRRiskNetNoGating(nn.Module):
    """
    V40 Ablation: CVG-TR-RiskNet (No View-Gating)
    将高层 ViewGatingModule 替换为简单的 Mean Fusion，验证学习权重的必要性。
    """
    def __init__(self, encoder_name='resnet34', out_channels=1):
        super().__init__()
        self.full_model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=out_channels,
            activation='sigmoid'
        )
        
        self.encoder = self.full_model.encoder
        self.encoder_channels = self.encoder.out_channels
        self.low_level_idx = -4
        low_channels = self.encoder_channels[self.low_level_idx]
        high_channels = self.encoder_channels[-1]
        
        self.cam_emb_low = nn.Parameter(torch.randn(4, low_channels, 1, 1))
        self.cam_emb_high = nn.Parameter(torch.randn(4, high_channels, 1, 1))
        
        # 移除 gate_high，改为 Mean Fusion
        self.motion_modulator = EgoMotionModulator(state_dim=3, feat_dim=high_channels)
        self.gc_block = GCBlock(in_channels=high_channels)
        self.conv_lstm = ConvLSTMCell(input_dim=high_channels, hidden_dim=256, kernel_size=3, bias=True)
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(256 + high_channels, high_channels, kernel_size=1),
            nn.BatchNorm2d(high_channels),
            nn.ReLU(inplace=True)
        )
        
        self.decoder = self.full_model.decoder
        self.segmentation_head = self.full_model.segmentation_head

    def forward(self, x, motion=None):
        b, t, c, h, w = x.shape
        x_views = x.view(b, t, 4, 3, h, w).reshape(-1, 3, h, w)
        
        if self.training and x_views.requires_grad:
            from torch.utils.checkpoint import checkpoint
            def create_custom_forward(module):
                def custom_forward(*inputs): return module(*inputs)
                return custom_forward
            all_feats = checkpoint(create_custom_forward(self.encoder), x_views)
        else:
            all_feats = self.encoder(x_views)
            
        feat_low = all_feats[self.low_level_idx].view(b * t, 4, -1, all_feats[self.low_level_idx].shape[-2], all_feats[self.low_level_idx].shape[-1])
        feat_high = all_feats[-1].view(b * t, 4, -1, all_feats[-1].shape[-2], all_feats[-1].shape[-1])
        
        feat_low = feat_low + self.cam_emb_low.unsqueeze(0)
        feat_high = feat_high + self.cam_emb_high.unsqueeze(0)
            
        # 消融：低层和高层全部使用 Mean Fusion
        fused_low = feat_low.mean(dim=1)
        fused_high = feat_high.mean(dim=1)
        
        fused_high = self.gc_block(fused_high)
        
        if motion is not None:
            vx, vy, yr = motion['vx'].reshape(-1), motion['vy'].reshape(-1), motion['yaw_rate'].reshape(-1)
            m_state = torch.stack([vx, vy, yr], dim=1)
            fused_high = self.motion_modulator(fused_high, m_state)
            
        _, fh, fw = fused_high.shape[-3:]
        fused_high_seq = fused_high.view(b, t, -1, fh, fw)
        h_cur, c_cur = self.conv_lstm.init_hidden(b, (fh, fw))
        for i in range(t):
            h_cur, c_cur = self.conv_lstm(fused_high_seq[:, i], (h_cur, c_cur))
            
        t2_low = fused_low.view(b, t, -1, fused_low.shape[-2], fused_low.shape[-1])[:, -1]
        t2_high = fused_high_seq[:, -1]
        final_high = self.fusion_conv(torch.cat([h_cur, t2_high], dim=1))
        
        decoder_feats = [f.view(b, t, 4, -1, f.shape[-2], f.shape[-1])[:, -1].mean(dim=1) for f in all_feats]
        decoder_feats[self.low_level_idx] = t2_low
        decoder_feats[-1] = final_high
        
        out = self.decoder(*decoder_feats)
        out = self.segmentation_head(out)
        if out.shape[-2:] != (256, 256):
            out = F.interpolate(out, size=(256, 256), mode='bilinear', align_corners=True)
        return out

def get_fast_model_ablation_gating():
    """V40 Ablation: 无视图门控版（高层改为 Mean Fusion）"""
    return CVGTRRiskNetNoGating(encoder_name='resnet34', out_channels=1)


class CVGTRRiskNetEarlyFusion(nn.Module):
    """
    V40 Ablation: Early Fusion Baseline
    将 4 路相机在输入端拼接 (12-channel)，使用单路 Encoder 处理。
    保留 ConvLSTM 以确保时序对比的公平性，但移除 Camera Embedding 和 View-Gating。
    """
    def __init__(self, encoder_name='resnet34', out_channels=1):
        super().__init__()
        self.full_model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=12, # 4 views * 3 channels
            classes=out_channels,
            activation='sigmoid'
        )
        
        self.encoder = self.full_model.encoder
        self.encoder_channels = self.encoder.out_channels
        high_channels = self.encoder_channels[-1]
        
        # 保留 ConvLSTM 和 GCBlock 以对齐 V40 的后期处理能力
        self.gc_block = GCBlock(in_channels=high_channels)
        self.conv_lstm = ConvLSTMCell(
            input_dim=high_channels,
            hidden_dim=256,
            kernel_size=3,
            bias=True
        )
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(256 + high_channels, high_channels, kernel_size=1),
            nn.BatchNorm2d(high_channels),
            nn.ReLU(inplace=True)
        )
        
        self.decoder = self.full_model.decoder
        self.segmentation_head = self.full_model.segmentation_head

    def forward(self, x, motion=None):
        # x: [B, T, 12, H, W]
        b, t, c, h, w = x.shape
        
        # 1. 直接通过 12 通道 Encoder (B*T 为 batch 维度)
        x_reshaped = x.view(b * t, 12, h, w)
        all_feats = self.encoder(x_reshaped)
        feat_high = all_feats[-1]
        
        # 2. 全局增强
        feat_high = self.gc_block(feat_high)
        
        # 3. 时序融合 (ConvLSTM)
        _, fh, fw = feat_high.shape[-3:]
        feat_high_seq = feat_high.view(b, t, -1, fh, fw)
        
        h_cur, c_cur = self.conv_lstm.init_hidden(b, (fh, fw))
        for i in range(t):
            h_cur, c_cur = self.conv_lstm(feat_high_seq[:, i], (h_cur, c_cur))
            
        # 4. 最终特征组装与解码
        # 取最后一帧的高层特征
        t2_high = feat_high_seq[:, -1]
        final_high = self.fusion_conv(torch.cat([h_cur, t2_high], dim=1))
        
        # 构造符合 Decoder 输入的特征列表 (取最后一帧)
        decoder_feats = [f.view(b, t, -1, f.shape[-2], f.shape[-1])[:, -1] for f in all_feats]
        decoder_feats[-1] = final_high
        
        out = self.decoder(*decoder_feats)
        out = self.segmentation_head(out)
        
        if out.shape[-2:] != (256, 256):
            out = F.interpolate(out, size=(256, 256), mode='bilinear', align_corners=True)
            
        return out

def get_fast_model_ablation_early_fusion():
    """V40 Ablation: 早期融合版（12通道输入，无共享Encoder/视图门控）"""
    return CVGTRRiskNetEarlyFusion(encoder_name='resnet34', out_channels=1)


class CVGTRRiskNetNoMotion(nn.Module):
    """
    V40 Ablation: CVG-TR-RiskNet (No Ego-Motion Modulation)
    保留共享 Encoder、Camera Embedding、View-Gating 和 ConvLSTM，但去掉运动调制模块。
    验证自车运动信息作为条件先验对风险场预测的贡献。
    """
    def __init__(self, encoder_name='resnet34', out_channels=1):
        super().__init__()
        self.full_model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=out_channels,
            activation='sigmoid'
        )
        
        self.encoder = self.full_model.encoder
        self.encoder_channels = self.encoder.out_channels
        self.low_level_idx = -4
        low_channels = self.encoder_channels[self.low_level_idx]
        high_channels = self.encoder_channels[-1]
        
        self.cam_emb_low = nn.Parameter(torch.randn(4, low_channels, 1, 1))
        self.cam_emb_high = nn.Parameter(torch.randn(4, high_channels, 1, 1))
        
        self.gate_high = ViewGatingModule(high_channels)
        self.gc_block = GCBlock(in_channels=high_channels)
        self.conv_lstm = ConvLSTMCell(input_dim=high_channels, hidden_dim=256, kernel_size=3, bias=True)
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(256 + high_channels, high_channels, kernel_size=1),
            nn.BatchNorm2d(high_channels),
            nn.ReLU(inplace=True)
        )
        
        self.decoder = self.full_model.decoder
        self.segmentation_head = self.full_model.segmentation_head

    def forward(self, x, motion=None):
        b, t, c, h, w = x.shape
        x_views = x.view(b, t, 4, 3, h, w).reshape(-1, 3, h, w)
        
        if self.training and x_views.requires_grad:
            from torch.utils.checkpoint import checkpoint
            def create_custom_forward(module):
                def custom_forward(*inputs): return module(*inputs)
                return custom_forward
            all_feats = checkpoint(create_custom_forward(self.encoder), x_views)
        else:
            all_feats = self.encoder(x_views)
            
        feat_low = all_feats[self.low_level_idx].view(b * t, 4, -1, all_feats[self.low_level_idx].shape[-2], all_feats[self.low_level_idx].shape[-1])
        feat_high = all_feats[-1].view(b * t, 4, -1, all_feats[-1].shape[-2], all_feats[-1].shape[-1])
        
        feat_low = feat_low + self.cam_emb_low.unsqueeze(0)
        feat_high = feat_high + self.cam_emb_high.unsqueeze(0)
            
        fused_low = feat_low.mean(dim=1)
        fused_high = self.gate_high([feat_high[:, i] for i in range(4)])
        
        fused_high = self.gc_block(fused_high)
        
        # 消融：移除运动调制逻辑
            
        _, fh, fw = fused_high.shape[-3:]
        fused_high_seq = fused_high.view(b, t, -1, fh, fw)
        h_cur, c_cur = self.conv_lstm.init_hidden(b, (fh, fw))
        for i in range(t):
            h_cur, c_cur = self.conv_lstm(fused_high_seq[:, i], (h_cur, c_cur))
            
        t2_low = fused_low.view(b, t, -1, fused_low.shape[-2], fused_low.shape[-1])[:, -1]
        t2_high = fused_high_seq[:, -1]
        final_high = self.fusion_conv(torch.cat([h_cur, t2_high], dim=1))
        
        decoder_feats = [f.view(b, t, 4, -1, f.shape[-2], f.shape[-1])[:, -1].mean(dim=1) for f in all_feats]
        decoder_feats[self.low_level_idx] = t2_low
        decoder_feats[-1] = final_high
        
        out = self.decoder(*decoder_feats)
        out = self.segmentation_head(out)
        if out.shape[-2:] != (256, 256):
            out = F.interpolate(out, size=(256, 256), mode='bilinear', align_corners=True)
        return out

def get_fast_model_ablation_motion():
    """V40 Ablation: 无运动调制版"""
    return CVGTRRiskNetNoMotion(encoder_name='resnet34', out_channels=1)


class CVGTRRiskNetNoGC(nn.Module):
    """
    V40 Ablation: CVG-TR-RiskNet (No GCBlock)
    保留共享 Encoder、Camera Embedding、View-Gating、运动调制和 ConvLSTM，但去掉 GCBlock。
    验证全局上下文增强模块对风险场预测的贡献。
    """
    def __init__(self, encoder_name='resnet34', out_channels=1):
        super().__init__()
        self.full_model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=out_channels,
            activation='sigmoid'
        )
        
        self.encoder = self.full_model.encoder
        self.encoder_channels = self.encoder.out_channels
        self.low_level_idx = -4
        low_channels = self.encoder_channels[self.low_level_idx]
        high_channels = self.encoder_channels[-1]
        
        self.cam_emb_low = nn.Parameter(torch.randn(4, low_channels, 1, 1))
        self.cam_emb_high = nn.Parameter(torch.randn(4, high_channels, 1, 1))
        
        self.gate_high = ViewGatingModule(high_channels)
        self.motion_modulator = EgoMotionModulator(state_dim=3, feat_dim=high_channels)
        # 移除 gc_block
        self.conv_lstm = ConvLSTMCell(input_dim=high_channels, hidden_dim=256, kernel_size=3, bias=True)
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(256 + high_channels, high_channels, kernel_size=1),
            nn.BatchNorm2d(high_channels),
            nn.ReLU(inplace=True)
        )
        
        self.decoder = self.full_model.decoder
        self.segmentation_head = self.full_model.segmentation_head

    def forward(self, x, motion=None):
        b, t, c, h, w = x.shape
        x_views = x.view(b, t, 4, 3, h, w).reshape(-1, 3, h, w)
        
        if self.training and x_views.requires_grad:
            from torch.utils.checkpoint import checkpoint
            def create_custom_forward(module):
                def custom_forward(*inputs): return module(*inputs)
                return custom_forward
            all_feats = checkpoint(create_custom_forward(self.encoder), x_views)
        else:
            all_feats = self.encoder(x_views)
            
        feat_low = all_feats[self.low_level_idx].view(b * t, 4, -1, all_feats[self.low_level_idx].shape[-2], all_feats[self.low_level_idx].shape[-1])
        feat_high = all_feats[-1].view(b * t, 4, -1, all_feats[-1].shape[-2], all_feats[-1].shape[-1])
        
        feat_low = feat_low + self.cam_emb_low.unsqueeze(0)
        feat_high = feat_high + self.cam_emb_high.unsqueeze(0)
            
        fused_low = feat_low.mean(dim=1)
        fused_high = self.gate_high([feat_high[:, i] for i in range(4)])
        
        # 消融：移除 gc_block 增强
        
        if motion is not None:
            vx, vy, yr = motion['vx'].reshape(-1), motion['vy'].reshape(-1), motion['yaw_rate'].reshape(-1)
            m_state = torch.stack([vx, vy, yr], dim=1)
            fused_high = self.motion_modulator(fused_high, m_state)
            
        _, fh, fw = fused_high.shape[-3:]
        fused_high_seq = fused_high.view(b, t, -1, fh, fw)
        h_cur, c_cur = self.conv_lstm.init_hidden(b, (fh, fw))
        for i in range(t):
            h_cur, c_cur = self.conv_lstm(fused_high_seq[:, i], (h_cur, c_cur))
            
        t2_low = fused_low.view(b, t, -1, fused_low.shape[-2], fused_low.shape[-1])[:, -1]
        t2_high = fused_high_seq[:, -1]
        final_high = self.fusion_conv(torch.cat([h_cur, t2_high], dim=1))
        
        decoder_feats = [f.view(b, t, 4, -1, f.shape[-2], f.shape[-1])[:, -1].mean(dim=1) for f in all_feats]
        decoder_feats[self.low_level_idx] = t2_low
        decoder_feats[-1] = final_high
        
        out = self.decoder(*decoder_feats)
        out = self.segmentation_head(out)
        if out.shape[-2:] != (256, 256):
            out = F.interpolate(out, size=(256, 256), mode='bilinear', align_corners=True)
        return out

def get_fast_model_ablation_gc():
    """V40 Ablation: 无 GCBlock 版"""
    return CVGTRRiskNetNoGC(encoder_name='resnet34', out_channels=1)


class CVGTRRiskNetNoEmb(nn.Module):
    """
    V40 Ablation: CVG-TR-RiskNet (No Camera Embedding)
    保留共享 Encoder、View-Gating、运动调制、GCBlock 和 ConvLSTM，但去掉 Camera Embedding。
    验证显式视角先验对多相机特征融合的贡献。
    """
    def __init__(self, encoder_name='resnet34', out_channels=1):
        super().__init__()
        self.full_model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=out_channels,
            activation='sigmoid'
        )
        
        self.encoder = self.full_model.encoder
        self.encoder_channels = self.encoder.out_channels
        self.low_level_idx = -4
        low_channels = self.encoder_channels[self.low_level_idx]
        high_channels = self.encoder_channels[-1]
        
        # 移除 cam_emb_low 和 cam_emb_high
        
        self.gate_high = ViewGatingModule(high_channels)
        self.motion_modulator = EgoMotionModulator(state_dim=3, feat_dim=high_channels)
        self.gc_block = GCBlock(in_channels=high_channels)
        self.conv_lstm = ConvLSTMCell(input_dim=high_channels, hidden_dim=256, kernel_size=3, bias=True)
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(256 + high_channels, high_channels, kernel_size=1),
            nn.BatchNorm2d(high_channels),
            nn.ReLU(inplace=True)
        )
        
        self.decoder = self.full_model.decoder
        self.segmentation_head = self.full_model.segmentation_head

    def forward(self, x, motion=None):
        b, t, c, h, w = x.shape
        x_views = x.view(b, t, 4, 3, h, w).reshape(-1, 3, h, w)
        
        if self.training and x_views.requires_grad:
            from torch.utils.checkpoint import checkpoint
            def create_custom_forward(module):
                def custom_forward(*inputs): return module(*inputs)
                return custom_forward
            all_feats = checkpoint(create_custom_forward(self.encoder), x_views)
        else:
            all_feats = self.encoder(x_views)
            
        feat_low = all_feats[self.low_level_idx].view(b * t, 4, -1, all_feats[self.low_level_idx].shape[-2], all_feats[self.low_level_idx].shape[-1])
        feat_high = all_feats[-1].view(b * t, 4, -1, all_feats[-1].shape[-2], all_feats[-1].shape[-1])
        
        # 消融：移除 Camera Embedding 注入
            
        fused_low = feat_low.mean(dim=1)
        fused_high = self.gate_high([feat_high[:, i] for i in range(4)])
        
        fused_high = self.gc_block(fused_high)
        
        if motion is not None:
            vx, vy, yr = motion['vx'].reshape(-1), motion['vy'].reshape(-1), motion['yaw_rate'].reshape(-1)
            m_state = torch.stack([vx, vy, yr], dim=1)
            fused_high = self.motion_modulator(fused_high, m_state)
            
        _, fh, fw = fused_high.shape[-3:]
        fused_high_seq = fused_high.view(b, t, -1, fh, fw)
        h_cur, c_cur = self.conv_lstm.init_hidden(b, (fh, fw))
        for i in range(t):
            h_cur, c_cur = self.conv_lstm(fused_high_seq[:, i], (h_cur, c_cur))
            
        t2_low = fused_low.view(b, t, -1, fused_low.shape[-2], fused_low.shape[-1])[:, -1]
        t2_high = fused_high_seq[:, -1]
        final_high = self.fusion_conv(torch.cat([h_cur, t2_high], dim=1))
        
        decoder_feats = [f.view(b, t, 4, -1, f.shape[-2], f.shape[-1])[:, -1].mean(dim=1) for f in all_feats]
        decoder_feats[self.low_level_idx] = t2_low
        decoder_feats[-1] = final_high
        
        out = self.decoder(*decoder_feats)
        out = self.segmentation_head(out)
        if out.shape[-2:] != (256, 256):
            out = F.interpolate(out, size=(256, 256), mode='bilinear', align_corners=True)
        return out

def get_fast_model_ablation_emb():
    """V40 Ablation: 无 Camera Embedding 版"""
    return CVGTRRiskNetNoEmb(encoder_name='resnet34', out_channels=1)


if __name__ == "__main__":
    # model = get_fast_model_ablation()
    # model = get_fast_model_ablation_gating()
    # model = get_fast_model_ablation_early_fusion()
    # model = get_fast_model_ablation_motion()
    # model = get_fast_model_ablation_gc()
    model = get_fast_model_ablation_emb()
    dummy_input = torch.randn(1, 3, 12, 512, 768)
    # 模拟运动信息
    dummy_motion = {
        'vx': torch.randn(1, 3),
        'vy': torch.randn(1, 3),
        'yaw_rate': torch.randn(1, 3)
    }
    output = model(dummy_input, motion=dummy_motion)
    print(f"CVG-TR-RiskNet Ablation Loaded successfully.")
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
