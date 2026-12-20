import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import cv2
import json

# 确保能找到同目录下的模块
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dataset_fast import FastRiskDataset
from model_fast import get_fast_model_ablation_emb

def apply_custom_colormap(data, cmap_name='magma'):
    """
    将 [0, 1] 范围的单通道数据转换为高级色图 (RGB)
    """
    import matplotlib.cm as cm # 延迟导入，防止污染子进程
    colormap = cm.get_cmap(cmap_name)
    colored_data = colormap(data)[..., :3] 
    colored_data = (colored_data * 255).astype(np.uint8)
    return cv2.cvtColor(colored_data, cv2.COLOR_RGB2BGR)

def save_visual_comparison(epoch, model, val_loader, device, fixed_indices):
    """
    V32: 高级视觉呈现。使用固定索引 + Magma 色图。
    """
    model.eval()
    save_dir = os.path.join(os.path.dirname(__file__), f'visual_results_no_emb/epoch_{epoch}')
    os.makedirs(save_dir, exist_ok=True)
    
    with torch.no_grad():
        for i, idx in enumerate(fixed_indices):
            sample = val_loader.dataset[idx]
            input_tensor = sample['input'].unsqueeze(0).to(device)
            target_tensor = sample['target'].unsqueeze(0).to(device)
            motion = {k: v.unsqueeze(0).to(device) for k, v in sample['motion'].items()}
            output_tensor = model(input_tensor, motion=motion)
            
            gt = target_tensor.cpu().numpy().squeeze()
            pred = output_tensor.cpu().numpy().squeeze()
            
            # 高级色图
            gt_color = apply_custom_colormap(gt, 'magma')
            pred_color = apply_custom_colormap(pred, 'magma')
            
            # 误差图 (Viridis)
            error = np.abs(gt - pred)
            error_color = apply_custom_colormap(error, 'viridis')
            
            combined = np.hstack([gt_color, pred_color, error_color])
            triplet_id = sample['triplet_id']
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            color = (255, 255, 255)
            cv2.putText(combined, f"Epoch:{epoch} ID:{triplet_id}", (10, 250), font, 0.4, color, 1)
            
            save_path = os.path.join(save_dir, f"sample_{i:02d}_{triplet_id}.png")
            cv2.imwrite(save_path, combined)

def compute_ssim_gpu(img1, img2, window_size=11):
    C1, C2 = 0.01**2, 0.03**2
    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=window_size//2)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=window_size//2)
    
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    sigma1_sq = F.avg_pool2d(img1*img1, window_size, stride=1, padding=window_size//2) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2*img2, window_size, stride=1, padding=window_size//2) - mu2_sq
    sigma12 = F.avg_pool2d(img1*img2, window_size, stride=1, padding=window_size//2) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()

def compute_rple_gpu(pred, target):
    b, c, h, w = pred.shape
    pred_flat = pred.view(b, -1)
    target_flat = target.view(b, -1)
    idx_p = torch.argmax(pred_flat, dim=1)
    idx_t = torch.argmax(target_flat, dim=1)
    
    # 修复 UserWarning: 使用 rounding_mode='floor'
    py, px = torch.div(idx_p, w, rounding_mode='floor'), idx_p % w
    ty, tx = torch.div(idx_t, w, rounding_mode='floor'), idx_t % w
    
    dist = torch.sqrt((px - tx).float()**2 + (py - ty).float()**2)
    return dist.mean()

class GradientLoss(nn.Module):
    def __init__(self):
        super(GradientLoss, self).__init__()
        kernel_x = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        kernel_y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
        self.register_buffer('kernel_x', torch.FloatTensor(kernel_x).unsqueeze(0).unsqueeze(0))
        self.register_buffer('kernel_y', torch.FloatTensor(kernel_y).unsqueeze(0).unsqueeze(0))

    def forward(self, pred, target):
        gx_p = F.conv2d(pred, self.kernel_x, padding=1)
        gy_p = F.conv2d(pred, self.kernel_y, padding=1)
        gx_t = F.conv2d(target, self.kernel_x, padding=1)
        gy_t = F.conv2d(target, self.kernel_y, padding=1)
        return torch.mean(torch.abs(gx_p - gx_t)) + torch.mean(torch.abs(gy_p - gy_t))

def build_target_weights(targets):
    weights = torch.ones_like(targets)
    weights[targets > 0.05] += 1.0
    weights[targets > 0.4] += 2.0
    weights[targets > 0.7] += 3.0
    return weights

def plot_convergence_analysis(history, save_path):
    import matplotlib.pyplot as plt # 延迟导入
    plt.figure(figsize=(12, 10))
    
    # 尝试使用 seaborn 风格，如果不可用则退回到默认风格
    try:
        plt.style.use('seaborn-v0_8-paper')
    except:
        try:
            plt.style.use('ggplot')
        except:
            pass # 使用 matplotlib 默认风格
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.subplot(2, 2, 1)
    plt.plot(epochs, history['train_l1'], label='L1 Loss')
    plt.plot(epochs, history['train_grad'], label='Grad Loss')
    plt.title('Loss Convergence')
    plt.legend()

    plt.subplot(2, 2, 2)
    s_epochs = [h['epoch'] for h in history['val_ssim']]
    s_vals = [h['value'] for h in history['val_ssim']]
    plt.plot(s_epochs, s_vals, marker='o', color='green')
    plt.title('Val SSIM')

    plt.subplot(2, 2, 3)
    r_epochs = [h['epoch'] for h in history['val_rple']]
    r_vals = [h['value'] for h in history['val_rple']]
    plt.plot(r_epochs, r_vals, marker='s', color='red')
    plt.title('Val RPLE (px)')

    plt.subplot(2, 2, 4)
    plt.plot(epochs, history['val_mae'], label='Global MAE')
    plt.plot(epochs, history['val_wmae'], label='Weighted MAE', ls='--')
    plt.title('Mean Absolute Error')
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # V8: No Emb 消融配置（移除 Camera Embedding，训练 40 轮）
    epochs, batch_size, lr = 40, 2, 1e-4
    grad_accum_steps = 4  # 等效 batch≈8，同时显著降低峰值显存
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'carla_dataset'))
    
    history = {'train_loss': [], 'train_l1': [], 'train_grad': [], 'val_mae': [], 'val_wmae': [], 'val_ssim': [], 'val_rple': [], 'lr': []}
    train_dataset = FastRiskDataset(base_dir=base_dir, split='train', sample_stride=1)
    val_dataset = FastRiskDataset(base_dir=base_dir, split='val', sample_stride=1)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=6,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=True  # 修复：防止最后一个 batch 为 1 导致 BatchNorm 报错
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=6,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )
    
    num_vis = min(10, max(1, len(val_dataset)))
    fixed_indices = [int(i * (len(val_dataset) / num_vis)) for i in range(num_vis)]
    model = get_fast_model_ablation_emb().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    
    # 引入余弦退火调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    
    criterion_l1, criterion_grad = nn.L1Loss(reduction='none'), GradientLoss().to(device)
    grad_loss_weight = 0.5
    
    print(f"🚀 No-Emb 消融训练启动 | 设备: {device} | 训练集: {len(train_dataset)} | 验证集: {len(val_dataset)}")
    best_mae = float('inf')
    
    for epoch in range(epochs):
        model.train()
        l1_sum, grad_sum = 0.0, 0.0
        current_lr = optimizer.param_groups[0]['lr']
        history['lr'].append(current_lr)
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [LR:{current_lr:.2e}]")
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(pbar, start=1):
            inputs = batch['input'].to(device, non_blocking=True)
            targets = batch['target'].to(device, non_blocking=True)
            motion = {k: v.to(device) for k, v in batch['motion'].items()}
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                outputs = model(inputs, motion=motion)
                l1_loss = (criterion_l1(outputs, targets) * build_target_weights(targets)).mean()
                grad_loss = criterion_grad(outputs, targets)
                total_loss = l1_loss + grad_loss_weight * grad_loss

            total_loss = total_loss / grad_accum_steps
            scaler.scale(total_loss).backward()

            if step % grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            l1_sum += l1_loss.item()
            grad_sum += grad_loss.item()
            pbar.set_postfix({'L1': f"{l1_loss.item():.4f}", 'Grad': f"{grad_loss.item():.4f}"})

        # 处理最后不足 grad_accum_steps 的尾批次
        if len(train_loader) % grad_accum_steps != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        
        # 更新学习率
        scheduler.step()
            
        history['train_l1'].append(l1_sum / len(train_loader))
        history['train_grad'].append(grad_sum / len(train_loader))
        history['train_loss'].append(history['train_l1'][-1] + grad_loss_weight * history['train_grad'][-1])

        model.eval()
        v_mae, v_wmae, v_ssim, v_rple = 0.0, 0.0, 0.0, 0.0
        heavy = (epoch + 1) % 5 == 0 or epoch == 0
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch['input'].to(device, non_blocking=True)
                targets = batch['target'].to(device, non_blocking=True)
                motion = {k: v.to(device) for k, v in batch['motion'].items()}
                with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                    outputs = model(inputs, motion=motion)
                v_mae += torch.mean(torch.abs(outputs - targets)).item()
                v_wmae += torch.mean(torch.abs(outputs - targets) * build_target_weights(targets)).item()
                if heavy:
                    v_ssim += compute_ssim_gpu(outputs, targets).item()
                    v_rple += compute_rple_gpu(outputs, targets).item()
        
        history['val_mae'].append(v_mae / len(val_loader))
        history['val_wmae'].append(v_wmae / len(val_loader))
        if heavy:
            history['val_ssim'].append({'epoch': epoch+1, 'value': v_ssim / len(val_loader)})
            history['val_rple'].append({'epoch': epoch+1, 'value': v_rple / len(val_loader)})
            save_visual_comparison(epoch+1, model, val_loader, device, fixed_indices)
        
        print(f"Epoch {epoch+1} 结束: MAE={history['val_mae'][-1]:.4f}, W-MAE={history['val_wmae'][-1]:.4f}")
        if history['val_mae'][-1] < best_mae:
            best_mae = history['val_mae'][-1]
            torch.save(model.state_dict(), os.path.join(os.path.dirname(__file__), 'best_fast_model_no_emb.pth'))

    plot_convergence_analysis(history, os.path.join(os.path.dirname(__file__), 'convergence_analysis_no_emb.png'))
    
    # 保存原始历史数据，便于后续自行绘图
    with open(os.path.join(os.path.dirname(__file__), 'training_history_no_emb.json'), 'w') as f:
        json.dump(history, f, indent=4)
        
    print("验证训练完成，历史数据已导出。")

if __name__ == "__main__":
    train()
