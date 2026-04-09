import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3" 
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import wandb
import glob
import math

# 💡 引入我們剛寫好的純粹 SimMIM 架構
from model_swin_simmim import ABUS_3D_Swin_SimMIM

# ==========================================
# 📦 原汁原味的無標註資料集 (不需要任何加工)
# ==========================================
class ABUS_Unlabeled_Dataset(Dataset):
    def __init__(self, img_dir, crop_size=(64, 64, 64)):
        self.img_dir = img_dir
        self.crop_size = crop_size
        self.file_list = sorted(glob.glob(os.path.join(img_dir, '*.npy')))
        print(f"📦 SimMIM 預訓練資料集載入完成，共 {len(self.file_list)} 個案例。")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        img = np.load(file_path, mmap_mode='r')
        d, h, w = img.shape
        cd, ch, cw = self.crop_size

        pad_d = max(0, cd - d)
        pad_h = max(0, ch - h)
        pad_w = max(0, cw - w)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            img = np.pad(img, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            d, h, w = img.shape

        start_d = np.random.randint(0, max(1, d - cd + 1))
        start_h = np.random.randint(0, max(1, h - ch + 1))
        start_w = np.random.randint(0, max(1, w - cw + 1))

        img_crop = img[start_d:start_d+cd, start_h:start_h+ch, start_w:start_w+cw]
        
        # 轉 Tensor 並正規化到 0-1
        img_tensor = torch.from_numpy(img_crop.copy()).float().unsqueeze(0) / 255.0

        return img_tensor

# ==========================================
# 🚀 主訓練迴圈
# ==========================================
if __name__ == "__main__":
    print("🌟 啟動 2026 主流 Foundation Model: Swin-SimMIM 預訓練產線...")

    # 1. 參數設定與 WandB 初始化
    wandb.init(
        project="ABUS_Foundation_Model",
        name="Swin_SimMIM_Pretrain",
        config={
            "learning_rate": 2e-4,
            "weight_decay": 0.05,
            "epochs": 400,
            "crop_size": (64, 64, 64),
            "batch_size": 8,
            "accumulation_steps": 2,
            
            "warmup_epochs": 40,
            "mask_ratio": 0.60,        
            "run_name": "SimMIM_Pretrain"
        }
    )
    config = wandb.config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    IMG_DIR = "../ABUSdata/datasets/pretrain_fix"
    
    dataset = ABUS_Unlabeled_Dataset(img_dir=IMG_DIR, crop_size=config.crop_size)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    model = ABUS_3D_Swin_SimMIM(img_size=config.crop_size)
    
    if torch.cuda.device_count() > 1:
        print(f"🔥 偵測到 {torch.cuda.device_count()} 張 GPU，啟動 DataParallel 並行運算！")
        model = nn.DataParallel(model)
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.999), weight_decay=config.weight_decay)
    
    def lr_lambda(epoch):
        if epoch < config.warmup_epochs:
            return float(epoch) / float(max(1, config.warmup_epochs))
        progress = float(epoch - config.warmup_epochs) / float(max(1, config.epochs - config.warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_loss = float('inf')
    
    for epoch in range(config.epochs):
        print(f"\n🚀 ====== SimMIM 預訓練 第 {epoch+1}/{config.epochs} 回合 ======")
        model.train()
        epoch_loss_sum = 0.0
        
        optimizer.zero_grad()
        
        for batch_idx, batch_imgs in enumerate(dataloader):
            batch_imgs = batch_imgs.to(device)
            
            # 前向傳播，取得預測圖與 Patch 級別的 Mask 矩陣
            pred_imgs, mask_bool = model(batch_imgs, mask_ratio=config.mask_ratio)
            
            # ==========================================
            # 💡 SimMIM 核心 Loss：只算被遮住的地方！
            # ==========================================
            # mask_bool 形狀是 [B, 1, 16, 16, 16] (1 代表沒遮, 0 代表被遮)
            # 將它放大到原圖大小 [B, 1, 64, 64, 64]
            mask_upsampled = F.interpolate(mask_bool.float(), size=config.crop_size, mode='nearest')
            
            # 反轉 Mask：我們只要被遮住的地方 (1 代表被遮, 0 代表沒遮)
            masked_regions = 1.0 - mask_upsampled
            
            # 計算全圖的 L1 誤差 (L1 能讓超音波的細節更銳利，比 MSE 適合)
            pixel_loss = F.l1_loss(pred_imgs, batch_imgs, reduction='none')
            
            # 乘上遮罩，只保留被遮住區域的誤差，並計算平均值
            loss = (pixel_loss * masked_regions).sum() / (masked_regions.sum() + 1e-8)
            # ==========================================
            
            (loss / config.accumulation_steps).backward()
            
            if ((batch_idx + 1) % config.accumulation_steps == 0) or ((batch_idx + 1) == len(dataloader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                
            epoch_loss_sum += loss.item() * config.accumulation_steps
            
            wandb.log({
                "epoch": epoch + 1,
                "simmim_loss": loss.item() * config.accumulation_steps,
                "learning_rate": optimizer.param_groups[0]['lr']
            })
            
            if (batch_idx + 1) % 10 == 0:
                print(f"   🎯 Batch [{batch_idx+1}/{len(dataloader)}] | Masked L1 Loss: {loss.item() * config.accumulation_steps:.4f}")

        avg_loss = epoch_loss_sum / len(dataloader)
        scheduler.step()
        
        print(f"📊 第 {epoch+1} 回合結束 | 平均 Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        os.makedirs("weights", exist_ok=True)
        save_latest = f"swin_simmim_{config.run_name}_latest.pth"
        latest_path = os.path.join("weights", save_latest)
        torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), latest_path)
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_best = f"swin_simmim_{config.run_name}_best.pth"
            best_path = os.path.join("weights", save_best)
            torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), best_path)
            print(f"🎉 發現更低的 Loss，已更新最佳權重至 {best_path}")

    print("\n🏆 Swin-SimMIM 預訓練產線全數執行完畢！")
    wandb.finish()