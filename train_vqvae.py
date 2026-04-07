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

# 💡 引入我們剛寫好的 VQ-VAE 頂層架構
from model_swin_vqvae import ABUS_3D_Swin_VQVAE

# ==========================================
# 📦 VQ-VAE 專屬無標註資料集 (不需要任何加工，原汁原味)
# ==========================================
class ABUS_Unlabeled_Dataset(Dataset):
    def __init__(self, img_dir, crop_size=(32, 128, 128)):
        self.img_dir = img_dir
        self.crop_size = crop_size
        self.file_list = sorted(glob.glob(os.path.join(img_dir, '*.npy')))
        print(f"📦 無標註資料集載入完成，共 {len(self.file_list)} 個案例用於 VQ 預訓練。")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        img = np.load(file_path, mmap_mode='r')
        d, h, w = img.shape
        cd, ch, cw = self.crop_size

        # 防禦機制：補零 (Padding)
        pad_d = max(0, cd - d)
        pad_h = max(0, ch - h)
        pad_w = max(0, cw - w)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            img = np.pad(img, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            d, h, w = img.shape

        # 純隨機裁切，讓模型學習全局紋理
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
    print("🌟 啟動 Foundation Model: Swin-VQVAE (3D 紋理密碼本) 預訓練產線...")

    # 1. 參數設定與 WandB 初始化
    wandb.init(
        project="ABUS_Foundation_Model",
        name="Swin_VQVAE_Texture_Dict", # 💡 帥氣的新名字
        config={
            "learning_rate": 1.5e-4, 
            "weight_decay": 0.05,
            "epochs": 400,
            "batch_size": 4, 
            "accumulation_steps": 8, 
            "crop_size": (64, 64, 64), 
            "warmup_epochs": 40,
            "run_name": "VQVAE_Texture_Dict" 
        }
    )
    config = wandb.config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 指向你的 pretrain 資料夾
    IMG_DIR = "/data/flyang_storage/ABUSdata/datasets/pretrain_fix"
    
    dataset = ABUS_Unlabeled_Dataset(img_dir=IMG_DIR, crop_size=config.crop_size)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    # 2. 模型初始化與雙卡並行
    model = ABUS_3D_Swin_VQVAE(img_size=config.crop_size, num_embeddings=1024)
    
    if torch.cuda.device_count() > 1:
        print(f"🔥 偵測到 {torch.cuda.device_count()} 張 GPU，啟動 DataParallel 並行運算！")
        model = nn.DataParallel(model)
    model = model.to(device)

    # 3. 優化器與排程器
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.95), weight_decay=config.weight_decay)
    
    def lr_lambda(epoch):
        if epoch < config.warmup_epochs:
            return float(epoch) / float(max(1, config.warmup_epochs))
        progress = float(epoch - config.warmup_epochs) / float(max(1, config.epochs - config.warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 4. 開始訓練
    best_loss = float('inf')
    
    for epoch in range(config.epochs):
        print(f"\n🚀 ====== VQ-VAE 預訓練 第 {epoch+1}/{config.epochs} 回合 ======")
        model.train()
        epoch_loss_sum = 0.0
        
        optimizer.zero_grad()
        
        for batch_idx, batch_imgs in enumerate(dataloader):
            batch_imgs = batch_imgs.to(device)
            
            # 💡 VQ-VAE 前向傳播
            pred, vq_loss = model(batch_imgs)
            
            # 處理 DataParallel 回傳的 vq_loss (取平均)
            vq_loss = vq_loss.mean()
            
            # 💡 計算重建誤差 (L1 Loss 有助於保持超音波邊界銳利，不會像 MSE 那樣過度模糊)
            recon_loss = F.l1_loss(pred, batch_imgs)
            
            # 💡 終極目標：重建畫質 + 字典編碼紀律
            total_loss = recon_loss + vq_loss
            
            # 梯度累加
            (total_loss / config.accumulation_steps).backward()
            
            if ((batch_idx + 1) % config.accumulation_steps == 0) or ((batch_idx + 1) == len(dataloader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                
            epoch_loss_sum += total_loss.item()
            
            # 💡 在 WandB 上分開追蹤兩種 Loss，非常重要！
            wandb.log({
                "epoch": epoch + 1,
                "total_loss": total_loss.item(),
                "recon_loss": recon_loss.item(),
                "vq_loss": vq_loss.item(),
                "learning_rate": optimizer.param_groups[0]['lr']
            })
            
            if (batch_idx + 1) % 10 == 0:
                print(f"   🎯 Batch [{batch_idx+1}/{len(dataloader)}] | Total: {total_loss.item():.4f} (Recon: {recon_loss.item():.4f}, VQ: {vq_loss.item():.4f})")

        # 回合結算
        avg_loss = epoch_loss_sum / len(dataloader)
        scheduler.step()
        
        print(f"📊 第 {epoch+1} 回合結束 | 平均 Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # 存檔機制
        os.makedirs("weights", exist_ok=True)
        
        save_latest = f"swin_vqvae_{config.run_name}_latest.pth"
        latest_path = os.path.join("weights", save_latest)
        torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), latest_path)
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_best = f"swin_vqvae_{config.run_name}_best.pth"
            best_path = os.path.join("weights", save_best)
            torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), best_path)
            print(f"🎉 發現更低的 Loss，已更新最佳權重至 {best_path}")

    print("\n🏆 Swin-VQVAE 預訓練產線全數執行完畢！")
    wandb.finish()