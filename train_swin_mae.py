import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3" 
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import wandb
import glob
import math

# 引入我們剛剛確認過完美閉環的 MAE 頂層架構
from model_swin_mae_full import ABUS_3D_SwinMAE

# ==========================================
# 💡 專為 MAE 設計的極速無標註資料集
# ==========================================
class ABUS_Unlabeled_Dataset(Dataset):
    def __init__(self, img_dir, crop_size=(32, 128, 128)):
        self.img_dir = img_dir
        self.crop_size = crop_size
        # 直接抓取資料夾內所有 .npy 檔案
        self.file_list = sorted(glob.glob(os.path.join(img_dir, '*.npy')))
        print(f"📦 無標註資料集載入完成，共 {len(self.file_list)} 個案例用於預訓練。")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        img = np.load(file_path, mmap_mode='r')
        d, h, w = img.shape
        cd, ch, cw = self.crop_size

        # 防禦機制：如果原始影像比裁切框小，先補零 (Padding)
        pad_d = max(0, cd - d)
        pad_h = max(0, ch - h)
        pad_w = max(0, cw - w)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            img = np.pad(img, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            d, h, w = img.shape

        # MAE 預訓練不需要導航到腫瘤，純隨機裁切讓模型學習全局解剖結構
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
    print("🌟 啟動 Foundation Model: 3D Swin-MAE 預訓練產線...")

    # 1. 參數設定與 WandB 初始化
    wandb.init(
        project="ABUS_Foundation_Model",
        name="SwinMAE_Isotropic_True3D_Norm", 
        config={
            "learning_rate": 1.5e-4, 
            "weight_decay": 0.05,
            "epochs": 400,
            "batch_size": 4, 
            "accumulation_steps": 8, 
            "crop_size": (64, 64, 64), 
            "mask_ratio": 0.75, 
            "warmup_epochs": 40,
            "run_name": "Isotropic_True3D_Norm"
        }
    )
    config = wandb.config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 💡 指向你指定的資料位置 (若你有更大的 unlabel pool 可以直接改這裡)
    IMG_DIR = "/data/flyang_storage/ABUSdata/datasets/pretrain_fix"
    
    dataset = ABUS_Unlabeled_Dataset(img_dir=IMG_DIR, crop_size=config.crop_size)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    # 2. 模型初始化與雙卡並行 (DataParallel)
    model = ABUS_3D_SwinMAE(img_size=config.crop_size)
    
    if torch.cuda.device_count() > 1:
        print(f"🔥 偵測到 {torch.cuda.device_count()} 張 GPU，啟動 DataParallel 並行運算！")
        model = nn.DataParallel(model)
    model = model.to(device)

    # 3. 優化器與排程器 (AdamW + Cosine Annealing with Warmup)
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.95), weight_decay=config.weight_decay)
    
    # 為了讓模型初期不崩潰，手刻一個帶有 Warmup 的 Cosine Scheduler
    def lr_lambda(epoch):
        if epoch < config.warmup_epochs:
            return float(epoch) / float(max(1, config.warmup_epochs))
        progress = float(epoch - config.warmup_epochs) / float(max(1, config.epochs - config.warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 4. 開始訓練
    best_loss = float('inf')
    
    for epoch in range(config.epochs):
        print(f"\n🚀 ====== 預訓練 第 {epoch+1}/{config.epochs} 回合 ======")
        model.train()
        epoch_loss_sum = 0.0
        
        optimizer.zero_grad()
        
        for batch_idx, batch_imgs in enumerate(dataloader):
            batch_imgs = batch_imgs.to(device)
            
            # MAE 前向傳播 (Loss 已經在模型內部算好了)
            loss, _, _ = model(batch_imgs, mask_ratio=config.mask_ratio)
            
            # DataParallel 會把多張卡的 Loss 變成長度為卡數的 Vector，需要取平均
            loss = loss.mean()
            
            # 梯度累加 (Gradient Accumulation)
            (loss / config.accumulation_steps).backward()
            
            if ((batch_idx + 1) % config.accumulation_steps == 0) or ((batch_idx + 1) == len(dataloader)):
                # 梯度裁切防爆
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                
            epoch_loss_sum += loss.item()
            
            wandb.log({
                "epoch": epoch + 1,
                "batch_loss": loss.item(),
                "learning_rate": optimizer.param_groups[0]['lr']
            })
            
            if (batch_idx + 1) % 10 == 0:
                print(f"   🎯 Batch [{batch_idx+1}/{len(dataloader)}] | MAE Reconstruction Loss: {loss.item():.4f}")

        # 回合結算
        avg_loss = epoch_loss_sum / len(dataloader)
        scheduler.step()
        
        print(f"📊 第 {epoch+1} 回合結束 | 平均 Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # 存檔機制
        os.makedirs("weights", exist_ok=True)
        
        # 儲存 Latest
        save_latest = f"swin_mae_{config.run_name}_latest.pth"
        latest_path = os.path.join("weights", save_latest)
        torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), latest_path)
        
        # 儲存 Best
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_best = f"swin_mae_{config.run_name}_best.pth"
            best_path = os.path.join("weights", save_best)
            torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), best_path)
            print(f"🎉 發現更低的 Loss，已更新最佳權重至 {best_path}")

    print("\n🏆 Swin-MAE 預訓練產線全數執行完畢！")
    wandb.finish()