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
import random
from scipy.ndimage import gaussian_filter

# 💡 [預先載入你的模型庫]
from model_swin_simmim import ABUS_3D_Swin_SimMIM
from model_swin_mae import ABUS_3D_SwinMAE
from model_mae import ABUS_3D_ViT_MAE
# from stunet_pretrain import ABUS_STUNet_DAE  # 未來可以加入這個

# ==========================================
# 🏭 預訓練模型兵工廠 (Factory Pattern)
# ==========================================
def build_pretrain_model(model_name, img_size, device):
    """
    統一配發預訓練模型。
    未來新增任何預訓練架構，只需在這裡增加 elif 即可，完全不影響主程式。
    """
    print(f"🏭 預訓練兵工廠啟動，正在組裝: {model_name}...")
    
    if model_name == "Swin_SimMIM":
        # Swin Transformer 搭配 SimMIM
        model = ABUS_3D_Swin_SimMIM(img_size=img_size)
    
    elif model_name == "Swin_MAE":
        # Swin 搭配 MAE (包含學長特調邊緣萃取)
        model = ABUS_3D_SwinMAE(img_size=img_size)
    elif model_name == "ViT_MAE":      # 👈 新增這段
        # 純 Vision Transformer 架構的 MAE
        # 這裡會預設帶入 (128,128,128)
        model = ABUS_3D_ViT_MAE(img_size=img_size, patch_size=(8, 8, 8))
    elif model_name == "STUNet_DAE":
        # 假設未來的純 CNN 預訓練 (只有 DAE 降噪，沒有遮蔽)
        # model = ABUS_STUNet_DAE(in_channels=1, ...)
        raise NotImplementedError("STU-Net 預訓練尚未實作")
        
    else:
        raise ValueError(f"❌ 找不到指定的預訓練模型: {model_name}")
        
    return model.to(device)


# ==========================================
# 📦 預訓練無標註資料集 (DAE 髒圖生成器)
# ==========================================
class ABUS_Unlabeled_Dataset(Dataset):
    def __init__(self, img_dir, crop_size=(128, 128, 128), use_dae=False):
        self.img_dir = img_dir
        self.crop_size = crop_size
        self.file_list = sorted(glob.glob(os.path.join(img_dir, '*.npy')))
        self.use_dae = use_dae
        print(f"📦 預訓練資料集載入完成，共 {len(self.file_list)} 個案例。")

    def __len__(self):
        return len(self.file_list)

    def add_ultrasound_noise(self, img_array):
        noisy_img = img_array.copy().astype(np.float32)
        
        if random.random() < 0.5: 
            speckle_noise = np.random.normal(0, 0.15, noisy_img.shape) 
            noisy_img = noisy_img * (1 + speckle_noise)

        if random.random() < 0.3: 
            gauss_noise = np.random.normal(0, 10, noisy_img.shape) 
            noisy_img = noisy_img + gauss_noise
            
        if random.random() < 0.2: 
            sigma = random.uniform(0.5, 1.5)
            noisy_img = gaussian_filter(noisy_img, sigma=sigma)
            
        noisy_img = np.clip(noisy_img, 0, 255)
        return noisy_img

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

        clean_crop = img[start_d:start_d+cd, start_h:start_h+ch, start_w:start_w+cw]
        if self.use_dae:
            noisy_crop = self.add_ultrasound_noise(clean_crop)
        else:
            noisy_crop = clean_crop
        
        clean_tensor = torch.from_numpy(clean_crop.copy()).float().unsqueeze(0) / 255.0
        noisy_tensor = torch.from_numpy(noisy_crop.copy()).float().unsqueeze(0) / 255.0

        return noisy_tensor, clean_tensor


# ==========================================
# 🚀 主預訓練產線
# ==========================================
if __name__ == "__main__":
    print("🌟 啟動 ABUS Foundation Model: 統一預訓練產線...")

    wandb.init(
        project="ABUS_Foundation_Model",
        name="Pretrain_Swin_SimMIM_128", 
        config={
            "model_name": "Swin_SimMIM",  # 🎯 [核心切換開關] 未來想換模型只要改這裡
            "learning_rate": 2e-4,
            "weight_decay": 0.05,
            "epochs": 400,
            "crop_size": (64, 64, 64),
            "batch_size": 4,
            "accumulation_steps": 4,
            "warmup_epochs": 40,
            "mask_ratio": 0.60,
            "dae_weight": 0.5,
            "run_name": "Swin_SimMIM_Pretrain_128"
        }
    )
    config = wandb.config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    IMG_DIR = "../ABUSdata/datasets/pretrain_fix"
    
    # 1. 準備共用資料集
    dataset = ABUS_Unlabeled_Dataset(img_dir=IMG_DIR, crop_size=config.crop_size, use_dae=(config.dae_weight > 0))
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    # 2. 透過兵工廠動態呼叫模型
    model = build_pretrain_model(model_name=config.model_name, img_size=config.crop_size, device=device)
    
    if torch.cuda.device_count() > 1:
        print(f"🔥 偵測到 {torch.cuda.device_count()} 張 GPU，啟動 DataParallel 並行運算！")
        model = nn.DataParallel(model)

    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.999), weight_decay=config.weight_decay)
    
    def lr_lambda(epoch):
        if epoch < config.warmup_epochs:
            return float(epoch) / float(max(1, config.warmup_epochs))
        progress = float(epoch - config.warmup_epochs) / float(max(1, config.epochs - config.warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_loss = float('inf')
    
    for epoch in range(config.epochs):
        print(f"\n🚀 ====== [{config.model_name}] 預訓練 第 {epoch+1}/{config.epochs} 回合 ======")
        model.train()
        epoch_loss_sum = 0.0
        optimizer.zero_grad()
        
        for batch_idx, (batch_noisy, batch_clean) in enumerate(dataloader):
            batch_noisy = batch_noisy.to(device)
            batch_clean = batch_clean.to(device)
            
            # --- 💡 處理不同模型的輸出差異 ---
            if config.model_name == "Swin_SimMIM":
                # SimMIM 架構會負責挖洞，並回傳預測圖與挖洞遮罩
                pred_imgs, mask_bool = model(batch_noisy, mask_ratio=config.mask_ratio)
                
                # 計算 Loss
                mask_upsampled = F.interpolate(mask_bool.float(), size=config.crop_size, mode='nearest')
                masked_regions = 1.0 - mask_upsampled
                pixel_loss = F.l1_loss(pred_imgs, batch_clean, reduction='none')
                
                loss_mim = (pixel_loss * masked_regions).sum() / (masked_regions.sum() + 1e-8)
                loss_dae = (pixel_loss * mask_upsampled).sum() / (mask_upsampled.sum() + 1e-8)
                loss = loss_mim + config.dae_weight * loss_dae
            elif config.model_name == "Swin_MAE": # 👈 增加這段：MAE 專屬前向傳播
                loss, pred_imgs, mask_bool = model(batch_noisy, mask_ratio=config.mask_ratio)
                loss = loss.mean()
            elif config.model_name == "ViT_MAE": 
                # 把 batch_noisy 給模型看，但要求它還原出 batch_clean (MA-DAE 任務)
                loss, pred_imgs, mask_bool = model(imgs=batch_noisy, target_imgs=batch_clean, mask_ratio=config.mask_ratio)
                loss = loss.mean()
            elif config.model_name == "STUNet_DAE":
                # 未來如果換成 CNN，就只有單純的 DAE 降噪，沒有 MIM
                # pred_imgs = model(batch_noisy)
                # loss = F.l1_loss(pred_imgs, batch_clean)
                pass
            # ---------------------------------
            
            (loss / config.accumulation_steps).backward()
            
            if ((batch_idx + 1) % config.accumulation_steps == 0) or ((batch_idx + 1) == len(dataloader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                
            # 💡 [Bug 修復]：拿掉乘以 accumulation_steps，還原真實 Loss
            epoch_loss_sum += loss.item()
            
            # 💡 [Bug 修復]：同上，修正 WandB 紀錄
            wandb.log({
                "epoch": epoch + 1,
                "pretrain_loss": loss.item(),
                "learning_rate": optimizer.param_groups[0]['lr']
            })
            
            if (batch_idx + 1) % 10 == 0:
                print(f"   🎯 Batch [{batch_idx+1}/{len(dataloader)}] | {config.model_name} Loss: {loss.item():.4f}")

        avg_loss = epoch_loss_sum / len(dataloader)
        scheduler.step()
        
        print(f"📊 第 {epoch+1} 回合結束 | 平均 Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        os.makedirs("weights", exist_ok=True)
        save_latest = f"pretrain_{config.run_name}_latest.pth"
        latest_path = os.path.join("weights", save_latest)
        torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), latest_path)
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_best = f"pretrain_{config.run_name}_best.pth"
            best_path = os.path.join("weights", save_best)
            torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), best_path)
            print(f"🎉 發現更低的 Loss，已更新最佳權重至 {best_path}")

    print("\n🏆 主預訓練產線全數執行完畢！")
    wandb.finish()