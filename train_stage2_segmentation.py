import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3" 
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import wandb
import glob
import random

# 💡 載入包含 Encoder 與 Decoder 的完整 Swin-UNETR 架構 (64 視野)
from model_swin_encoder import ABUS_3D_SwinEncoder
from model_segmentation import ABUS_Swin_UNETR

# 💡 Stage 2 必須喚醒最嚴厲的監工，因為我們現在要精雕細琢
from loss_functions import TverskyFocal_Loss 

# ==========================================
# 📦 Stage 2 專屬資料集：讀取已裁切好的 64^3 彈藥庫
# ==========================================
class ABUS_Stage2_Dataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.file_list = sorted(glob.glob(os.path.join(img_dir, '*.npy')))
        print(f"📦 Stage 2 精雕資料集載入完成，共 {len(self.file_list)} 個案例。")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        file_name = os.path.basename(file_path)
        mask_path = os.path.join(self.mask_dir, file_name)
        
        # 讀取已經被 Stage 1 切好的 64x64x64 肉塊
        img = np.load(file_path)
        mask = np.load(mask_path)
        
        # 💡 資料擴增 (Data Augmentation)：因為視野固定了，我們加入翻轉來增加多樣性
        if random.random() > 0.5:
            img = np.flip(img, axis=0) # D 軸翻轉
            mask = np.flip(mask, axis=0)
        if random.random() > 0.5:
            img = np.flip(img, axis=1) # H 軸翻轉
            mask = np.flip(mask, axis=1)

        # 轉 Tensor 並正規化
        # 注意：這裡的 mask 是最原始的 0/1 精細邊界，不是 Bounding Box！
        img_tensor = torch.from_numpy(img.copy()).float().unsqueeze(0) / 255.0
        mask_tensor = torch.from_numpy(mask.copy()).float().unsqueeze(0)

        return img_tensor, mask_tensor

# ==========================================
# 🚀 主訓練迴圈
# ==========================================
if __name__ == "__main__":
    print("🌟 啟動 Stage 2 究極精雕網路: 64^3 腫瘤邊界分割產線...")

    wandb.init(
        project="ABUS_3D_Segmentation",
        name="Stage2_Segmentation_DAE_64",
        config={
            "learning_rate": 2e-4, 
            "weight_decay": 1e-4,
            "epochs": 300,          # 精雕任務需要比較長的收斂時間
            "crop_size": (64, 64, 64),
            "batch_size": 8,        # 64 視野比較省 VRAM，Batch 設 8 沒問題
            "accumulation_steps": 2,
            "run_name": "Stage2_Segmentation"
        }
    )
    config = wandb.config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 💡 指向 prepare_stage2_data.py 產生的「新資料夾」
    IMG_DIR = "../ABUSdata/datasets/stage2_train_64/images" 
    MASK_DIR = "../ABUSdata/datasets/stage2_train_64/masks"
    
    dataset = ABUS_Stage2_Dataset(img_dir=IMG_DIR, mask_dir=MASK_DIR)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    # 載入完整的 Swin-UNETR 架構 (64 視野)
    encoder = ABUS_3D_SwinEncoder(img_size=config.crop_size)
    model = ABUS_Swin_UNETR(encoder=encoder, num_classes=1).to(device)
    
    # 💡 [關鍵]：載入我們最強的 DAE + SimMIM 64 預訓練大腦！
    PRETRAINED_PATH = "weights/swin_simmim_DAE_SimMIM_Pretrain_best.pth"
    if os.path.exists(PRETRAINED_PATH):
        print(f"🧠 載入 64 DAE 預訓練上帝之腦: {PRETRAINED_PATH}")
        checkpoint = torch.load(PRETRAINED_PATH, map_location='cpu')
        encoder_weights = {k: v for k, v in checkpoint.items() if k.startswith('encoder')}
        model.load_state_dict(encoder_weights, strict=False)
        print("✅ DAE Encoder 權重載入成功！")
    else:
        print("⚠️ 找不到 DAE 預訓練權重，請確認檔名！")

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    
    # 💡 Stage 2 重啟嚴厲監工：Alpha=0.8，嚴懲假陽性 (False Positives)
    criterion = TverskyFocal_Loss(alpha=0.8, beta=0.2, gamma=2.0)

    best_loss = float('inf')
    
    for epoch in range(config.epochs):
        model.train()
        epoch_loss_sum = 0.0
        optimizer.zero_grad()
        
        for batch_idx, (batch_imgs, batch_masks) in enumerate(dataloader):
            batch_imgs = batch_imgs.to(device)
            batch_masks = batch_masks.to(device)
            
            logits, _, _ = model(batch_imgs) 
            loss = criterion(logits, batch_masks)
            
            (loss / config.accumulation_steps).backward()
            
            if ((batch_idx + 1) % config.accumulation_steps == 0) or ((batch_idx + 1) == len(dataloader)):
                optimizer.step()
                optimizer.zero_grad()
                
            epoch_loss_sum += loss.item() * config.accumulation_steps
            
            wandb.log({"stage2_loss": loss.item() * config.accumulation_steps})

        avg_loss = epoch_loss_sum / len(dataloader)
        print(f"📊 第 {epoch+1} 回合 | 平均 Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            os.makedirs("weights", exist_ok=True)
            torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), f"weights/stage2_64_best.pth")
            print(f"🎉 儲存最佳 Stage 2 精雕權重！")

    wandb.finish()