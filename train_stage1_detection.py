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

# 💡 載入包含 Encoder 與 Decoder 的完整 Swin-UNETR 架構
# 注意：這裡我們載入的是用來做 Segmentation 的模型，因為我們需要它輸出座標圖 (Mask)
from model_swin_encoder import ABUS_3D_SwinEncoder
from model_segmentation import ABUS_Swin_UNETR
from monai.losses import DiceCELoss

# ==========================================
# 📦 Stage 1 專屬資料集：3D Bounding Box 產生器
# ==========================================
class ABUS_Stage1_Dataset(Dataset):
    def __init__(self, img_dir, mask_dir, crop_size=(128, 128, 128)):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.crop_size = crop_size
        self.file_list = sorted(glob.glob(os.path.join(img_dir, '*.npy')))
        print(f"📦 Stage 1 定位資料集載入完成，共 {len(self.file_list)} 個案例。")

    def __len__(self):
        return len(self.file_list)

    # 💡 核心魔法：將 0/1 精細 Mask 轉變成 3D Bounding Box
    # 💡 核心魔法：將 0/1 精細 Mask 轉變成「膨脹過的」3D Bounding Box
    def get_bounding_box_mask(self, mask_array, margin=15): 
        # 尋找所有值大於 0 的座標 (腫瘤的位置)
        coords = np.argwhere(mask_array > 0)
        
        # 如果這張圖剛好沒有切到腫瘤 (背景圖)，就直接回傳全黑的 Mask
        if len(coords) == 0:
            return np.zeros_like(mask_array)
            
        # 找出腫瘤在 D, H, W 三個維度的最小值與最大值 
        d_min, h_min, w_min = coords.min(axis=0)
        d_max, h_max, w_max = coords.max(axis=0)
        
        # 🌟 [GT 擴張戰術] 往外圍擴充 margin 個像素，並用 max/min 確保不超出整張圖的邊界
        d_shape, h_shape, w_shape = mask_array.shape
        d_min = max(0, d_min - margin)
        h_min = max(0, h_min - margin)
        w_min = max(0, w_min - margin)
        
        d_max = min(d_shape - 1, d_max + margin)
        h_max = min(h_shape - 1, h_max + margin)
        w_max = min(w_shape - 1, w_max + margin)
        
        # 產生一張全新的全黑 Mask，並把膨脹後的方塊塗成 1
        bbox_mask = np.zeros_like(mask_array)
        bbox_mask[d_min:d_max+1, h_min:h_max+1, w_min:w_max+1] = 1
        
        return bbox_mask

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        file_name = os.path.basename(file_path)
        mask_path = os.path.join(self.mask_dir, file_name)
        
        img = np.load(file_path, mmap_mode='r')
        mask = np.load(mask_path, mmap_mode='r')

        # 💡 [核心修復 1]：在整張圖的狀態下，就先算出完美的 3D Bounding Box！
        bbox_mask_full = self.get_bounding_box_mask(mask)
        
        d, h, w = img.shape
        cd, ch, cw = self.crop_size

        # --- Padding 邏輯不變 (但 mask_pad 要改成對 bbox 進行 padding) ---
        pad_d = max(0, cd - d)
        pad_h = max(0, ch - h)
        pad_w = max(0, cw - w)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            img = np.pad(img, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            # 注意這裡換成了 bbox_mask_full
            bbox_mask_full = np.pad(bbox_mask_full, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0) 
            d, h, w = img.shape

        # --- 尋找腫瘤座標邏輯不變 (一樣用 bbox_mask_full 去找) ---
        coords = np.argwhere(bbox_mask_full > 0)
        
        if len(coords) > 0 and np.random.random() < 0.7:
            # 🎯 70% 機率：強制命中模式 (Positive Crop)
            center = coords[np.random.randint(0, len(coords))]
            start_d = max(0, min(d - cd, center[0] - np.random.randint(0, cd)))
            start_h = max(0, min(h - ch, center[1] - np.random.randint(0, ch)))
            start_w = max(0, min(w - cw, center[2] - np.random.randint(0, cw)))
        else:
            # 🎲 30% 機率：純隨機盲抓 (Negative Crop)
            # 如果剛好抓到沒有腫瘤的地方，標籤就會是全黑 (全 0)
            # 這能教導模型：遇到乾淨的背景，請勇敢地輸出全黑，DiceLoss 不會扣你分！
            start_d = np.random.randint(0, max(1, d - cd + 1))
            start_h = np.random.randint(0, max(1, h - ch + 1))
            start_w = np.random.randint(0, max(1, w - cw + 1))

        # 💡 [核心修復 2]：裁切時，直接從已經畫好的 Bounding Box 全圖切下來
        img_crop = img[start_d:start_d+cd, start_h:start_h+ch, start_w:start_w+cw]
        bbox_mask_crop = bbox_mask_full[start_d:start_d+cd, start_h:start_h+ch, start_w:start_w+cw]

        img_tensor = torch.from_numpy(img_crop.copy()).float().unsqueeze(0) / 255.0
        mask_tensor = torch.from_numpy(bbox_mask_crop.copy()).float().unsqueeze(0)

        return img_tensor, mask_tensor

# ==========================================
# 🚀 主訓練迴圈
# ==========================================
if __name__ == "__main__":
    print("🌟 啟動 Stage 1 導航網路: 128^3 Bounding Box 定位產線...")

    wandb.init(
        project="ABUS_Foundation_Model",
        name="Stage1_Detection_128",
        config={
            "learning_rate": 1e-4, 
            "weight_decay": 1e-4,
            "epochs": 200,          # Stage 1 任務較簡單，通常不用跑太久
            "crop_size": (128, 128, 128),
            "batch_size": 4,        
            "accumulation_steps": 4,
            "run_name": "Stage1_Detection"
        }
    )
    config = wandb.config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 💡 請填入你原始圖與 Mask 的路徑
    IMG_DIR = "../ABUSdata/datasets/finetune_fix/train_images" 
    MASK_DIR = "../ABUSdata/datasets/finetune_fix/train_masks"
    
    dataset = ABUS_Stage1_Dataset(img_dir=IMG_DIR, mask_dir=MASK_DIR, crop_size=config.crop_size)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    # 載入完整的 Swin-UNETR 架構 (注意 out_channels 設為 1，預測一種類別)
    encoder = ABUS_3D_SwinEncoder(img_size=config.crop_size)
    model = ABUS_Swin_UNETR(encoder=encoder, num_classes=1).to(device)
    
    # 💡 [關鍵]：將大腦權重載入我們剛剛正在背景跑的 128 純 SimMIM 預訓練權重
    PRETRAINED_PATH = "weights/swin_simmim_DAE_SimMIM_Pretrain_128_best.pth"
    if os.path.exists(PRETRAINED_PATH):
        print(f"🧠 載入 128 預訓練上帝之腦: {PRETRAINED_PATH}")
        checkpoint = torch.load(PRETRAINED_PATH, map_location='cpu')
        
        # 過濾掉 Encoder 以外的權重 (因為我們現在接的是 UNETR 的 Decoder)
        encoder_weights = {}
        for k, v in checkpoint.items():
            if k.startswith('encoder.'): # 已經有前綴，直接用
                encoder_weights[k] = v
            elif not k.startswith('decoder') and not k.startswith('out'): # 如果是純 encoder 權重但沒前綴
                encoder_weights[f'encoder.{k}'] = v
                
        # 載入並印出結果，確保沒有默默漏掉
        missing, unexpected = model.load_state_dict(encoder_weights, strict=False)
        print(f"✅ Encoder 權重載入完畢！(遺漏層數: {len(missing)}，多餘層數: {len(unexpected)})")
    else:
        print("⚠️ 找不到 128 預訓練權重，將從頭訓練 (From Scratch)！建議等預訓練跑完再來。")

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    
    criterion = DiceCELoss(sigmoid=True, squared_pred=True, lambda_dice=1.0, lambda_ce=1.0)
    best_loss = float('inf')
    
    for epoch in range(config.epochs):
        model.train()
        epoch_loss_sum = 0.0
        optimizer.zero_grad()
        
        for batch_idx, (batch_imgs, batch_masks) in enumerate(dataloader):
            batch_imgs = batch_imgs.to(device)
            batch_masks = batch_masks.to(device)
            
            # 前向傳播 (輸出 Logits)
            logits, _, _ = model(batch_imgs) 
            
            # 算 Loss
            loss = criterion(logits, batch_masks)
            
            (loss / config.accumulation_steps).backward()
            
            if ((batch_idx + 1) % config.accumulation_steps == 0) or ((batch_idx + 1) == len(dataloader)):
                optimizer.step()
                optimizer.zero_grad()
                
            epoch_loss_sum += loss.item()
            wandb.log({"stage1_loss": loss.item()})

        avg_loss = epoch_loss_sum / len(dataloader)
        print(f"📊 第 {epoch+1} 回合 | 平均 Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            os.makedirs("weights", exist_ok=True)
            torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), f"weights/stage1_128_best.pth")
            print(f"🎉 儲存最佳 Stage 1 導航權重！")

    wandb.finish()