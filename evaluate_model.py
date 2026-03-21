import os
import json
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from dataset_seg_fixed import ABUS_MultiFile_Dataset # 確保引入你的 Dataset
from model_encoder import ABUS_3D_Encoder
from model_segmentation import ABUS_3D_Segmenter

# 沿用我們訓練時寫的 Dice 分數計算公式
def calculate_dice(preds, targets):
    probs = torch.softmax(preds, dim=1)[:, 1, ...]
    targets_fg = (targets > 0).float()
    
    # 這裡的預測門檻設為 0.5 (期末考標準)
    preds_binary = (probs > 0.5).float()
    
    intersection = (preds_binary * targets_fg).sum(dim=[1, 2, 3])
    union = preds_binary.sum(dim=[1, 2, 3]) + targets_fg.sum(dim=[1, 2, 3])
    
    smooth = 1e-5
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.mean().item()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True, help="目前是第幾個 Fold")
    args = parser.parse_args()

    # 1. 讀取名單
    with open("kfold_plan.json", "r") as f:
        plans = json.load(f)
    current_plan = next(p for p in plans if p["fold"] == args.fold)
    test_files = current_plan["test"]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 2. 準備測試資料集
    IMG_DIR = "../ABUSdata/datasets/finetune_public_fixed/train_images"
    MASK_DIR = "../ABUSdata/datasets/finetune_public_fixed/train_masks"
    
    # 💡 這裡我們需要 Dataset 支援傳入檔案名單 (待會在下一步修改)
    test_dataset = ABUS_MultiFile_Dataset(img_dir=IMG_DIR, mask_dir=MASK_DIR, file_list=test_files, crop_size=(32, 128, 128), pos_ratio=1.0)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

    # 3. 載入模型 (針對這個 Fold 訓練出的最佳大腦)
    encoder = ABUS_3D_Encoder()
    segmenter = ABUS_3D_Segmenter(encoder=encoder).to(device)
    
    weight_path = os.path.join("weights", f"abus_3d_segmenter_best_fold{args.fold}.pth")
    if os.path.exists(weight_path):
        segmenter.load_state_dict(torch.load(weight_path, map_location=device))
    else:
        print(f"⚠️ 找不到權重檔 {weight_path}")
        exit()

    segmenter.eval()
    total_dice = 0.0
    
    # 4. 開始期末考
    with torch.no_grad():
        for batch_imgs, batch_masks in test_loader:
            batch_imgs = batch_imgs.to(device)
            batch_masks = batch_masks.to(device)
            
            logits = segmenter(batch_imgs)
            dice_score = calculate_dice(logits, batch_masks)
            total_dice += dice_score
            
    mean_dice = total_dice / len(test_loader)
    
    # 💡 這一行是給 main_kfold.py 抓分數用的，格式不能變
    print(f"FOLD_TEST_DICE: {mean_dice:.4f}")