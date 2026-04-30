import os
import json
import argparse
import torch
import yaml  # 💡 新增：用來解析 YAML
import numpy as np
from torch.utils.data import DataLoader

from dataset_seg_fixed import ABUS_MultiFile_Dataset 
from model_swin_encoder import ABUS_3D_SwinEncoder
from model_segmentation import ABUS_Swin_UNETR
from model_vit_segmentation import ABUS_ViT_UNETR
from model_convnext_v2_3d import ConvNeXtV2_3D_Encoder
from model_convnext_unetr import ABUS_ConvNeXt_UNETR

# ==========================================
# 🎯 實驗切換區 (已刪除！)
# 現在由總指揮官 main_kfold.py 透過 YAML 統一派發設定，落實 Single Source of Truth
# ==========================================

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
    parser.add_argument("--config", type=str, required=True, help="YAML 設定檔路徑") # 💡 接收外部 YAML
    args = parser.parse_args()

    # 💡 1. 讀取 YAML 統一設定檔
    with open(args.config, "r") as f:
        yaml_config = yaml.safe_load(f)

    # 💡 從 YAML 動態提取測試所需參數
    MODEL_NAME = yaml_config["model_name"]
    SAVE_TAG = yaml_config["save_tag"]
    CROP_SIZE = tuple(yaml_config["crop_size"])
    IMG_DIR = yaml_config["img_dir"]
    MASK_DIR = yaml_config["mask_dir"]

    # 2. 讀取名單
    with open(yaml_config.get("k_fold_plan", "kfold_plan.json"), "r") as f:
        plans = json.load(f)
    current_plan = next(p for p in plans if p["fold"] == args.fold)
    test_files = current_plan["test"]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 3. 準備測試資料集
    # (目前沿用你的隨機裁切測試。未來若要發 Paper，建議改為真正的 Sliding Window Inference)
    test_dataset = ABUS_MultiFile_Dataset(img_dir=IMG_DIR, mask_dir=MASK_DIR, file_list=test_files, crop_size=CROP_SIZE, pos_ratio=1.0)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

    # 4. 載入對應的模型架構
    print(f"🔍 正在載入測試模型: {MODEL_NAME}")
    if MODEL_NAME == "Swin_UNETR":
        encoder = ABUS_3D_SwinEncoder(img_size=CROP_SIZE)
        segmenter = ABUS_Swin_UNETR(encoder=encoder).to(device)
    elif MODEL_NAME == "ConvNeXt_UNETR":
        encoder = ConvNeXtV2_3D_Encoder(in_chans=1, dims=[96, 192, 384, 768])
        segmenter = ABUS_ConvNeXt_UNETR(encoder=encoder, num_classes=2).to(device)
    elif MODEL_NAME == "ViT_UNETR":
        # 💡 吃 YAML 裡面的 patch_size，防呆預設為 (8,8,8) 以防 OOM
        p_size = tuple(yaml_config.get("patch_size", [8, 8, 8]))
        segmenter = ABUS_ViT_UNETR(img_size=CROP_SIZE, patch_size=p_size).to(device)
    else:
        raise ValueError(f"❌ 不支援的模型架構: {MODEL_NAME}")
    
    # 💡 動態合成權重檔名 (完全跟 train_segmentation.py 的存檔邏輯咬合)
    weight_name = f"abus_3d_{MODEL_NAME.lower()}_best_fold{args.fold}_{SAVE_TAG}.pth"
    weight_path = os.path.join("weights", weight_name)
    
    if os.path.exists(weight_path):
        # 因為我們訓練時儲存的是 module.state_dict()，所以可以直接載入到單卡模型中
        segmenter.load_state_dict(torch.load(weight_path, map_location=device))
        print(f"✅ 成功載入權重: {weight_name}")
    else:
        print(f"⚠️ 找不到權重檔 {weight_path}，請確認訓練有成功產生存檔！")
        exit(1) # 回傳錯誤碼，讓 main_kfold.py 接收並中斷

    segmenter.eval()
    total_dice = 0.0
    
    # 5. 開始期末考
    print(f"⏳ 開始進行 Test Set 評估...")
    with torch.no_grad():
        for batch_imgs, batch_masks in test_loader:
            batch_imgs = batch_imgs.to(device)
            batch_masks = batch_masks.to(device)
            
            outputs = segmenter(batch_imgs)
            
            # 💡 處理 Deep Supervision：測試時我們只要第一個最精確的主預測輸出
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs
                
            dice_score = calculate_dice(logits, batch_masks)
            total_dice += dice_score
            
    mean_dice = total_dice / len(test_loader)
    
    # 💡 這一行是給 main_kfold.py 抓分數用的，格式絕對不能變
    print(f"FOLD_TEST_DICE: {mean_dice:.4f}")