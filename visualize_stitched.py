import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3"

import torch
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
import json
from tqdm import tqdm

# 載入模型架構
from model_encoder import ABUS_3D_Encoder
from model_segmentation import ABUS_3D_Segmenter

# --- 設定區 ---
# 💡 直接對齊你原本訓練用的資料夾！
IMG_DIR = "../ABUSdata/datasets/finetune_public_fixed/train_images"
MASK_DIR = "../ABUSdata/datasets/finetune_public_fixed/train_masks"

# 💡 挑選一個你想看的病人檔名 (例如 case_001.npy)
PATIENT_ID = "case_001.npy" 
# 💡 載入你練好的最佳模型 (用 fold5 考出來的那個)
MODEL_WEIGHTS = os.path.join("weights", "abus_3d_segmenter_best_fold5.pth")

PATCH_SIZE = (32, 128, 128)
# 💡 重疊度，設為 Patch 的 1/2，接縫處才滑順
STRIDE = (16, 64, 64) 
DISPLAY_CROP_SIZE = 256 # 視覺化時裁切的大正方形大小
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 1% - 99.9% 正規化 (與訓練時完全一致)
def normalize_image(img):
    img = img.astype(np.float32)
    p_low, p_high = np.percentile(img, [0.1, 99.9])
    if p_high - p_low == 0: return img / (np.max(img) + 1e-8)
    img = np.clip(img, p_low, p_high)
    img = (img - p_low) / (p_high - p_low)
    return img

def load_data(patient_filename):
    print(f"📂 正在讀取病人 {patient_filename} 的 Numpy 資料...")
    img_path = os.path.join(IMG_DIR, patient_filename)
    mask_path = os.path.join(MASK_DIR, patient_filename)
    
    if not os.path.exists(img_path) or not os.path.exists(mask_path):
        raise FileNotFoundError(f"找不到檔案！請檢查路徑：{img_path}")
        
    img = np.load(img_path)
    mask = np.load(mask_path)
    
    return img, mask

# ... (後面的 sliding_window_inference 和 __main__ 完全不用動！) ...

def sliding_window_inference(model, img, patch_size, stride):
    print("🧠 正在啟動滑動視窗推論 (這需要幾分鐘)...")
    d, h, w = img.shape
    
    # 建立空的累積機率圖與計數圖
    prob_map = np.zeros_like(img, dtype=np.float32)
    cnt_map = np.zeros_like(img, dtype=np.float32)
    
    # 計算滑動步數
    steps_d = int(np.ceil((d - patch_size[0]) / stride[0])) + 1
    steps_h = int(np.ceil((h - patch_size[1]) / stride[1])) + 1
    steps_w = int(np.ceil((w - patch_size[2]) / stride[2])) + 1
    
    total_steps = steps_d * steps_h * steps_w
    pbar = tqdm(total=total_steps, desc="Inferencing")
    
    model.eval()
    with torch.no_grad():
        for sd in range(steps_d):
            start_d = min(sd * stride[0], d - patch_size[0])
            for sh in range(steps_h):
                start_h = min(sh * stride[1], h - patch_size[1])
                for sw in range(steps_w):
                    start_w = min(sw * stride[2], w - patch_size[2])
                    
                    # 1. 裁切小 Patch
                    img_patch = img[start_d:start_d+patch_size[0], start_h:start_h+patch_size[1], start_w:start_w+patch_size[2]]
                    
                    # 2. 💡 重要：正規化
                    img_patch = normalize_image(img_patch)
                    img_tensor = torch.from_numpy(img_patch).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
                    
                    # 3. 推論並轉機率 (Sigmoid)
                    logits = model(img_tensor)
                    prob_patch = torch.softmax(logits, dim=1)[:, 1, ...].squeeze(0).cpu().numpy()
                    
                    # 4. 累積加權
                    prob_map[start_d:start_d+patch_size[0], start_h:start_h+patch_size[1], start_w:start_w+patch_size[2]] += prob_patch
                    cnt_map[start_d:start_d+patch_size[0], start_h:start_h+patch_size[1], start_w:start_w+patch_size[2]] += 1
                    
                    pbar.update(1)
    pbar.close()
    
    # 機率平均
    prob_map = prob_map / (cnt_map + 1e-8)
    return prob_map

# ==========================================
# 主程式
# ==========================================
if __name__ == "__main__":
    print("🚀 初始化 3D ABUS 拼接推論視覺化...")
    
    # 1. 載入基本模型
    encoder = ABUS_3D_Encoder(img_size=(32, 128, 128), patch_size=(2, 16, 16))
    model = ABUS_3D_Segmenter(encoder=encoder, patch_size=(2, 16, 16)).to(DEVICE)
        
    # 2. 💡 修正點：先讀取權重！(在套用 DataParallel 之前)
    if os.path.exists(MODEL_WEIGHTS):
        state_dict = torch.load(MODEL_WEIGHTS, map_location=DEVICE)
        
        # 💡 通用安全機制：萬一存檔裡有 'module.'，全部幫它脫掉
        clean_state_dict = {}
        for k, v in state_dict.items():
            clean_key = k.replace('module.', '')
            clean_state_dict[clean_key] = v
            
        # 載入乾淨的權重
        model.load_state_dict(clean_state_dict)
        print("✅ 模型權重載入成功！")
    else:
        raise FileNotFoundError(f"找不到模型權重 {MODEL_WEIGHTS}")

    # 3. 💡 載入完畢後，如果還有多張卡，才把它包裝起來
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    # 2. 讀取病人資料 (整張大圖)
    full_img, full_mask = load_data(PATIENT_ID)
    print(f"📦 完整影像尺寸: {full_img.shape}")
    
    # 3. 執行滑動視窗推論 (拼接 Patch)
    full_prob_map = sliding_window_inference(model, full_img, PATCH_SIZE, STRIDE)
    
    # 4. 找到腫瘤最大的切片，進行視覺化裁切
    # 找出 mask 前景區域 (腫瘤)
    fg_indices = np.where(full_mask > 0)
    if len(fg_indices[0]) == 0:
        print("⚠️ 此病人 Mask 沒有前景 (健康)，將取影像中心切片。")
        mid_d, mid_h, mid_w = full_img.shape[0]//2, full_img.shape[1]//2, full_img.shape[2]//2
    else:
        # 計算腫瘤幾何中心
        mid_d = int(np.mean(fg_indices[0]))
        mid_h = int(np.mean(fg_indices[1]))
        mid_w = int(np.mean(fg_indices[2]))
    
    print(f"🎯 鎖定腫瘤中心切片 (軸向): Depth={mid_d}, Center_H={mid_h}, Center_W={mid_w}")
    
    # 5. 💡 裁切「大正方形」視覺化區域 (中心對準腫瘤，尺寸大於 Patch)
    half_crop = DISPLAY_CROP_SIZE // 2
    # 確保不超出邊界
    start_h = max(0, min(mid_h - half_crop, full_img.shape[1] - DISPLAY_CROP_SIZE))
    start_w = max(0, min(mid_w - half_crop, full_img.shape[2] - DISPLAY_CROP_SIZE))
    
    # 擷取大區域切片
    img_slice = full_img[mid_d, start_h:start_h+DISPLAY_CROP_SIZE, start_w:start_w+DISPLAY_CROP_SIZE]
    gt_slice = full_mask[mid_d, start_h:start_h+DISPLAY_CROP_SIZE, start_w:start_w+DISPLAY_CROP_SIZE]
    prob_slice = full_prob_map[mid_d, start_h:start_h+DISPLAY_CROP_SIZE, start_w:start_w+DISPLAY_CROP_SIZE]
    pred_slice = (prob_slice > 0.5).astype(np.uint8) # 門檻 0.5

    # 6. 繪圖 (三個圖得比較，大尺寸版)
    plt.figure(figsize=(18, 6))
    
    # 圖1: 原始超音波影像 (大區域)
    plt.subplot(1, 3, 1)
    plt.title(f"Ultrasound Image ({PATIENT_ID})")
    plt.imshow(img_slice, cmap='gray')
    plt.axis('off')

    # 圖2: 醫生的 Ground Truth
    plt.subplot(1, 3, 2)
    plt.title("Ground Truth (Doctor)")
    plt.imshow(img_slice, cmap='gray')
    plt.imshow(np.ma.masked_where(gt_slice == 0, gt_slice), cmap='Reds', alpha=0.5, vmin=0, vmax=1)
    plt.axis('off')

    # 圖3: 模型拼接後的預測結果 (門檻 0.5)
    plt.subplot(1, 3, 3)
    # 我們這裡展示 Pred，不展示 Heatmap，因為我們要看拼接出的邊緣是否滑順
    plt.title("Stitched Prediction (Threshold=0.5)")
    plt.imshow(img_slice, cmap='gray')
    plt.imshow(np.ma.masked_where(pred_slice == 0, pred_slice), cmap='Greens', alpha=0.5, vmin=0, vmax=1)
    plt.axis('off')

    plt.tight_layout()
    save_file = f"inference_stitched_{PATIENT_ID}.png"
    plt.savefig(save_file, dpi=300, bbox_inches='tight')
    print(f"🎉 視覺化拼接完成！大區域比較圖已儲存至 {save_file}")