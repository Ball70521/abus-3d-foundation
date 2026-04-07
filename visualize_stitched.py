import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3"

import torch
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
import json
from tqdm import tqdm

# 💡 新增 3D 網格生成需要的套件
import plotly.graph_objects as go
from skimage.measure import marching_cubes
from scipy import ndimage  # 💡 確保引入 scipy.ndimage 進行形態學運算

# 💡 修正 1：換成我們最新練出 0.5088 佳績的 Swin 架構！
from model_swin_encoder import ABUS_3D_SwinEncoder
from model_segmentation import ABUS_Swin_UNETR

# --- 設定區 ---
# 💡 直接對齊你原本訓練用的資料夾！
IMG_DIR = "../ABUSdata/datasets/finetune_fix/train_images"
MASK_DIR = "../ABUSdata/datasets/finetune_fix/train_masks"

# 💡 挑選一個你想看的病人檔名 (例如 case_001.npy)
PATIENT_ID = "case_001.npy" 
# 💡 載入你練好的最佳模型 (用 fold5 考出來的那個)
MODEL_WEIGHTS = os.path.join("weights", "abus_3d_swinunetr_best_fold1_vqvae_solid_attn.pth")

PATCH_SIZE = (64, 64, 64)
STRIDE = (32, 32, 32)
DISPLAY_CROP_SIZE = 256 # 視覺化時裁切的大正方形大小

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

THREADHOLD = 0.5
from scipy import ndimage
import numpy as np

# ==========================================
# 💡 純淨版過濾器：只清垃圾，不改形狀
# ==========================================
def clean_eggshells(pred_mask, shell_threshold=150):
    """
    純粹清除游離的微小假陽性碎殼，保留模型預測出的原始邊緣結構（漢堡麵包）。
    """
    print(f"   🧹 啟動純淨版吸塵器：清除體積小於 {shell_threshold} 的微小雜訊殼...")
    
    labeled_shells, num_shells = ndimage.label(pred_mask)
    final_clean_mask = np.zeros_like(pred_mask)
    
    if num_shells > 0:
        shell_sizes = np.bincount(labeled_shells.ravel())
        shell_sizes[0] = 0 # 忽略背景
        
        # 只保留大於門檻的主體邊界
        valid_shell_labels = np.where(shell_sizes >= shell_threshold)[0]
        final_clean_mask = np.isin(labeled_shells, valid_shell_labels).astype(np.uint8)
        
        print(f"      ✨ 清理完成！保留了 {len(valid_shell_labels)} 個主要邊界結構，移除了 {num_shells - len(valid_shell_labels)} 個微小碎屑。")
        
    return final_clean_mask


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
                    
                    # 3. 推論並轉機率 (Sigmoid 或 Softmax，取決於你的輸出層)
                    logits = model(img_tensor)
                    # 假設你最後是 2 個 class (背景=0, 腫瘤邊界=1)
                    prob_patch = torch.softmax(logits, dim=1)[:, 1, ...].squeeze(0).cpu().numpy()
                    
                    # 4. 累積加權
                    prob_map[start_d:start_d+patch_size[0], start_h:start_h+patch_size[1], start_w:start_w+patch_size[2]] += prob_patch
                    cnt_map[start_d:start_d+patch_size[0], start_h:start_h+patch_size[1], start_w:start_w+patch_size[2]] += 1
                    
                    pbar.update(1)
    pbar.close()
    
    # 機率平均
    prob_map = prob_map / (cnt_map + 1e-8)
    return prob_map

def generate_3d_html(mask_gt, mask_pred, save_path="tumor_3d_view.html"):
    print("🕸️ 正在萃取 3D 腫瘤表面網格 (Marching Cubes)...")
    fig = go.Figure()

    # 繪製 Ground Truth (醫生標註：藍色，半透明)
    if np.any(mask_gt):
        try:
            verts, faces, _, _ = marching_cubes(mask_gt, level=0.5)
            fig.add_trace(go.Mesh3d(x=verts[:,0], y=verts[:,1], z=verts[:,2],
                                    i=faces[:,0], j=faces[:,1], k=faces[:,2],
                                    color='blue', opacity=0.2, name='Ground Truth (Solid)'))
        except ValueError:
            pass 

    # 繪製 Prediction (模型預測：紅色，較不透明)
    if np.any(mask_pred):
        try:
            verts, faces, _, _ = marching_cubes(mask_pred, level=0.5)
            fig.add_trace(go.Mesh3d(x=verts[:,0], y=verts[:,1], z=verts[:,2],
                                    i=faces[:,0], j=faces[:,1], k=faces[:,2],
                                    color='red', opacity=0.7, name='Prediction (Filled)'))
        except ValueError:
            pass

    fig.update_layout(
        scene=dict(
            xaxis_title='Depth (Z)',
            yaxis_title='Height (Y)',
            zaxis_title='Width (X)',
            aspectmode='data' 
        ),
        title="3D ABUS Tumor Mask (Blue: GT Solid, Red: Pred Filled)",
        margin=dict(l=0, r=0, b=0, t=40)
    )
    fig.write_html(save_path)
    print(f"🎉 3D 互動式視覺化已儲存至 {save_path}")


# ==========================================
# 主程式
# ==========================================
if __name__ == "__main__":
    print("🚀 初始化 3D ABUS 邊緣煉金術視覺化...")
    
    # 1. 載入基本模型
    encoder = ABUS_3D_SwinEncoder(img_size=(64, 64, 64))
    model = ABUS_Swin_UNETR(encoder=encoder).to(DEVICE)
        
    # 2. 💡 修正點：先讀取權重！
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
    
    # 取得原始空心蛋殼預測
    raw_pred_slice = (prob_slice > THREADHOLD).astype(np.uint8)

    # 6. 繪圖 (三個圖得比較，大尺寸版)
    plt.figure(figsize=(18, 6))
    
    # 圖1: 原始超音波影像 (大區域)
    plt.subplot(1, 3, 1)
    plt.title(f"Ultrasound Image ({PATIENT_ID})")
    plt.imshow(img_slice, cmap='gray')
    plt.axis('off')

    # 圖2: 醫生的 Ground Truth
    plt.subplot(1, 3, 2)
    plt.title("Ground Truth (Solid)")
    plt.imshow(img_slice, cmap='gray')
    plt.imshow(np.ma.masked_where(gt_slice == 0, gt_slice), cmap='Reds', alpha=0.5, vmin=0, vmax=1)
    plt.axis('off')

    # 圖3: 模型拼接後 (尚未經過 3D 後處理的原始 2D 切片)
    plt.subplot(1, 3, 3)
    plt.title(f"Raw Stitched Prediction (Eggshell Edge)")
    plt.imshow(img_slice, cmap='gray')
    plt.imshow(np.ma.masked_where(raw_pred_slice == 0, raw_pred_slice), cmap='Greens', alpha=0.5, vmin=0, vmax=1)
    plt.axis('off')

    plt.tight_layout()
    save_file = f"inference_stitched_{PATIENT_ID}.png"
    plt.savefig(save_file, dpi=300, bbox_inches='tight')
    print(f"🎉 2D 視覺化拼接完成！大區域比較圖已儲存至 {save_file}")

    print("🚀 準備生成 3D 立體模型 (含煉金術後處理)...")
    # 取得大裁切區域的 Ground Truth 和 預測機率圖
    gt_3d_crop = full_mask[:, start_h:start_h+DISPLAY_CROP_SIZE, start_w:start_w+DISPLAY_CROP_SIZE]
    prob_3d_crop = full_prob_map[:, start_h:start_h+DISPLAY_CROP_SIZE, start_w:start_w+DISPLAY_CROP_SIZE]
    
    # 二值化取得空心蛋殼預測
    raw_pred_3d_crop = (prob_3d_crop > THREADHOLD).astype(np.uint8)

    # ==========================================
    # === 💡 呼叫蛋殼加工廠 ===
    # ==========================================
    # 這裡的 min_size 可以視情況調整 (例如 500 或 1000)
    clean_pred_3d_crop = clean_eggshells(raw_pred_3d_crop, shell_threshold=600)
    # ==========================================
    
    # 💡 順便幫你算一個實體 Dice 分數印出來看！
    intersection = np.sum(clean_pred_3d_crop * gt_3d_crop)
    union = np.sum(clean_pred_3d_crop) + np.sum(gt_3d_crop)
    if union > 0:
        actual_dice = (2.0 * intersection) / union
        print(f"🏆 經過蛋殼灌漿後的真實 Volume Dice Score: {actual_dice:.4f}")
    else:
        print("⚠️ 此區域沒有預測結果與 GT。")

    # 匯出 HTML (將藍色 GT 與 紅色灌滿的預測 畫在一起)
    html_save_path = f"3d_mask_{PATIENT_ID.replace('.npy', '')}_filled.html"
    generate_3d_html(gt_3d_crop, clean_pred_3d_crop, save_path=html_save_path)
    
    print("✅ 產線結束！趕快打開 HTML 看看紅色實心球有沒有完美包覆藍色腫瘤！")