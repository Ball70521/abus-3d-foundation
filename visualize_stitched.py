import os
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import ndimage
from skimage.measure import marching_cubes
import plotly.graph_objects as go

from model_swin_encoder import ABUS_3D_SwinEncoder
from model_segmentation import ABUS_Swin_UNETR
from model_vit_segmentation import ABUS_ViT_UNETR

from train_classification import ABUS_3D_SwinClassifier
from cascade_filter import filter_false_positives_with_classifier

# ==========================================
# ⚙️ 全局配置區
# ==========================================
OS_GPU = "2, 3"
os.environ["CUDA_VISIBLE_DEVICES"] = OS_GPU

CONFIG = {
    "patient_id": "case_001.npy",
    "model_type": "Swin_UNETR",  # 或 "ViT_UNETR"
    "weights_path": "weights/abus_3d_swin_unetr_best_fold1_Swin_LeJEPA_64_Finetune.pth",
    "cls_weights_path": "weights/abus_3d_cls_best_fold1_Cls_Swin_LeJEPA_LinearProbing.pth",
    "img_dir": "../ABUSdata/datasets/finetune_fix/train_images",
    "mask_dir": "../ABUSdata/datasets/finetune_fix/train_masks",
    "patch_size": (64, 64, 64),
    "stride": (32, 32, 32),
    "threshold": 0.5,
    "shell_threshold": 200,
    "display_crop_size": 256,
    "device": torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
}

# ==========================================
# 🛠️ 輔助工具函數
# ==========================================

def normalize_image(img):
    """ 1% - 99.9% 百分位正規化，確保推論分佈與訓練一致 """
    img = img.astype(np.float32)
    p_low, p_high = np.percentile(img, [0.1, 99.9])
    if p_high - p_low == 0: return img / (np.max(img) + 1e-8)
    img = np.clip(img, p_low, p_high)
    return (img - p_low) / (p_high - p_low)

def build_safe_model(model_name, patch_size, weights_path, device):
    """ 醫療級安全載入：精準對齊 LeJEPA Encoder 權重 """
    print(f"🏭 啟動分割兵工廠，組裝 {model_name}...")
    
    if model_name == "Swin_UNETR":
        encoder = ABUS_3D_SwinEncoder(img_size=patch_size)
        model = ABUS_Swin_UNETR(encoder=encoder)
    else:
        model = ABUS_ViT_UNETR(img_size=patch_size, patch_size=(4, 4, 4))

    if os.path.exists(weights_path):
        checkpoint = torch.load(weights_path, map_location='cpu')
        # 自動處理 DataParallel 的 module. 字首
        clean_state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
        model.load_state_dict(clean_state_dict, strict=True)
        print(f"✅ 成功載入微調權重: {weights_path}")
    else:
        raise FileNotFoundError(f"❌ 找不到權重檔: {weights_path}")
    
    return model.to(device).eval()

def build_classifier_model(weights_path, device):
    """ 💡 [新增] 啟動海關審查署，組裝分類大腦 """
    print("🕵️ 啟動海關審查署，組裝分類大腦...")
    model = ABUS_3D_SwinClassifier(img_size=(64, 64, 64))
    
    if os.path.exists(weights_path):
        checkpoint = torch.load(weights_path, map_location='cpu')
        # 自動處理 DataParallel 的 module. 字首
        clean_state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
        model.load_state_dict(clean_state_dict, strict=True)
        print(f"✅ 成功載入分類權重: {weights_path}")
    else:
        raise FileNotFoundError(f"❌ 找不到分類權重檔: {weights_path}")
        
    return model.to(device).eval()

def clean_noise(pred_mask, threshold):
    """ 移除孤立碎屑，保留主體結構 """
    labeled, num = ndimage.label(pred_mask)
    if num == 0: return pred_mask
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    valid_labels = np.where(sizes >= threshold)[0]
    return np.isin(labeled, valid_labels).astype(np.uint8)

# ==========================================
# 🧠 推論與視覺化核心
# ==========================================

def sliding_window_inference(model, img, patch_size, stride):
    d, h, w = img.shape
    prob_map = np.zeros_like(img, dtype=np.float32)
    cnt_map = np.zeros_like(img, dtype=np.float32)
    
    # 計算滑動步數
    grid = [np.arange(0, s - p + stride[i], stride[i]) for i, (s, p) in enumerate(zip(img.shape, patch_size))]
    grid = [np.clip(g, 0, s - p) for g, s, p in zip(grid, img.shape, patch_size)] # 💡 修正點在這裡
    
    total = len(grid[0]) * len(grid[1]) * len(grid[2])
    pbar = tqdm(total=total, desc="🚀 3D 推論中")

    with torch.no_grad():
        for z in grid[0]:
            for y in grid[1]:
                for x in grid[2]:
                    patch = img[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]]
                    patch_norm = normalize_image(patch)
                    tensor = torch.from_numpy(patch_norm).float().unsqueeze(0).unsqueeze(0).to(CONFIG["device"])
                    
                    output = model(tensor)
                    if isinstance(output, tuple): output = output[0] # 取主輸出
                    
                    prob = torch.softmax(output, dim=1)[:, 1, ...].squeeze().cpu().numpy()
                    prob_map[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += prob
                    cnt_map[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += 1
                    pbar.update(1)
    pbar.close()
    return prob_map / (cnt_map + 1e-8)

def save_2d_comparison(img, mask_gt, mask_pred, crop_size=256, save_path="inference_stitched.png"):
    print("📸 正在擷取 2D 腫瘤中心切片並繪製比較圖...")
    d, h, w = img.shape
    
    # 尋找腫瘤中心 (以 GT 為主，沒有 GT 則找預測，都沒有則取正中心)
    if np.any(mask_gt):
        center = [int(np.mean(np.where(mask_gt > 0)[i])) for i in range(3)]
    elif np.any(mask_pred):
        center = [int(np.mean(np.where(mask_pred > 0)[i])) for i in range(3)]
    else:
        center = [d//2, h//2, w//2]
        
    mid_d, mid_h, mid_w = center
    
    # 計算安全裁切邊界 (確保不會超出影像範圍)
    half_crop = crop_size // 2
    start_h = max(0, min(mid_h - half_crop, h - crop_size))
    start_w = max(0, min(mid_w - half_crop, w - crop_size))
    
    # 提取軸向 (Axial) 切片
    img_slice = img[mid_d, start_h:start_h+crop_size, start_w:start_w+crop_size]
    gt_slice = mask_gt[mid_d, start_h:start_h+crop_size, start_w:start_w+crop_size]
    pred_slice = mask_pred[mid_d, start_h:start_h+crop_size, start_w:start_w+crop_size]
    
    # 繪圖
    plt.figure(figsize=(18, 6))
    
    # 圖1: 原始超音波影像
    plt.subplot(1, 3, 1)
    plt.title("Ultrasound Image")
    plt.imshow(img_slice, cmap='gray')
    plt.axis('off')

    # 圖2: 醫生的 Ground Truth
    plt.subplot(1, 3, 2)
    plt.title("Ground Truth (Solid)")
    plt.imshow(img_slice, cmap='gray')
    plt.imshow(np.ma.masked_where(gt_slice == 0, gt_slice), cmap='Reds', alpha=0.5, vmin=0, vmax=1)
    plt.axis('off')

    # 圖3: 模型預測
    plt.subplot(1, 3, 3)
    plt.title("LeJEPA Prediction")
    plt.imshow(img_slice, cmap='gray')
    plt.imshow(np.ma.masked_where(pred_slice == 0, pred_slice), cmap='Greens', alpha=0.5, vmin=0, vmax=1)
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"🎉 2D 對照圖已儲存至: {save_path}")

def generate_3d_view(mask_gt, mask_pred, raw_img, save_path):
    print("🕸️ 正在生成 3D 渲染圖...")
    fig = go.Figure()
    
    # 1. 醫生標註 (藍色半透明)
    if np.any(mask_gt):
        v, f, _, _ = marching_cubes(mask_gt, level=0.5)
        fig.add_trace(go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2], i=f[:,0], j=f[:,1], k=f[:,2],
                                color='royalblue', opacity=0.3, name='醫生標註 (GT)'))

    # 2. 模型預測 (紅色實心)
    if np.any(mask_pred):
        v, f, _, _ = marching_cubes(mask_pred, level=0.5)
        fig.add_trace(go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2], i=f[:,0], j=f[:,1], k=f[:,2],
                                color='crimson', opacity=0.9, name='LeJEPA 預測',
                                lighting=dict(ambient=0.5, diffuse=0.8, specular=0.5)))

    # 3. 三維正交切片 (灰階超音波)
    if raw_img is not None:
        d, h, w = raw_img.shape
        center = [int(np.mean(np.where(mask_gt > 0)[i])) if np.any(mask_gt) else s//2 for i, s in enumerate(raw_img.shape)]
        img_norm = np.power(normalize_image(raw_img), 0.7) # Gamma 校正讓組織更清晰
        
        slices = [
            (img_norm[center[0], :, :], 'gray', 0.4, center[0], 'axial'),
            (img_norm[:, center[1], :], 'gray', 0.4, center[1], 'coronal'),
            (img_norm[:, :, center[2]], 'gray', 0.4, center[2], 'sagittal')
        ]
        
        # Plotly 平面渲染邏輯 (Axial, Coronal, Sagittal)
        yy, zz = np.mgrid[0:h, 0:w]; fig.add_trace(go.Surface(x=np.full_like(yy, center[0]), y=yy, z=zz, surfacecolor=slices[0][0], colorscale='gray', showscale=False, opacity=0.4))
        xx, zz = np.mgrid[0:d, 0:w]; fig.add_trace(go.Surface(x=xx, y=np.full_like(xx, center[1]), z=zz, surfacecolor=slices[1][0], colorscale='gray', showscale=False, opacity=0.4))
        xx, yy = np.mgrid[0:d, 0:h]; fig.add_trace(go.Surface(x=xx, y=yy, z=np.full_like(xx, center[2]), surfacecolor=slices[2][0], colorscale='gray', showscale=False, opacity=0.4))

    fig.update_layout(
        scene=dict(
            xaxis_title='Depth', 
            yaxis_title='Height', 
            zaxis_title='Width', 
            aspectmode='data'  # 💡 關鍵設定：告訴 Plotly 你的 x, y, z 單位在物理上是 1:1:1 絕對等長的
        ),
        title=f"3D ABUS Visualization: {CONFIG['patient_id']}"
    )
    fig.write_html(save_path)

# ==========================================
# 🏁 執行入口
# ==========================================

if __name__ == "__main__":
    # 1. 準備模型 (⚔️ 雙刀流啟動：分割 + 分類)
    seg_model = build_safe_model(CONFIG["model_type"], CONFIG["patch_size"], CONFIG["weights_path"], CONFIG["device"])
    cls_model = build_classifier_model(CONFIG["cls_weights_path"], CONFIG["device"])
    
    # 2. 載入資料
    img = np.load(os.path.join(CONFIG["img_dir"], CONFIG["patient_id"]))
    gt = np.load(os.path.join(CONFIG["mask_dir"], CONFIG["patient_id"]))
    
    # 3. 第一階段：激進分割 (Sliding Window)
    prob_map = sliding_window_inference(seg_model, img, CONFIG["patch_size"], CONFIG["stride"])
    pred_mask = (prob_map > CONFIG["threshold"]).astype(np.uint8)
    
    # 4. 前置處理：清理微小物理雜訊 (減輕分類大腦的計算負擔)
    clean_mask = clean_noise(pred_mask, CONFIG["shell_threshold"])
    
    # 💡 5. 第二階段：終極殺招 - 級聯假陽性審查 (Cascade Filtering)
    print("\n🛡️ 進入第二階段：分類大腦假陽性審查")
    final_mask = filter_false_positives_with_classifier(
        img_numpy=img,
        pred_mask=clean_mask,
        classifier_model=cls_model,
        device=CONFIG["device"],
        crop_size=CONFIG["patch_size"],
        threshold=0.5 # 惡性機率 >= 0.5 才放行
    )
    
    # 6. 計算區域 Dice (使用嚴格過濾後的 final_mask)
    dice = (2.0 * np.sum(final_mask * gt)) / (np.sum(final_mask) + np.sum(gt) + 1e-8)
    print(f"📊 患者 {CONFIG['patient_id']} 的級聯全域 Dice Score: {dice:.4f}")

    # 7. 導出 2D/3D 結果
    save_2d_comparison(
        img, gt, final_mask, 
        crop_size=CONFIG["display_crop_size"], 
        save_path=f"visualizations/2D_Slice_{CONFIG['patient_id'].split('.')[0]}_Cascade.png"
    )

    generate_3d_view(gt, final_mask, img, f"visualizations/3D_{CONFIG['patient_id'].split('.')[0]}_Cascade.html")