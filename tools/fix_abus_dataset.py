import os
import SimpleITK as sitk
import numpy as np
from tqdm import tqdm

def resample_3d_volume(itk_image, out_spacing=(0.082, 0.2, 0.5), is_mask=False):
    original_spacing = itk_image.GetSpacing()
    original_size = itk_image.GetSize()
    out_size = [
        int(np.round(original_size[i] * (original_spacing[i] / out_spacing[i])))
        for i in range(3)
    ]
    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(out_spacing)
    resample.SetSize(out_size)
    resample.SetOutputDirection(itk_image.GetDirection())
    resample.SetOutputOrigin(itk_image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetInterpolator(sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear)
    return resample.Execute(itk_image)

def run_conversion():
    base_raw_path = "/home/flyang/Document/ABUSdata/raw_data/public_datasets/TDSC_ABUS_2023/MICCAI 2023 - TDSC-ABUS Dataset"
    train_img_dir = os.path.join(base_raw_path, "Train/images")
    train_mask_dir = os.path.join(base_raw_path, "Train/masks")
    
    output_root = "/home/flyang/Document/ABUSdata/datasets/finetune_public_fixed"
    out_img_dir = os.path.join(output_root, "train_images")
    out_mask_dir = os.path.join(output_root, "train_masks")
    
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_mask_dir, exist_ok=True)

    img_files = sorted([f for f in os.listdir(train_img_dir) if f.startswith('DATA_') and f.endswith('.nrrd')])
    
    print(f"📂 總共有 {len(img_files)} 個案例。正在檢查哪些已經做過了...")

    for img_filename in tqdm(img_files):
        case_id = img_filename.replace('DATA_', '').replace('.nrrd', '')
        out_img_path = os.path.join(out_img_dir, f"case_{case_id}.npy")
        out_mask_path = os.path.join(out_mask_dir, f"case_{case_id}.npy")

        # 💡 核心斷點續傳邏輯：如果影像和遮罩都已經存在，就跳過
        if os.path.exists(out_img_path) and os.path.exists(out_mask_path):
            continue

        # 安全檢查：跳過那個之前拼壞的巨無霸（如果有讀到的話）
        if os.path.getsize(os.path.join(train_img_dir, img_filename)) > 5 * (1024**3):
            print(f"⏩ 跳過異常巨大的拼接檔: {img_filename}")
            continue

        try:
            # 1. 讀取影像
            itk_img = sitk.ReadImage(os.path.join(train_img_dir, img_filename))
            
            # 💡 核心修正：強制覆蓋錯誤的 (1.0, 1.0, 1.0) 標籤
            # 根據 ReadMe 設定真實物理間距 (X, Y, Z)
            itk_img.SetSpacing((0.2, 0.073, 0.475))
            
            # 2. 進行重採樣 (現在比例會接近 1:1，不會再爆炸了)
            # 設定你的目標間距 (X=0.2, Y=0.082, Z=0.5)
            target_spacing = (0.2, 0.082, 0.5) 
            res_img = resample_3d_volume(itk_img, out_spacing=target_spacing, is_mask=False)
            
            img_array = sitk.GetArrayFromImage(res_img) 
            
            # (新的) 3. 數值正規化 (強健版：抵抗極端雜訊與 NaN)
            img_array = np.nan_to_num(img_array) # 清除潛在的 NaN 空值
            
            # 💡 取 0.1% 到 99.9% 的真實像素分佈，直接無視極端亮點
            p_min = np.percentile(img_array, 0.1)
            p_max = np.percentile(img_array, 99.9)
            
            if p_max - p_min < 1e-3: # 防呆：如果整張圖真的是全黑的
                img_array = np.zeros_like(img_array, dtype=np.uint8)
            else:
                img_array = np.clip(img_array, p_min, p_max) # 削掉離群值
                img_array = 255.0 * (img_array - p_min) / (p_max - p_min)
                img_array = img_array.astype(np.uint8)

            # 4. 處理 Mask (同樣要強制修正間距)
            mask_filename = img_filename.replace('DATA_', 'MASK_')
            mask_path = os.path.join(train_mask_dir, mask_filename)
            if os.path.exists(mask_path):
                itk_mask = sitk.ReadImage(mask_path)
                itk_mask.SetSpacing((0.2, 0.073, 0.475)) # 💡 同步修正
                res_mask = resample_3d_volume(itk_mask, out_spacing=target_spacing, is_mask=True)
                mask_array = sitk.GetArrayFromImage(res_mask).astype(np.uint8)
                
                # 存檔
                np.save(out_img_path, img_array)
                np.save(out_mask_path, mask_array)
                
                # 監控輸出
                print(f"✅ Case {case_id} 完成! Shape: {img_array.shape}, 大小: {img_array.nbytes/1e6:.1f} MB")

        except Exception as e:
            print(f"❌ 處理 {img_filename} 失敗: {e}")

if __name__ == "__main__":
    run_conversion()
    print("✅ 轉檔完成！剩餘的 75% 已經搞定。")