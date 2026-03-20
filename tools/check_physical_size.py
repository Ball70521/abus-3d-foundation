import numpy as np
import os

def analyze_abus_physical_size(npy_path, voxel_spacing_mm=(0.082, 0.2, 0.5)):
    """
    分析 3D ABUS 影像的物理尺寸
    :param npy_path: .npy 檔案路徑
    :param voxel_spacing_mm: 每個體素代表的物理長度 (Depth, Height, Width) 單位：毫米(mm)
    """
    print(f"🔍 正在探測檔案: {npy_path}")
    
    if not os.path.exists(npy_path):
        print("❌ 找不到檔案，請確認路徑是否正確！")
        return

    # 🛡️ 絕對要加 mmap_mode='r'，否則 21GB 會瞬間灌爆記憶體！
    try:
        data = np.load(npy_path, mmap_mode='r')
    except Exception as e:
        print(f"讀取失敗: {e}")
        return

    shape = data.shape
    dtype = data.dtype
    
    print("\n" + "="*40)
    print(f"📊 矩陣形狀 (Shape): {shape}")
    print(f"🗂️ 資料型態 (Dtype): {dtype}")
    print("="*40)

    if len(shape) != 3:
        print(f"⚠️ 警告：這不是標準的 3D 影像！它的維度是 {len(shape)} 維。")
        return

    # 計算物理長度 (像素數量 x 每個像素代表的 mm / 10 = 公分)
    depth_cm = (shape[0] * voxel_spacing_mm[0]) / 10
    height_cm = (shape[1] * voxel_spacing_mm[1]) / 10
    width_cm = (shape[2] * voxel_spacing_mm[2]) / 10

    print("\n📏 【物理尺寸換算】")
    print(f"已知解析度: {voxel_spacing_mm} mm/voxel")
    print(f"👉 深度 (Depth/Axial): {shape[0]} pixels × {voxel_spacing_mm[0]} mm = {depth_cm:.2f} cm")
    print(f"👉 高度 (Height/Sagittal): {shape[1]} pixels × {voxel_spacing_mm[1]} mm = {height_cm:.2f} cm")
    print(f"👉 寬度 (Width/Coronal): {shape[2]} pixels × {voxel_spacing_mm[2]} mm = {width_cm:.2f} cm")
    print("="*40)
    
    # 幫你做個簡單的異常診斷
    if width_cm > 100 or height_cm > 100:
        print("\n🚨 【系統診斷警告】")
        print("算出來的物理尺寸大得不合理（超過 1 公尺）！")
        print("這代表這個檔案極有可能『不是單一個病人的 3D 影像』。")
        print("最有可能的狀況：這是一整個資料夾的切片被合併 (Concatenate) 在同一個維度上了！")

if __name__ == "__main__":
    # 使用相對路徑指向你剛剛測的檔案
    TARGET_FILE = "../ABUSdata/datasets/finetune_public/train_images/DATA_000.npy"
    analyze_abus_physical_size(TARGET_FILE)