import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import glob

# 引入你的模型架構
from model_swin_mae_full import ABUS_3D_SwinMAE

def visualize_3d_slice(original, masked, reconstructed, slice_idx, save_path="mae_visualization.png"):
    """
    將 3D Tensor 的特定 Z 軸切片抓出來畫圖
    """
    # 轉回 numpy 陣列並去除 Batch 與 Channel 維度 [D, H, W]
    orig_np = original.squeeze().cpu().detach().numpy()
    mask_np = masked.squeeze().cpu().detach().numpy()
    recon_np = reconstructed.squeeze().cpu().detach().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原始影像
    axes[0].imshow(orig_np[slice_idx, :, :], cmap='gray', vmin=0, vmax=1)
    axes[0].set_title(f"Original (Slice {slice_idx})")
    axes[0].axis('off')

    # 被遮蔽的影像 (模擬模型看到的輸入)
    axes[1].imshow(mask_np[slice_idx, :, :], cmap='gray', vmin=0, vmax=1)
    axes[1].set_title("Masked Input (75% Tube Mask)")
    axes[1].axis('off')

    # 模型還原的影像
    axes[2].imshow(recon_np[slice_idx, :, :], cmap='gray', vmin=0, vmax=1)
    axes[2].set_title("Reconstructed Output")
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"📸 視覺化結果已儲存至: {save_path}")

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("🌟 啟動 Swin-MAE 視覺化推論引擎...")

    # 1. 初始化模型並載入權重
    model = ABUS_3D_SwinMAE(img_size=(32, 128, 128)).to(device)
    weight_path = "weights/swin_mae_best.pth"
    
    if os.path.exists(weight_path):
        # 處理 DataParallel 存下來的 module. 前綴
        state_dict = torch.load(weight_path, map_location=device)
        clean_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        model.load_state_dict(clean_state_dict)
        print("✅ 成功載入預訓練權重！")
    else:
        print(f"⚠️ 找不到權重檔 {weight_path}，將使用隨機初始權重！")
    
    model.eval()

    # 2. 隨便抓一張資料來測試 (這裡請確定路徑正確)
    IMG_DIR = "/data/flyang_storage/ABUSdata/datasets/pretrain_105G"
    file_list = sorted(glob.glob(os.path.join(IMG_DIR, '*.npy')))
    test_file = file_list[0] # 取第一筆資料
    
    # 簡單的前處理 (對齊訓練時的裁切尺寸)
    img_np = np.load(test_file, mmap_mode='r')
    img_crop = img_np[0:32, 0:128, 0:128] # 直接切左上角測試
    img_tensor = torch.from_numpy(img_crop.copy()).float().unsqueeze(0).unsqueeze(0) / 255.0
    img_tensor = img_tensor.to(device)

    # 3. 進行前向傳播
    with torch.no_grad():
        # 設定與訓練相同的 mask_ratio=0.75
        _, pred, mask_bool = model(img_tensor, mask_ratio=0.75)
        
        # 為了視覺化，我們要將 mask_bool (縮小的特徵圖尺寸) 放大回原圖尺寸
        mask_upscaled = F.interpolate(mask_bool.float(), size=img_tensor.shape[2:], mode='nearest')
        
        # 產生「被遮蔽的輸入圖」(將被遮蔽的地方設為 0)
        # mask_bool 中 1 代表保留，0 代表遮蔽
        masked_input = img_tensor * mask_upscaled

    # 4. 畫圖 (取中間的切片，例如第 16 層)
    visualize_3d_slice(
        original=img_tensor, 
        masked=masked_input, 
        reconstructed=pred, 
        slice_idx=16, 
        save_path="mae_result.png"
    )