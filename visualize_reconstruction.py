import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from dataset import ABUS_3D_Pretrain_Dataset
from model_encoder import ABUS_3D_Encoder
from model_decoder import ABUS_3D_Decoder

# --------------------------------------------------------
# 空間還原魔法
# --------------------------------------------------------
def unpatchify_3d(x, patch_size=(2, 16, 16), img_size=(32, 128, 128)):
    p_d, p_h, p_w = patch_size
    d, h, w = img_size
    grid_d, grid_h, grid_w = d // p_d, h // p_h, w // p_w
    B = x.shape[0]

    x = x.reshape(B, grid_d, grid_h, grid_w, 1, p_d, p_h, p_w)
    x = x.permute(0, 4, 1, 5, 2, 6, 3, 7)
    x = x.reshape(B, 1, d, h, w)
    return x

# --------------------------------------------------------
# 清洗 DataParallel 前綴的載入工具
# --------------------------------------------------------
def load_weights_cleanly(model, weight_path, device):
    if os.path.exists(weight_path):
        try:
            state_dict = torch.load(weight_path, map_location=device)
            clean_state_dict = {}
            for k, v in state_dict.items():
                # 如果有 module. 前綴，就把它拔掉
                name = k[7:] if k.startswith('module.') else k
                clean_state_dict[name] = v
            model.load_state_dict(clean_state_dict)
            print(f"✅ 成功載入並清洗權重: {weight_path}")
        except Exception as e:
            print(f"❌ 載入 {weight_path} 失敗，真實報錯: {e}")
    else:
        print(f"⚠️ 找不到權重檔: {weight_path}")

# --------------------------------------------------------
# 主程式
# --------------------------------------------------------
if __name__ == "__main__":
    print("🎨 啟動 3D ABUS 視覺化開箱程式 (400 Epoch 完全體)...")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    encoder = ABUS_3D_Encoder().to(device)
    decoder = ABUS_3D_Decoder().to(device)
    
    # 💡 使用新工具，分別載入 Encoder 與 Decoder
    load_weights_cleanly(encoder, "abus_3d_encoder_checkpoint.pth", device)
    load_weights_cleanly(decoder, "abus_3d_decoder_checkpoint.pth", device)

    encoder.eval()
    decoder.eval()

    # 確保路徑與訓練時一模一樣
    RAW_DATA_DIR = "/data/flyang_storage/ABUSdata/final_npy_data" 
    dataset = ABUS_3D_Pretrain_Dataset(data_dir=RAW_DATA_DIR, crop_size=(32, 128, 128))
    
    if len(dataset) == 0:
        print(f"❌ 錯誤：找不到資料，請檢查路徑！")
        exit()

    # 抓第一筆資料來測試
    img_tensor = dataset[0].unsqueeze(0).to(device)

    with torch.no_grad():
        latent_x, mask, ids_restore = encoder(img_tensor, mask_ratio=0.75)
        # 這裡的 Decoder 已經是特訓過 400 回合的大師了！
        pred_patches = decoder(latent_x, ids_restore)

    patch_size = (2, 16, 16)
    p_d, p_h, p_w = patch_size
    img_patches = img_tensor.reshape(1, 1, 32 // p_d, p_d, 128 // p_h, p_h, 128 // p_w, p_w)
    img_patches = img_patches.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(1, 1024, 512)

    mask_expanded = mask.unsqueeze(-1).repeat(1, 1, 512)
    masked_patches = img_patches * (1 - mask_expanded)
    masked_img = unpatchify_3d(masked_patches)

    recon_patches = img_patches * (1 - mask_expanded) + pred_patches * mask_expanded
    recon_img = unpatchify_3d(recon_patches)

    slice_idx = 15 
    orig_slice = img_tensor[0, 0, slice_idx, :, :].cpu().numpy()
    masked_slice = masked_img[0, 0, slice_idx, :, :].cpu().numpy()
    recon_slice = recon_img[0, 0, slice_idx, :, :].cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("3D ABUS MAE Reconstruction (Slice 15) - 400 Epochs", fontsize=16)

    axes[0].imshow(orig_slice, cmap='gray')
    axes[0].set_title("1. Original Image")
    axes[0].axis('off')

    axes[1].imshow(masked_slice, cmap='gray')
    axes[1].set_title("2. Masked Image (75% Dropped)")
    axes[1].axis('off')

    axes[2].imshow(recon_slice, cmap='gray')
    axes[2].set_title("3. Reconstructed (Trained Decoder)")
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig("reconstruction_vis_400ep.png")
    print("🎉 圖片已儲存為 reconstruction_vis_400ep.png，見證奇蹟的時刻到了！")