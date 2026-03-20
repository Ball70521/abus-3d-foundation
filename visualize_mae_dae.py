import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
from model_pretrain_mae_dae import ABUS_MAE_DAE_Pretrainer

# ================= CONFIG =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "weights/pretrained_mae_dae/abus_3d_mae_dae_ep400.pth"
DATA_DIR = "/data/flyang_storage/ABUSdata/datasets/pretrain_105G"
SAVE_PATH = "vis_results_mae_dae.png"
PATCH_SIZE = (2, 16, 16)
CROP_SIZE = (32, 128, 128)
# ==========================================

def get_random_data():
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.npy')]
    random_file = np.random.choice(files)
    img = np.load(os.path.join(DATA_DIR, random_file))
    
    d, h, w = img.shape
    start_d, start_h, start_w = (d-CROP_SIZE[0])//2, (h-CROP_SIZE[1])//2, (w-CROP_SIZE[2])//2
    img_crop = img[start_d:start_d+32, start_h:start_h+128, start_w:start_w+128]
    
    # 💡 修正 1：嚴格對齊訓練時的正規化方式
    img_tensor = torch.from_numpy(img_crop.copy()).float() / 255.0
    return img_tensor.unsqueeze(0).unsqueeze(0) # [1, 1, 32, 128, 128]

def apply_test_noise(img, noise_std=0.2):
    noise = torch.randn_like(img) * noise_std
    noisy_img = img + (img * noise) # 確保跟訓練時的公式一模一樣
    return torch.clamp(noisy_img, 0.0, 1.0)

# 💡 修正 2：使用最穩定的 permute 寫法，避免空間錯亂
def patchify(imgs, p=(2, 16, 16)):
    N, C, D, H, W = imgs.shape
    num_d, num_h, num_w = D // p[0], H // p[1], W // p[2]
    x = imgs.reshape(N, C, num_d, p[0], num_h, p[1], num_w, p[2])
    x = x.permute(0, 2, 4, 6, 3, 5, 7, 1) # [N, num_d, num_h, num_w, p_d, p_h, p_w, C]
    x = x.reshape(N, num_d * num_h * num_w, p[0] * p[1] * p[2] * C)
    return x

def unpatchify(x, p=(2, 16, 16), s=(32, 128, 128)):
    N = x.shape[0]
    num_d, num_h, num_w = s[0] // p[0], s[1] // p[1], s[2] // p[2]
    # x is [N, 1024, 512] (因為 2*16*16 = 512)
    x = x.reshape(N, num_d, num_h, num_w, p[0], p[1], p[2], 1)
    x = x.permute(0, 7, 1, 4, 2, 5, 3, 6) # [N, C, num_d, p_d, num_h, p_h, num_w, p_w]
    x = x.reshape(N, 1, s[0], s[1], s[2])
    return x

@torch.no_grad()
def visualize():
    model = ABUS_MAE_DAE_Pretrainer(mask_ratio=0.75, patch_size=PATCH_SIZE)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    new_state_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
    model.load_state_dict(new_state_dict)
    model.to(DEVICE).eval()
    
    original_img = get_random_data().to(DEVICE)
    noisy_img = apply_test_noise(original_img)
    
    pred_patches, mask = model(noisy_img)
    
    target_patches = patchify(original_img, PATCH_SIZE)
    mask_expanded = mask.unsqueeze(-1).repeat(1, 1, target_patches.shape[-1])
    
    # 建立視覺化影像
    masked_patches = target_patches * (1 - mask_expanded)
    masked_img = unpatchify(masked_patches, PATCH_SIZE, CROP_SIZE)
    
    rec_patches = target_patches * (1 - mask_expanded) + pred_patches * mask_expanded
    rec_img = unpatchify(rec_patches, PATCH_SIZE, CROP_SIZE)
    
    # 取中間的切片來畫圖
    slice_idx = 16
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    titles = ['Original (Clean)', 'Noisy Input', 'Masked (75%)', 'Reconstructed']
    imgs = [original_img, noisy_img, masked_img, rec_img]
    
    for ax, im, title in zip(axes, imgs, titles):
        # 將 tensor 轉回 numpy 繪圖，並加上 cmap='gray'
        img_np = im[0, 0, slice_idx].cpu().numpy()
        ax.imshow(img_np, cmap='gray', vmin=0, vmax=1) # 💡 固定亮度範圍
        ax.set_title(title, fontsize=14)
        ax.axis('off')
        
    plt.tight_layout()
    plt.savefig(SAVE_PATH, dpi=150)
    print(f"✅ 視覺化完成！請查看 {SAVE_PATH}")

if __name__ == "__main__":
    visualize()