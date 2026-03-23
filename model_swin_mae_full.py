import torch
import torch.nn as nn
import torch.nn.functional as F
from model_swin_mae import ABUS_SwinMAE_Encoder # 引入我們剛才寫好的 Encoder

class ABUS_MAE_Decoder(nn.Module):
    """
    極輕量級的 3D CNN 解碼器，專門用來將特徵還原成原始影像。
    這裡採用簡單的轉置卷積 (ConvTranspose3d) 逐層放大。
    """
    def __init__(self, embed_dim=768, out_chans=1):
        super().__init__()
        # 接收 Swin Encoder 最深層的特徵 f4 (通常通道數為 768)
        self.up1 = nn.ConvTranspose3d(embed_dim, 384, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose3d(384, 192, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose3d(192, 96, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose3d(96, 48, kernel_size=2, stride=2)
        
        # 最終輸出還原回 1 個通道 (超音波影像)，並將空間維度調整回原本的 32x128x128
        # Swin 預設的 Patch Partition 可能會讓 Z 軸縮小或不變，這裡使用 Upsample 確保對齊
        self.final_up = nn.Upsample(size=(32, 128, 128), mode='trilinear', align_corners=False)
        self.head = nn.Conv3d(48, out_chans, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.gelu(self.up1(x))
        x = F.gelu(self.up2(x))
        x = F.gelu(self.up3(x))
        x = F.gelu(self.up4(x))
        x = self.final_up(x)
        x = self.head(x)
        return x

class ABUS_3D_SwinMAE(nn.Module):
    """
    MAE 預訓練產線的頂層司令部，負責調度 Encoder、Decoder 與 Loss 計算。
    """
    def __init__(self, img_size=(32, 128, 128)):
        super().__init__()
        self.encoder = ABUS_SwinMAE_Encoder(img_size=img_size)
        
        # Swin-UNETR Base 輸出的最深層特徵維度預設為 768
        self.decoder = ABUS_MAE_Decoder(embed_dim=768, out_chans=1)

    def forward_loss(self, imgs, pred, mask_bool):
        """
        核心機制：只計算被遮蔽 (Masked) 區域的 MSE Loss
        """
        # 1. 確保 mask_bool 的尺寸與原圖一致
        # mask_bool 目前是 [B, 1, D_grid, H_grid, W_grid]，需要放大回原圖大小
        mask_upscaled = F.interpolate(mask_bool.float(), size=imgs.shape[2:], mode='nearest')
        
        # 2. 計算所有像素的平方誤差
        loss = (pred - imgs) ** 2
        
        # 3. 施加遮罩：把沒有被遮擋的區域 Loss 歸零
        # 記得：mask_bool 中 0 代表被遮蔽，1 代表保留。
        # MAE 是要算「被遮蔽」的地方，所以要用 (1 - mask)
        target_mask = 1.0 - mask_upscaled
        loss = loss * target_mask
        
        # 4. 計算平均值 (只除以被遮蔽的像素總數)
        return loss.sum() / (target_mask.sum() + 1e-5)

    def forward(self, imgs, mask_ratio=0.75):
        # 1. Encoder 進行管狀遮蔽與特徵提取
        features, mask_bool = self.encoder.forward_encoder(imgs, mask_ratio=mask_ratio)
        
        # 取出最深層的語意特徵 f4
        latent = features[-1] 
        
        # 2. Decoder 進行影像還原
        pred = self.decoder(latent)
        
        # 3. 計算 MAE Reconstruction Loss
        loss = self.forward_loss(imgs, pred, mask_bool)
        
        return loss, pred, mask_bool

# ==========================================
# 測試區塊 (單元測試)
# ==========================================
if __name__ == "__main__":
    print("🚀 啟動 3D Swin-MAE 產線閉環測試...")
    model = ABUS_3D_SwinMAE()
    
    # 模擬輸入：Batch Size=2 的 3D 超音波影像
    dummy_imgs = torch.randn(2, 1, 32, 128, 128)
    
    # 前向傳播
    loss, pred, mask_bool = model(dummy_imgs, mask_ratio=0.75)
    
    print(f"📦 輸入影像形狀: {dummy_imgs.shape}")
    print(f"🎯 重建影像形狀: {pred.shape}")
    print(f"🔥 重建 Loss 值: {loss.item():.4f}")
    print("✅ 產線閉環成功！Encoder -> Decoder -> Loss 皆無縫接軌。")