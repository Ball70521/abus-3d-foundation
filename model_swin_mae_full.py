import torch
import torch.nn as nn
import torch.nn.functional as F
from model_swin_mae import ABUS_SwinMAE_Encoder # 引入我們剛才寫好的 Encoder

# ==========================================
# 💡 核心排毒模組：3D 高斯模糊濾鏡
# ==========================================
class GaussianBlur3D(nn.Module):
    """
    3D 高斯模糊濾鏡 (無需訓練權重，純數學運算)
    用來抹平超音波散斑雜訊，產生乾淨的 Target
    """
    def __init__(self, channels=1, kernel_size=5, sigma=1.0):
        super().__init__()
        self.channels = channels
        self.padding = kernel_size // 2
        
        # 1. 建立 1D 高斯核
        x = torch.arange(kernel_size).float() - kernel_size // 2
        g1d = torch.exp(-(x ** 2) / (2 * sigma ** 2))
        g1d = g1d / g1d.sum()
        
        # 2. 擴張為 3D 高斯核: (D, H, W)
        g3d = g1d.view(-1, 1, 1) * g1d.view(1, -1, 1) * g1d.view(1, 1, -1)
        
        # 3. 轉換為 PyTorch Conv3d 需要的權重格式: (out_channels, in_channels/groups, D, H, W)
        weight = g3d.expand(channels, 1, kernel_size, kernel_size, kernel_size)
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return F.conv3d(x, self.weight, padding=self.padding, groups=self.channels)


class ABUS_MAE_Decoder(nn.Module):
    def __init__(self, img_size=(64, 64, 64), embed_dim=768, out_chans=1):
        super().__init__()
        self.up1 = nn.ConvTranspose3d(embed_dim, 384, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose3d(384, 192, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose3d(192, 96, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose3d(96, 48, kernel_size=2, stride=2)
        
        self.final_up = nn.Upsample(size=img_size, mode='trilinear', align_corners=False)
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
    def __init__(self, img_size=(64, 64, 64)): 
        super().__init__()
        self.encoder = ABUS_SwinMAE_Encoder(img_size=img_size)
        self.decoder = ABUS_MAE_Decoder(img_size=img_size, embed_dim=768, out_chans=1)
        
        # 💡 註冊高斯模糊濾鏡 (會自動跟隨模型被送進 GPU)
        self.blur_filter = GaussianBlur3D(channels=1, kernel_size=5, sigma=1.0)
        
    def forward_loss(self, imgs, pred, mask_bool):
        """
        目標標準化 (Target Normalization) + 平滑目標 (Target Smoothing) + MSE Loss
        """
        # 1. 將 mask 放大回原圖大小 (0代表被遮蔽，1代表保留)
        mask_upscaled = F.interpolate(mask_bool.float(), size=imgs.shape[2:], mode='nearest')
        
        # ==========================================
        # 💡 2. 竄改標準答案：抹平雜訊
        # ==========================================
        with torch.no_grad():
            smoothed_imgs = self.blur_filter(imgs)
            
        # 3. Target Normalization：針對「平滑後的乾淨影像」進行標準化
        mean = smoothed_imgs.mean(dim=[2, 3, 4], keepdim=True)
        var = smoothed_imgs.var(dim=[2, 3, 4], keepdim=True)
        imgs_norm = (smoothed_imgs - mean) / (var + 1e-6)**.5
        
        # 4. 計算預測值與「乾淨標準答案」的平方誤差
        loss = (pred - imgs_norm) ** 2
        
        # 5. 施加遮罩：把沒有被遮擋的區域 Loss 歸零
        target_mask = 1.0 - mask_upscaled
        loss = loss * target_mask
        
        # 6. 計算平均值
        return loss.sum() / (target_mask.sum() + 1e-5)

    def forward(self, imgs, mask_ratio=0.75):
        # 1. Encoder 進行管狀遮蔽與特徵提取 (注意：這裡餵進去的還是原始充滿雜訊的 imgs)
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
    print("🚀 啟動 3D Swin-MAE 產線閉環測試 (含高斯模糊排毒機制)...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ABUS_3D_SwinMAE(img_size=(64, 64, 64)).to(device)
    
    dummy_imgs = torch.randn(2, 1, 64, 64, 64).to(device)
    
    loss, pred, mask_bool = model(dummy_imgs, mask_ratio=0.75)
    
    print(f"📦 輸入影像形狀: {dummy_imgs.shape}")
    print(f"🎯 重建影像形狀: {pred.shape}")
    print(f"🔥 重建 Loss 值: {loss.item():.4f}")
    print("✅ 產線閉環成功！Target Smoothing 機制運作正常。")