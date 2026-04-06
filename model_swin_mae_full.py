import torch
import torch.nn as nn
import torch.nn.functional as F
from model_swin_mae import ABUS_SwinMAE_Encoder # 引入乾淨的單頭 Encoder

# ==========================================
# 💡 學長特調 Step 1-A：3D 高斯模糊 (低通濾波，抹平散斑雜訊)
# ==========================================
class GaussianBlur3D(nn.Module):
    def __init__(self, channels=1, kernel_size=5, sigma=1.0):
        super().__init__()
        self.channels = channels
        self.padding = kernel_size // 2
        x = torch.arange(kernel_size).float() - kernel_size // 2
        g1d = torch.exp(-(x ** 2) / (2 * sigma ** 2))
        g1d = g1d / g1d.sum()
        g3d = g1d.view(-1, 1, 1) * g1d.view(1, -1, 1) * g1d.view(1, 1, -1)
        weight = g3d.expand(channels, 1, kernel_size, kernel_size, kernel_size)
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return F.conv3d(x, self.weight, padding=self.padding, groups=self.channels)

# ==========================================
# 💡 學長特調 Step 1-B：3D 對比度增強器 (銳化模糊後的真實邊界)
# ==========================================
class ContrastEnhancer3D(nn.Module):
    def __init__(self, contrast_factor=2.5): # factor > 1.0 會讓亮更亮，暗更暗
        super().__init__()
        self.contrast_factor = contrast_factor

    def forward(self, x):
        mean = x.mean(dim=[2, 3, 4], keepdim=True)
        x_enhanced = (x - mean) * self.contrast_factor + mean
        return torch.clamp(x_enhanced, 0.0, 1.0) # 防止數值爆表

# ==========================================
# 💡 Pure V3 核心：3D 梯度邊緣萃取器
# ==========================================
class EdgeExtractor3D(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        grad_d = torch.abs(x[:, :, 1:, :, :] - x[:, :, :-1, :, :])
        grad_h = torch.abs(x[:, :, :, 1:, :] - x[:, :, :, :-1, :])
        grad_w = torch.abs(x[:, :, :, :, 1:] - x[:, :, :, :, :-1])

        grad_d = F.pad(grad_d, (0, 0, 0, 0, 0, 1))
        grad_h = F.pad(grad_h, (0, 0, 0, 1, 0, 0))
        grad_w = F.pad(grad_w, (1, 0, 0, 0, 0, 0)) 

        edge_map = torch.clamp(grad_d + grad_h + grad_w, 0.0, 1.0)
        return edge_map

# ==========================================
# MAE Decoder 
# ==========================================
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

# ==========================================
# 頂層架構
# ==========================================
class ABUS_3D_SwinMAE(nn.Module):
    def __init__(self, img_size=(64, 64, 64)): 
        super().__init__()
        self.encoder = ABUS_SwinMAE_Encoder(img_size=img_size)
        self.decoder = ABUS_MAE_Decoder(img_size=img_size, embed_dim=768, out_chans=1)
        
        # 💡 註冊學長特調流水線：模糊 -> 對比 -> 邊緣萃取
        self.blur_filter = GaussianBlur3D(channels=1, kernel_size=5, sigma=1.0)
        self.contrast_enhancer = ContrastEnhancer3D(contrast_factor=2.5)
        self.edge_extractor = EdgeExtractor3D()
        
    def forward_loss(self, imgs, pred, mask_bool):
        mask_upscaled = F.interpolate(mask_bool.float(), size=imgs.shape[2:], mode='nearest')
        
        # ==========================================
        # 💡 終極 Target 加工廠
        # ==========================================
        with torch.no_grad():
            # 1. 先抹平超音波散斑雜訊 (避免 Edge Map 爆掉)
            smoothed = self.blur_filter(imgs)
            # 2. 增加對比度，把模糊掉的真實組織交界面「逼」出來
            enhanced = self.contrast_enhancer(smoothed)
            # 3. 在乾淨且對比強烈的影像上，萃取完美的幾何空心邊緣！
            target_edge = self.edge_extractor(enhanced)
            
        # 依然使用 L1 Loss 來保證重建線條的銳利度
        loss = F.l1_loss(pred, target_edge, reduction='none')
        
        target_mask = 1.0 - mask_upscaled
        loss = loss * target_mask
        
        return loss.sum() / (target_mask.sum() + 1e-5)

    def forward(self, imgs, mask_ratio=0.75):
        features, mask_bool = self.encoder.forward_encoder(imgs, mask_ratio=mask_ratio)
        latent = features[-1] 
        pred = self.decoder(latent)
        loss = self.forward_loss(imgs, pred, mask_bool)
        return loss, pred, mask_bool

if __name__ == "__main__":
    print("🚀 啟動 Foundation Model V3+Enhanced: 濾噪強化邊緣產線測試...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ABUS_3D_SwinMAE(img_size=(64, 64, 64)).to(device)
    dummy_imgs = torch.randn(2, 1, 64, 64, 64).to(device)
    
    loss, pred, mask_bool = model(dummy_imgs, mask_ratio=0.75)
    print(f"🔥 Recon Loss (強化邊緣還原): {loss.item():.4f}")
    print("✅ V3+Enhanced 產線閉環成功！學長的濾噪強化外掛已上線！")