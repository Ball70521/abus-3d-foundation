import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets.swin_unetr import SwinTransformer

# ==========================================
# 💡 大腦：Swin Transformer (具備 SimMIM 遮罩能力)
# ==========================================
class ABUS_Swin_SimMIM_Encoder(SwinTransformer):
    def __init__(self, img_size=(64, 64, 64), patch_size=(4, 4, 4), in_chans=1, embed_dim=48, depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24), *args, **kwargs):
        super().__init__(
            in_chans=in_chans, embed_dim=embed_dim, window_size=(7, 7, 7),
            patch_size=patch_size, depths=depths, num_heads=num_heads, *args, **kwargs
        )
        
        # 💡 SimMIM 的靈魂：可學習的 Mask Token (用來替換被遮住的區塊)
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim, 1, 1, 1))
        
        # 3D 絕對位置編碼 (幫助模型在全圖被遮掉 60% 時，還知道自己在哪裡)
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1], img_size[2] // patch_size[2])
        self.absolute_pos_embed = nn.Parameter(torch.zeros(1, embed_dim, *self.grid_size))
        
        nn.init.trunc_normal_(self.mask_token, std=.02)
        nn.init.trunc_normal_(self.absolute_pos_embed, std=.02)

    def generate_3d_mask(self, B, D, H, W, mask_ratio, device):
        """
        產生 3D 隨機遮罩 (1 代表保留，0 代表被遮蔽)
        在 SimMIM 中，最佳的 mask_ratio 通常落在 0.60 左右。
        """
        N_3d = D * H * W 
        num_mask = int(N_3d * mask_ratio)
        
        noise = torch.rand(B, N_3d, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        mask_1d = torch.ones([B, N_3d], device=device)
        mask_1d[:, :num_mask] = 0
        mask_1d = torch.gather(mask_1d, dim=1, index=ids_restore)
        
        mask_3d = mask_1d.view(B, 1, D, H, W)
        return mask_3d.bool()

    def forward_encoder(self, x, mask_ratio=0.60):
        # 1. 影像切塊與 Embedding
        x = self.patch_embed(x)
        if isinstance(x, tuple): x = x[0]
            
        B, C, D, H, W = x.shape
        x = x + self.absolute_pos_embed
        
        # 2. 💡 SimMIM 核心動作：不丟棄，直接替換成 Mask Token！
        mask_bool = self.generate_3d_mask(B, D, H, W, mask_ratio, x.device)
        mask_tokens = self.mask_token.expand(B, -1, D, H, W)
        x_masked = torch.where(mask_bool, x, mask_tokens)
        
        # 3. 完整空間進入 Swin 進行特徵萃取
        if hasattr(self, "pos_drop"):
            x_masked = self.pos_drop(x_masked)
            
        x0 = x_masked.contiguous() 
        x1 = self.layers1[0](x0)
        x2 = self.layers2[0](x1.contiguous())
        x3 = self.layers3[0](x2.contiguous())
        x4 = self.layers4[0](x3.contiguous())
        
        return [x0, x1, x2, x3, x4], mask_bool

# ==========================================
# 💡 極簡雙手：SimMIM Lightweight Decoder
# ==========================================
class SimMIM_Lightweight_Decoder(nn.Module):
    def __init__(self, img_size=(64, 64, 64), embed_dim=768, out_chans=1):
        super().__init__()
        # SimMIM 不需要 U-Net，只需要簡單地把深層特徵放大回原圖尺寸
        # 我們用幾層 ConvTranspose3d 平滑地把 768 維放大並降維
        self.up_blocks = nn.Sequential(
            nn.ConvTranspose3d(embed_dim, 384, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(384, 192, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(192, 96, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(96, 48, kernel_size=2, stride=2),
            nn.GELU()
        )
        # 對齊原始尺寸並輸出單通道 (預測原始像素)
        self.final_up = nn.Upsample(size=img_size, mode='trilinear', align_corners=False)
        self.head = nn.Conv3d(48, out_chans, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.up_blocks(x)
        x = self.final_up(x)
        return self.head(x)

# ==========================================
# 🚀 頂層架構：ABUS Swin-SimMIM
# ==========================================
class ABUS_3D_Swin_SimMIM(nn.Module):
    def __init__(self, img_size=(64, 64, 64), patch_size=(4, 4, 4)): 
        super().__init__()
        self.encoder = ABUS_Swin_SimMIM_Encoder(img_size=img_size, patch_size=patch_size)
        self.decoder = SimMIM_Lightweight_Decoder(img_size=img_size, embed_dim=768, out_chans=1)
        
    def forward(self, imgs, mask_ratio=0.60):
        # 1. 大腦看著打碼的圖片，萃取特徵
        features, mask_bool = self.encoder.forward_encoder(imgs, mask_ratio=mask_ratio)
        
        # 取出最深層特徵
        latent = features[-1] 
        
        # 2. 雙手看著深層特徵，試圖還原「整張」原始超音波
        pred_imgs = self.decoder(latent)
        
        return pred_imgs, mask_bool

# ==========================================
# 測試區塊 
# ==========================================
if __name__ == "__main__":
    print("🚀 啟動 Foundation Model: Swin-SimMIM 產線單元測試...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = ABUS_3D_Swin_SimMIM(img_size=(64, 64, 64)).to(device)
    dummy_imgs = torch.randn(2, 1, 64, 64, 64).to(device)
    
    pred_imgs, mask_bool = model(dummy_imgs, mask_ratio=0.60)
    
    print(f"📦 輸入影像: {dummy_imgs.shape}")
    print(f"🎯 重建影像: {pred_imgs.shape}")
    print(f"🧩 遮罩狀態 (Mask True Ratio): {(~mask_bool).float().mean().item():.2f} (預期約 0.60)")
    print("✅ Swin-SimMIM 產線閉環成功！準備進入極簡訓練迴圈。")