import torch
import torch.nn as nn
import torch.nn.functional as F
from model_encoder import ABUS_3D_Encoder  # 💡 確保你有這個檔案

# ==========================================
# 🧠 MAE Decoder (還原 Patch 像素)
# ==========================================
class ABUS_3D_Decoder(nn.Module):
    def __init__(self, embed_dim=768, decoder_embed_dim=384, depth=4, num_heads=6, 
                 patch_size=(4, 4, 4), in_chans=1, img_size=(128, 128, 128)):
        super().__init__()
        self.patch_size = patch_size
        self.img_size = img_size
        
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        
        num_patches_d = img_size[0] // patch_size[0]
        num_patches_h = img_size[1] // patch_size[1]
        num_patches_w = img_size[2] // patch_size[2]
        self.num_patches = num_patches_d * num_patches_h * num_patches_w
        
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, decoder_embed_dim))
        
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_embed_dim, nhead=num_heads, 
            dim_feedforward=decoder_embed_dim * 4, activation="gelu", 
            batch_first=True, norm_first=True
        )
        self.decoder_blocks = nn.TransformerEncoder(decoder_layer, num_layers=depth)
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size[0] * patch_size[1] * patch_size[2] * in_chans, bias=True)

    def forward(self, x, ids_restore):
        x = self.decoder_embed(x)
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1)
        x = x + self.decoder_pos_embed
        x = self.decoder_blocks(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x[:, 1:, :])
        return x

# ==========================================
# 🚀 頂層架構：純淨版 ViT-MAE
# ==========================================
class ABUS_3D_ViT_MAE(nn.Module):
    def __init__(self, img_size=(128, 128, 128), patch_size=(4, 4, 4), in_chans=1):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        
        # 1. 載入編解碼器
        self.encoder = ABUS_3D_Encoder(img_size=img_size, patch_size=patch_size)
        self.decoder = ABUS_3D_Decoder(
            embed_dim=768, 
            patch_size=patch_size,
            img_size=img_size,
            in_chans=in_chans
        )

    def unpatchify(self, x):
        """
        💡 將 ViT 的 1D 序列摺疊回真正的 3D 空間 (B, C, D, H, W)
        """
        B = x.shape[0]
        pd, ph, pw = self.patch_size
        gd = self.img_size[0] // pd
        gh = self.img_size[1] // ph
        gw = self.img_size[2] // pw
        c = self.in_chans

        x = x.reshape(B, gd, gh, gw, pd, ph, pw, c)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6) # (B, C, gd, pd, gh, ph, gw, pw)
        x = x.reshape(B, c, self.img_size[0], self.img_size[1], self.img_size[2])
        return x

    def forward_loss(self, target_imgs, pred, mask_bool):
        """
        💡 原版 MAE 邏輯：直接對比預測像素與目標像素
        """
        # 依然使用 L1 Loss 來保證重建的銳利度 (MAE 論文推薦 MSE，但醫學影像 L1 通常較穩)
        loss = F.l1_loss(pred, target_imgs, reduction='none')
        
        # MAE 只計算被遮蔽區域的 Loss (假設 mask_bool 中 1 代表被遮蔽)
        target_mask = mask_bool.float()
        loss = loss * target_mask
        
        return loss.sum() / (target_mask.sum() + 1e-5)

    def forward(self, imgs, target_imgs=None, mask_ratio=0.75):
        """
        💡 彈性設計：
        如果傳入 target_imgs，就會算 DAE (拿髒圖預測乾淨圖)。
        如果沒傳 target_imgs，就是純 MAE (拿原圖預測原圖)。
        """
        if target_imgs is None:
            target_imgs = imgs

        # 1. 進入 ViT Encoder (只看未遮蔽的 Patch)
        x_encoded, mask, ids_restore = self.encoder(imgs, mask_ratio=mask_ratio)
        
        # 2. 進入 ViT Decoder (補上 Mask Token 預測所有 Patch)
        pred_pixels = self.decoder(x_encoded, ids_restore)
        
        # 3. 摺疊回 3D 空間 (Unpatchify)
        pred_imgs = self.unpatchify(pred_pixels)
        
        # 4. 把 1D Mask 也還原成 3D 的 Mask 張量 (1 代表被遮住)
        B = imgs.shape[0]
        gd = self.img_size[0] // self.patch_size[0]
        gh = self.img_size[1] // self.patch_size[1]
        gw = self.img_size[2] // self.patch_size[2]
        
        mask_grid = mask.view(B, 1, gd, gh, gw)
        mask_bool = F.interpolate(mask_grid.float(), size=self.img_size, mode='nearest').bool()
        
        # 5. 計算純粹的像素還原 Loss
        loss = self.forward_loss(target_imgs, pred_imgs, mask_bool)
        
        return loss, pred_imgs, mask_bool


if __name__ == "__main__":
    print("🚀 啟動 Pure ViT-MAE 模組測試...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ABUS_3D_ViT_MAE(img_size=(128, 128, 128), patch_size=(4, 4, 4)).to(device)
    dummy_imgs = torch.randn(2, 1, 128, 128, 128).to(device)
    
    loss, pred, mask_bool = model(dummy_imgs, mask_ratio=0.75)
    print(f"📦 Unpatchify 輸出影像形狀: {pred.shape}")
    print(f"🔥 Recon Loss (純像素還原): {loss.item():.4f}")
    print("✅ ViT-MAE 成功封裝！代碼變得非常乾淨！")