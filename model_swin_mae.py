import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets.swin_unetr import SwinTransformer

# ==========================================
# 💡 學長特調 Step 1-A：3D 高斯模糊 (低通濾波，抹平散斑雜訊)
# ==========================================
class GaussianBlur3D(nn.Module):
    """
    3D 高斯模糊濾鏡 (無需訓練權重，純數學運算)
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
        # 使用 depthwise convolution 進行高速 3D 模糊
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
# 🧠 MAE Encoder (魔改版 SwinTransformer)
# ==========================================
class ABUS_SwinMAE_Encoder(SwinTransformer):
    """
    繼承 MONAI 官方的 SwinTransformer，並魔改加入 MAE 預訓練機制。
    """
    def __init__(self, img_size=(32, 128, 128), patch_size=(4, 4, 4), in_chans=1, embed_dim=48, depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24), *args, **kwargs):
        # 初始化 MONAI 官方的 Swin
        super().__init__(
            in_chans=in_chans,
            embed_dim=embed_dim,
            window_size=(7, 7, 7),
            patch_size=patch_size,
            depths=depths,       # 💡 定義 4 個階段各自的 Transformer Block 層數
            num_heads=num_heads, # 💡 定義 4 個階段各自的 Multi-head Attention 數量
            *args, **kwargs
        )
        
        # 💡 魔改 1：新增可學習的 Mask Token
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim, 1, 1, 1))
        
        # 💡 魔改 2：新增 3D 絕對位置編碼 (APE)
        self.grid_size = (
            img_size[0] // patch_size[0], 
            img_size[1] // patch_size[1], 
            img_size[2] // patch_size[2]
        )
        self.absolute_pos_embed = nn.Parameter(
            torch.zeros(1, embed_dim, self.grid_size[0], self.grid_size[1], self.grid_size[2])
        )
        
        # 參數初始化
        nn.init.trunc_normal_(self.mask_token, std=.02)
        nn.init.trunc_normal_(self.absolute_pos_embed, std=.02)

    def generate_3d_mask(self, B, D, H, W, mask_ratio, device):
        """
        💡 升級版：真 3D 隨機遮罩 (True 3D Random Masking)
        讓模型在真正的 3D 空間中尋找解剖學線索，而非依賴相鄰切片作弊。
        """
        N_3d = D * H * W # 計算 3D 空間的總 Token 數
        num_mask = int(N_3d * mask_ratio)
        
        # 在 3D 空間中產生完全隨機的雜訊
        noise = torch.rand(B, N_3d, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        # 產生遮罩 (0為被遮蔽，1為保留)
        mask_1d = torch.ones([B, N_3d], device=device)
        mask_1d[:, :num_mask] = 0
        mask_1d = torch.gather(mask_1d, dim=1, index=ids_restore)
        
        # 變形回 3D 特徵圖的形狀
        mask_3d = mask_1d.view(B, 1, D, H, W)
        
        return mask_3d.bool()

    def forward_encoder(self, x, mask_ratio=0.75):
        """
        攔截並覆寫原版的特徵提取流程
        """
        # 1. 通過原版的 Patch Embedding
        x = self.patch_embed(x)
        if isinstance(x, tuple):
            x = x[0]
            
        B, C, D, H, W = x.shape
        
        # 2. 注入絕對位置編碼
        x = x + self.absolute_pos_embed
        
        # 3. 產生 True 3D Mask 並進行替換
        mask_bool = self.generate_3d_mask(B, D, H, W, mask_ratio, x.device)
        mask_tokens = self.mask_token.expand(B, -1, D, H, W)
        x_masked = torch.where(mask_bool, x, mask_tokens)
        
        # 4. 依序通過 MONAI 內建的 4 個 Stages
        if hasattr(self, "pos_drop"):
            x_masked = self.pos_drop(x_masked)
            
        x0 = x_masked.contiguous() # 💡 確保記憶體連續
        
        # 💡 修正：因為 layersX 是 ModuleList，必須用 [0] 取出真正的 BasicLayer
        x1 = self.layers1[0](x0)
        x2 = self.layers2[0](x1.contiguous())
        x3 = self.layers3[0](x2.contiguous())
        x4 = self.layers4[0](x3.contiguous())
        
        # 收集特徵金字塔 (從小尺度到大尺度)
        hidden_states_out = [x0, x1, x2, x3, x4]
            
        return hidden_states_out, mask_bool

# ==========================================
# 🛠️ MAE Decoder 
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
# 🚀 頂層架構 (ABUS_3D_SwinMAE)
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


# ==========================================
# 整合測試區塊
# ==========================================
if __name__ == "__main__":
    print("🚀 啟動 Foundation Model V3+Enhanced: 濾噪強化邊緣產線測試...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 測試完整產線
    model = ABUS_3D_SwinMAE(img_size=(64, 64, 64)).to(device)
    dummy_imgs = torch.randn(2, 1, 64, 64, 64).to(device)
    
    loss, pred, mask_bool = model(dummy_imgs, mask_ratio=0.75)
    
    print(f"📦 輸入影像形狀: {dummy_imgs.shape}")
    print(f"🎯 預測輸出形狀: {pred.shape}")
    print(f"🧩 保留的 Token 比例: {mask_bool.float().mean().item():.2f} (預期約 0.25)")
    print(f"🔥 Recon Loss (強化邊緣還原): {loss.item():.4f}")
    print("✅ 單一檔案 model_swin_mae.py 整合完畢！學長的濾噪強化外掛已成功內化！")