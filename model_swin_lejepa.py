import torch
import torch.nn as nn
import torch.nn.functional as F

from model_swin_encoder import ABUS_3D_SwinEncoder

# ==========================================
# 📐 論文 Algorithm 1: SIGReg 數學核心
# ==========================================
def SIGReg(x, global_step, num_slices=256):
    """
    將高維特徵隨機投影，並強迫其符合各向同性高斯分佈 (Isotropic Gaussian)。
    x: 輸入特徵矩陣 (N, K)
    global_step: 用來確保多 GPU 之間的隨機投影矩陣 A 是一致的
    """
    dev = dict(device=x.device)
    
    # 建立隨機生成器，並以 global_step 作為種子 (對齊論文 slice sampling)
    g = torch.Generator(device=x.device)
    g.manual_seed(int(global_step))
    
    # 產生隨機投影矩陣 A 並做 L2 正規化
    proj_shape = (x.size(1), num_slices)
    A = torch.randn(proj_shape, generator=g, **dev)
    A /= A.norm(p=2, dim=0)
    
    # Epps-Pulley 檢定的積分點 (Integration points)
    t = torch.linspace(-5, 5, 17, **dev)
    
    # 理論上的常態分佈特徵函數 (Theoretical CF)
    exp_f = torch.exp(-0.5 * t**2)
    
    # 經驗特徵函數 (Empirical CF)
    x_t = (x @ A).unsqueeze(2) * t  # 形狀: (N, num_slices, 17)
    ecf = (1j * x_t).exp().mean(0)  # 使用複數 exponential 計算 CF
    
    # 💡 論文提到單機多卡 (DDP) 需要 all_reduce，但在 DataParallel 下可省略，
    # 這裡我們保持簡潔，直接計算該 batch 內的統計量
    
    # 計算加權 L2 距離 (Weighted L2 distance)
    err = (ecf - exp_f).abs().square().mul(exp_f)
    N = x.size(0)
    
    # 梯形積分 (Trapezoidal integration)
    T_stat = torch.trapz(err, t, dim=1) * N
    
    return T_stat.mean() # 回傳 SIGReg Loss 純量


# ==========================================
# 🚀 論文 Algorithm 2: LeJEPA 網路架構
# ==========================================
class ABUS_3D_Swin_LeJEPA(nn.Module):
    def __init__(self, img_size=(64, 64, 64), patch_size=(4, 4, 4), in_channels=1, embed_dim=48):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
        # 🌟 1. 唯一編碼器 (Single Encoder) - 徹底移除 Teacher 與 EMA！
        self.encoder = ABUS_3D_SwinEncoder(img_size=img_size, in_chans=in_channels, embed_dim=embed_dim)
        
        # 🌟 2. 遮蔽標記 (Mask Token)
        self.mask_token = nn.Parameter(torch.zeros(1, in_channels, 1, 1, 1))

    def generate_random_mask(self, batch_size, device, mask_ratio):
        d, h, w = [s // p for s, p in zip(self.img_size, self.patch_size)]
        num_patches = d * h * w
        num_mask = int(mask_ratio * num_patches)

        mask = torch.zeros(batch_size, num_patches, device=device)
        for i in range(batch_size):
            mask_idx = torch.randperm(num_patches, device=device)[:num_mask]
            mask[i, mask_idx] = 1.0
            
        mask = mask.view(batch_size, 1, d, h, w)
        return mask

    def forward(self, imgs, global_step, mask_ratio=0.60, lambd=0.5):
        """
        lambd: 平衡預測誤差與 SIGReg 的超參數 (論文推薦值為 0.5)
        global_step: 訓練步數，傳遞給 SIGReg 確保隨機投影穩定
        """
        device = imgs.device
        batch_size = imgs.shape[0]

        # 1. 產生遮蔽圖 (對齊我們原本的 MIM 邏輯)
        mask_grid = self.generate_random_mask(batch_size, device, mask_ratio)
        mask_upsampled = F.interpolate(mask_grid, size=self.img_size, mode='nearest')
        masked_imgs = imgs * (1.0 - mask_upsampled) + self.mask_token * mask_upsampled

        # ==========================================
        # 🧠 取得特徵 (對應論文 Algorithm 2 的 g_emb 與 a_emb)
        # ==========================================
        # g_emb: Global View (乾淨無遮蔽的原圖特徵)
        clean_feat = self.encoder(imgs, extract_features=False)
        
        # a_emb: Augmented View (被遮蔽的圖的特徵)
        masked_feat = self.encoder(masked_imgs, extract_features=False)

        # 把 3D 空間攤平，準備算數學統計量
        B, C, D, H, W = clean_feat.shape
        clean_feat_flat = clean_feat.permute(0, 2, 3, 4, 1).reshape(-1, C)
        masked_feat_flat = masked_feat.permute(0, 2, 3, 4, 1).reshape(-1, C)

        # ==========================================
        # 🎯 計算 LeJEPA 雙重 Loss
        # ==========================================
        # 1. Similarity Loss (sim): 強迫遮蔽特徵去逼近完整特徵
        sim_loss = (clean_feat_flat - masked_feat_flat).square().mean()

        # 2. SIGReg Loss: 防止特徵崩塌，強迫其形成高斯分佈 (論文中套用於 a_emb)
        sigreg_loss = SIGReg(masked_feat_flat, global_step=global_step)

        # ⚖️ 最終組合 (對應論文最後一行: (1 - lambd) * sim + lambd * sigreg)
        loss = (1.0 - lambd) * sim_loss + lambd * sigreg_loss

        return loss, masked_feat, mask_grid