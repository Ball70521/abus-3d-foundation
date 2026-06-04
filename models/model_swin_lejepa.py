import torch
import torch.nn as nn
import torch.nn.functional as F

from models.model_swin_encoder import ABUS_3D_SwinEncoder

# ==========================================
# 📐 論文 Algorithm 1: SIGReg 數學核心
# ==========================================
def SIGReg(x, global_step, num_slices=256):
    """
    將高維特徵隨機投影，並強迫其符合各向同性高斯分佈 (Isotropic Gaussian)。
    """
    dev = dict(device=x.device)
    
    g = torch.Generator(device=x.device)
    g.manual_seed(int(global_step))
    
    proj_shape = (x.size(1), num_slices)
    A = torch.randn(proj_shape, generator=g, **dev)
    A /= A.norm(p=2, dim=0)
    
    t = torch.linspace(-5, 5, 17, **dev)
    exp_f = torch.exp(-0.5 * t**2)
    
    x_t = (x @ A).unsqueeze(2) * t 
    ecf = (1j * x_t).exp().mean(0) 
    
    err = (ecf - exp_f).abs().square().mul(exp_f)
    N = x.size(0)
    T_stat = torch.trapz(err, t, dim=1) * N
    
    return T_stat.mean() 


# ==========================================
# 🚀 論文 Algorithm 2: D-JEPA 網路架構 (去噪完全體)
# ==========================================
class ABUS_3D_Swin_LeJEPA(nn.Module):
    def __init__(self, img_size=(64, 64, 64), patch_size=(4, 4, 4), in_channels=1, embed_dim=48):
        # 💡 __init__ 保持原樣，不需要加入 imgs_clean
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.encoder = ABUS_3D_SwinEncoder(img_size=img_size, in_chans=in_channels, embed_dim=embed_dim)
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

    # 💡 乾淨的圖 (imgs_clean) 作為參數在這裡傳入
    def forward(self, imgs_noisy, imgs_clean=None, global_step=0, mask_ratio=0.60, lambd=0.5):
        device = imgs_noisy.device
        batch_size = imgs_noisy.shape[0]

        mask_grid = self.generate_random_mask(batch_size, device, mask_ratio)
        mask_upsampled = F.interpolate(mask_grid, size=self.img_size, mode='nearest')
        
        # 1. 製作 Context View：又髒又破的考卷
        masked_imgs = imgs_noisy * (1.0 - mask_upsampled) + self.mask_token * mask_upsampled

        # 2. 準備 Target View：完美的標準答案
        # 💡 如果有傳入乾淨的圖，目標特徵就從乾淨圖中萃取！否則退回標準 LeJEPA
        target_imgs = imgs_clean if imgs_clean is not None else imgs_noisy

        # ==========================================
        # 🧠 取得特徵並計算 Loss
        # ==========================================
        clean_feat = self.encoder(target_imgs, extract_features=False)
        masked_feat = self.encoder(masked_imgs, extract_features=False)

        B, C, D, H, W = clean_feat.shape
        clean_feat_flat = clean_feat.permute(0, 2, 3, 4, 1).reshape(-1, C)
        masked_feat_flat = masked_feat.permute(0, 2, 3, 4, 1).reshape(-1, C)

        # 🎯 Loss 1 (Sim): 強迫帶雜訊的殘缺特徵，去逼近完美的乾淨特徵 (DAE 去噪在此發生)
        sim_loss = (clean_feat_flat - masked_feat_flat).square().mean()

        # 🎯 Loss 2 (SIGReg): 強迫特徵散開成高斯分佈，防止模型學到全 0 的捷徑
        sigreg_loss = SIGReg(clean_feat_flat, global_step=global_step)

        # 最終組合
        loss = (1.0 - lambd) * sim_loss + lambd * sigreg_loss

        return loss, masked_feat, mask_grid