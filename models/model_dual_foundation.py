import torch
import torch.nn as nn
import torch.nn.functional as F

# 載入現有模組
from models.model_convnext_v2_3d import ConvNeXtV2_3D_Encoder
from models.model_swin_encoder import ABUS_3D_SwinEncoder

# ==========================================
# 📐 防坍塌黑魔法
# ==========================================
def SIGReg(x, global_step, num_slices=256):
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

class AlignmentBridge(nn.Module):
    def __init__(self, cnn_dim=768, jepa_dim=384):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Conv3d(cnn_dim, jepa_dim, kernel_size=1, bias=False),
            nn.BatchNorm3d(jepa_dim), 
            nn.GELU(),
            nn.Conv3d(jepa_dim, jepa_dim, kernel_size=1, bias=False)
        )
    def forward(self, cnn_feat):
        return self.projector(cnn_feat)

# ==========================================
# 🚀 終極雙目標預訓練大腦 (Dual-Objective Foundation)
# ==========================================
class ConvNeXt_Dual_Foundation(nn.Module):
    def __init__(self, img_size=(64, 64, 64), in_chans=1, cnn_dims=[96, 192, 384, 768], jepa_embed_dim=48):
        super().__init__()
        self.img_size = img_size
        
        # 1. 👦 Student (負責解題)
        self.student_encoder = ConvNeXtV2_3D_Encoder(in_chans=in_chans, dims=cnn_dims)
        
        # 2. 🧑‍🏫 Teacher (負責給大局觀答案)
        self.teacher_encoder = ABUS_3D_SwinEncoder(img_size=img_size, in_chans=in_chans, embed_dim=jepa_embed_dim)
        for param in self.teacher_encoder.parameters():
            param.requires_grad = True # 解凍老師，讓他們一起學
            
        # --- 自動維度偵測 ---
        with torch.no_grad():
            dummy_input = torch.zeros(1, in_chans, *img_size)
            dummy_feats = self.teacher_encoder(dummy_input, extract_features=True)
            teacher_deepest_dim = dummy_feats[-1].shape[1] 
            
        print(f"🌉 [雙目標兵工廠] 神經橋樑建立：Teacher({teacher_deepest_dim}維) <--> Student({cnn_dims[-1]}維)")
        
        # 3. 神經橋樑 (對齊用)
        self.bridge = AlignmentBridge(cnn_dim=cnn_dims[-1], jepa_dim=teacher_deepest_dim)

        # 4. 🎨 像素畫家 DAE Decoder (重建用)
        # 負責把 Student 最深層的特徵 (例如 768 維) 一路放大回原圖大小 (in_chans)
        final_dim = cnn_dims[-1]
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(final_dim, final_dim // 2, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(final_dim // 2, final_dim // 4, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(final_dim // 4, final_dim // 8, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(final_dim // 8, in_chans, kernel_size=4, stride=4)
        )

    def generate_1_4_mask(self, batch_size, device, mask_ratio):
        D, H, W = self.img_size
        fD, fH, fW = D // 4, H // 4, W // 4
        num_patches = fD * fH * fW
        num_mask = int(num_patches * mask_ratio)
        mask = torch.zeros(batch_size, num_patches, device=device, dtype=torch.bool)
        for i in range(batch_size):
            idx = torch.randperm(num_patches, device=device)[:num_mask]
            mask[i, idx] = True
        return mask.view(batch_size, fD, fH, fW)

    def forward(self, img_noisy, img_clean, global_step=0, mask_ratio=0.6, lambda_align=1.0, lambda_sigreg=0.5, lambda_recon=1.0):
        B, C, D, H, W = img_noisy.shape
        device = img_noisy.device
        mask_grid = self.generate_1_4_mask(batch_size=B, device=device, mask_ratio=mask_ratio)

        # ==========================================
        # 🛡️ 特徵萃取階段
        # ==========================================
        teacher_feats = self.teacher_encoder(img_clean, extract_features=True)
        target_feat = teacher_feats[-1] 
            
        student_feats = self.student_encoder(img_noisy, mask=mask_grid, extract_features=True)
        student_latent = student_feats[-1] 
        
        # ==========================================
        # ⚔️ 任務 A: 特徵對齊 (JEPA)
        # ==========================================
        pred_feat_proj = self.bridge(student_latent) 
        
        target_size = target_feat.shape[2:] 
        mask_grid_float = mask_grid.unsqueeze(1).float()
        mask_down = F.interpolate(mask_grid_float, size=target_size, mode='nearest')
        
        pred_flat = pred_feat_proj.view(B, pred_feat_proj.size(1), -1)
        target_flat = target_feat.view(B, target_feat.size(1), -1)
        mask_flat = mask_down.view(B, 1, -1).squeeze(1)
        
        cos_sim = F.cosine_similarity(pred_flat, target_flat, dim=1) 
        loss_per_pixel = 1.0 - cos_sim
        valid_pixels = mask_flat.sum() + 1e-8
        align_loss = (loss_per_pixel * mask_flat).sum() / valid_pixels

        target_all_flat = target_feat.permute(0, 2, 3, 4, 1).reshape(-1, target_feat.size(1))
        sigreg_loss = SIGReg(target_all_flat, global_step=global_step)

        # ==========================================
        # ⚔️ 任務 B: 像素重建 (DAE)
        # ==========================================
        # 讓學生把腦袋裡的特徵畫出來，跟乾淨原圖比對
        x_rec = self.decoder(student_latent)
        recon_loss = F.l1_loss(x_rec, img_clean)

        # ==========================================
        # ⚖️ Loss 大一統結算
        # ==========================================
        total_loss = (lambda_align * align_loss) + (lambda_sigreg * sigreg_loss) + (lambda_recon * recon_loss)

        return total_loss, align_loss, sigreg_loss, recon_loss