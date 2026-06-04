import torch
import torch.nn as nn
import torch.nn.functional as F

# 載入現有的 Encoder
from models.model_convnext_v2_3d import ConvNeXtV2_3D_Encoder
from models.model_swin_encoder import ABUS_3D_SwinEncoder

# ==========================================
# 📐 移植自 LeJEPA 的防坍塌黑魔法
# ==========================================
def SIGReg(x, global_step, num_slices=256):
    """
    強迫高維特徵符合各向同性高斯分佈 (Isotropic Gaussian)，防止特徵坍塌成常數。
    x 的形狀預期為 [Batch * N, Channel]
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
# 🌉 神經橋樑
# ==========================================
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
# 🚀 終極雙核預訓練大腦 (Asymmetric Co-Learning)
# ==========================================
class ConvNeXt_SwinJEPA_Alignment(nn.Module):
    def __init__(self, img_size=(64, 64, 64), in_chans=1, cnn_dims=[96, 192, 384, 768], jepa_embed_dim=48):
        super().__init__()
        self.img_size = img_size
        
        # 1. 👦 Student (ConvNeXt-V2)
        self.student_encoder = ConvNeXtV2_3D_Encoder(in_chans=in_chans, dims=cnn_dims)
        
        # 2. 🧑‍🏫 Teacher (Swin-JEPA)
        self.teacher_encoder = ABUS_3D_SwinEncoder(img_size=img_size, in_chans=in_chans, embed_dim=jepa_embed_dim)
        
        # 解凍老師
        for param in self.teacher_encoder.parameters():
            param.requires_grad = True
            
        # ==========================================
        # 🛡️ 系統安全鎖：自動維度偵測 (Auto-Dimension Detection)
        # ==========================================
        # 發送一個形狀為 [1, in_chans, D, H, W] 的全 0 假張量給老師，測試它的真實輸出維度
        with torch.no_grad():
            dummy_input = torch.zeros(1, in_chans, *img_size)
            dummy_feats = self.teacher_encoder(dummy_input, extract_features=True)
            # 動態抓取老師最深層特徵的通道數 (Channel Dimension)
            teacher_deepest_dim = dummy_feats[-1].shape[1] 
            
        print(f"🌉 [神經橋樑建立] 自動偵測到老師輸出維度為 {teacher_deepest_dim}，準備對接 CNN 的 {cnn_dims[-1]} 維！")

        # 3. 建造絕對吻合的神經橋樑
        self.bridge = AlignmentBridge(cnn_dim=cnn_dims[-1], jepa_dim=teacher_deepest_dim)
        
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

    def forward(self, img_noisy, img_clean, global_step=0, mask_ratio=0.6, lambda_sigreg=0.5):
        B, C, D, H, W = img_noisy.shape
        device = img_noisy.device

        mask_grid = self.generate_1_4_mask(batch_size=B, device=device, mask_ratio=mask_ratio)

        # ==========================================
        # 1. 提取特徵 (允許老師計算梯度)
        # ==========================================
        # 🧑‍🏫 老師看純淨圖 
        teacher_feats = self.teacher_encoder(img_clean, extract_features=True)
        # 💡 [重大修正]：拔掉 .detach()！讓 align_loss 可以更新老師，讓老師知道學生在想什麼
        target_feat = teacher_feats[-1] 
            
        # 👦 學生看雜訊圖與遮罩
        student_feats = self.student_encoder(img_noisy, mask=mask_grid, extract_features=True)
        pred_feat_raw = student_feats[-1] 
        pred_feat_proj = self.bridge(pred_feat_raw) 
        
        # ==========================================
        # 2. 空間維度對齊與攤平
        # ==========================================
        target_size = target_feat.shape[2:] 
        mask_grid_float = mask_grid.unsqueeze(1).float()
        mask_down = F.interpolate(mask_grid_float, size=target_size, mode='nearest')
        
        pred_flat = pred_feat_proj.view(B, pred_feat_proj.size(1), -1)      # [B, C, N]
        target_flat = target_feat.view(B, target_feat.size(1), -1)          # [B, C, N]
        mask_flat = mask_down.view(B, 1, -1).squeeze(1)                     # [B, N]
        
        # ==========================================
        # 3. 計算雙重 Loss ⚔️
        # ==========================================
        
        # 🎯 Loss A: Alignment Loss (學生向老師靠攏)
        cos_sim = F.cosine_similarity(pred_flat, target_flat, dim=1) 
        loss_per_pixel = 1.0 - cos_sim
        valid_pixels = mask_flat.sum() + 1e-8
        align_loss = (loss_per_pixel * mask_flat).sum() / valid_pixels

        # 🛡️ Loss B: SIGReg (防止宇宙坍塌)
        # 取出所有老師產生的特徵 (不論有沒有被 Mask)，重塑為 [Batch*N, Channel]
        target_all_flat = target_feat.permute(0, 2, 3, 4, 1).reshape(-1, target_feat.size(1))
        sigreg_loss = SIGReg(target_all_flat, global_step=global_step)

        # 最終合併
        total_loss = align_loss + lambda_sigreg * sigreg_loss

        # 回傳 total_loss 供優化器 step，同時回傳個別 loss 方便你 wandb 監控
        return total_loss, align_loss, sigreg_loss