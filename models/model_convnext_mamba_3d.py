import torch
import torch.nn as nn
from mamba_ssm import Mamba

from models.model_convnext_v2_3d import ConvNeXtV2Block_3D, LayerNorm3d

class VisionMamba3DBlock(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.norm = LayerNorm3d(dim, eps=1e-6, data_format="channels_last")

       

        self.mamba_d_fwd = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)

        self.mamba_d_rev = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)

       

        self.mamba_h_fwd = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)

        self.mamba_h_rev = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)

       

        self.mamba_w_fwd = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)

        self.mamba_w_rev = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)



        self.fusion_proj = nn.Conv3d(dim * 3, dim, kernel_size=1)



    def forward(self, x):

        residual = x

        B, C, D, H, W = x.shape

       

        # 通道重排與正規化

        x = x.permute(0, 2, 3, 4, 1) # [B, D, H, W, C]

        x = self.norm(x)

       

        # 🚀 Z 軸掃描

        x_flat_d = x.reshape(B, -1, C)

        out_d_fwd = self.mamba_d_fwd(x_flat_d)

        out_d_rev = self.mamba_d_rev(x_flat_d.flip(dims=[1])).flip(dims=[1])

        out_d = (out_d_fwd + out_d_rev).reshape(B, D, H, W, C).permute(0, 4, 1, 2, 3) # 轉回 [B, C, D, H, W]



        # 🚀 Y 軸掃描

        x_h = x.permute(0, 2, 1, 3, 4)

        x_flat_h = x_h.reshape(B, -1, C)

        out_h_fwd = self.mamba_h_fwd(x_flat_h)

        out_h_rev = self.mamba_h_rev(x_flat_h.flip(dims=[1])).flip(dims=[1])

        out_h = (out_h_fwd + out_h_rev).reshape(B, H, D, W, C).permute(0, 4, 2, 1, 3) # 轉回 [B, C, D, H, W]



        # 🚀 X 軸掃描

        x_w = x.permute(0, 3, 1, 2, 4)

        x_flat_w = x_w.reshape(B, -1, C)

        out_w_fwd = self.mamba_w_fwd(x_flat_w)

        out_w_rev = self.mamba_w_rev(x_flat_w.flip(dims=[1])).flip(dims=[1])

        out_w = (out_w_fwd + out_w_rev).reshape(B, W, D, H, C).permute(0, 4, 2, 3, 1) # 轉回 [B, C, D, H, W]



        out_cat = torch.cat([out_d, out_h, out_w], dim=1) # [B, C*3, D, H, W]

        out_mamba = self.fusion_proj(out_cat)

       

        return residual + out_mamba 

# ==========================================
# 🎯 V3.4 雙軌融合橋樑：通道-空間注意力機制
# ==========================================
class DualBranchFusion3D(nn.Module):
    """
    🛡️ V3.5 修復版：純粹的注意力注入 (Pure Attention Injection)
    Mamba 降級為純雷達，絕對不將其模糊的特徵拼接入主線。
    """
    def __init__(self, dim):
        super().__init__()
        # 空間注意力：尋找腫瘤位置
        self.spatial_conv = nn.Sequential(
            nn.Conv3d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )
        # 通道注意力：尋找重要特徵圖
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(dim, dim // 4, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv3d(dim // 4, dim, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        self.smooth = nn.Conv3d(dim, dim, kernel_size=1)

    def forward(self, x_cnn, x_mamba):
        mamba_max, _ = torch.max(x_mamba, dim=1, keepdim=True)
        mamba_avg = torch.mean(x_mamba, dim=1, keepdim=True)
        mamba_spatial = torch.cat([mamba_max, mamba_avg], dim=1)
        
        spatial_weight = self.spatial_conv(mamba_spatial)
        channel_weight = self.channel_gate(x_mamba)
        
        x_cnn_gated = x_cnn * spatial_weight
        x_cnn_gated = x_cnn_gated * channel_weight

        out = x_cnn + self.smooth(x_cnn_gated)
        
        return out

class GatedFusion3D(nn.Module):
    """
    動態門控融合：讓模型逐像素 (Pixel-wise) 決定該相信 CNN 還是 Mamba。
    alpha 越接近 1，越相信 CNN (需要銳利邊界)；
    alpha 越接近 0，越相信 Mamba (需要全局填補)。
    """
    def __init__(self, dim):
        super().__init__()
        # 透過 1x1x1 卷積計算 alpha 權重矩陣
        self.gate = nn.Sequential(
            nn.Conv3d(dim * 2, dim, kernel_size=1, bias=True),
            nn.Sigmoid() # 將權重壓縮到 0 ~ 1 之間
        )
        self.proj = nn.Sequential(
            nn.Conv3d(dim, dim, kernel_size=1, bias=False),
            LayerNorm3d(dim, data_format="channels_first")
        )

    def forward(self, x_cnn, x_mamba):
        # 將兩者拼接，讓網路觀察兩邊的差異
        concat_features = torch.cat([x_cnn, x_mamba], dim=1)
        
        # 計算門控矩陣 alpha (形狀為 [B, C, D, H, W])
        alpha = self.gate(concat_features)
        
        # 軟性融合 (Soft Fusion)
        fused = alpha * x_cnn + (1 - alpha) * x_mamba
        
        return self.proj(fused)

# ==========================================
# 🧬 V3.5 主從式外掛大腦：ConvNeXt_V2_with_Mamba
# (以 CNN 為主體，Stage 2 外掛 Mamba 輔助)
# ==========================================
class ConvNeXt_Mamba_3D_Encoder(nn.Module):
    def __init__(self, in_chans=1, depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], 
                 mamba_stage=2, fusion_type="channel_spatial"):
        super().__init__()
        self.mamba_stage = mamba_stage
        self.downsample_layers = nn.ModuleList()
        self.stages_cnn = nn.ModuleList()
        
        # 基礎 Stem 與下採樣
        stem = nn.Sequential(
            nn.Conv3d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm3d(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(
                LayerNorm3d(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv3d(dims[i], dims[i+1], kernel_size=2, stride=2),
            ))

        # 動態建立 4 個 CNN 主線 Stage
        for i in range(4):
            self.stages_cnn.append(nn.Sequential(
                *[ConvNeXtV2Block_3D(dim=dims[i]) for _ in range(depths[i])]
            ))

        # ⚔️ 根據設定，將 Mamba 外掛與融合器部署到指定 Stage
        print(f"🔧 實驗配置：Mamba 外掛於 Stage {mamba_stage} | 融合機制：{fusion_type}")
        self.mamba_branch = nn.Sequential(
            *[VisionMamba3DBlock(dim=dims[mamba_stage]) for _ in range(depths[mamba_stage])]
        )
        
        if fusion_type == "channel_spatial":
            self.fusion_block = DualBranchFusion3D(dim=dims[mamba_stage])
        elif fusion_type == "gated":
            self.fusion_block = GatedFusion3D(dim=dims[mamba_stage])
        else:
            raise ValueError("fusion_type 必須是 'channel_spatial' 或 'gated'")

        self.norm = LayerNorm3d(dims[-1], eps=1e-6, data_format="channels_first")
        self.mask_token = nn.Parameter(torch.zeros(1, dims[0], 1, 1, 1))

    def forward(self, x, mask=None, extract_features=True):
        features = []
        
        # 1. 通過 Stem 變成 Patch
        x = self.downsample_layers[0](x)
        
        # 💡 [關鍵修復] 啟動 Mask Token 替換機制
        if mask is not None:
            B, C, D, H, W = x.shape
            mask_bool = mask.unsqueeze(1).bool() 
            mask_tokens = self.mask_token.expand(B, -1, D, H, W)
            x = torch.where(mask_bool, mask_tokens, x)
        
        # 把 Stage 0 (CNN) 的特徵加進去
        x_cnn_0 = self.stages_cnn[0](x)
        if self.mamba_stage == 0:
            x_mamba_0 = self.mamba_branch(x_cnn_0) # 注意這裡的輸入邏輯依據您的設計
            x = self.fusion_block(x_cnn_0, x_mamba_0)
        else:
            x = x_cnn_0
        features.append(x)
        for i in range(1, 4):
            x = self.downsample_layers[i](x)
            x_cnn = self.stages_cnn[i](x)
            
            if self.mamba_stage == -1:
                x = x_cnn
            else:
                if i == self.mamba_stage:
                    x_mamba = self.mamba_branch(x)
                    x = self.fusion_block(x_cnn, x_mamba)
                else:
                    x = x_cnn 
            features.append(x)

        if extract_features:
            return features
        return self.norm(features[-1])

class ConvNeXtMamba_SimMIM_Wrapper(nn.Module):
    """💡 [修復版] 採用與 V2 相同的 4 層 DAE 漸進式解碼器"""
    def __init__(self, encoder, in_chans=1, embed_dim=96):
        super().__init__()
        self.encoder = encoder
        
        final_dim = embed_dim * 8 # 768
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(final_dim, embed_dim * 4, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(embed_dim * 4, embed_dim * 2, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(embed_dim * 2, embed_dim, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(embed_dim, in_chans, kernel_size=4, stride=4)
        )

    def forward(self, x, mask=None):
        # 帶有 Mask 的特徵萃取
        features = self.encoder(x, mask=mask, extract_features=True)
        latent = features[-1]
        x_rec = self.decoder(latent)
        return x_rec