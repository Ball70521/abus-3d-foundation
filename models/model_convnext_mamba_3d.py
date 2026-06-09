import torch
import torch.nn as nn
from mamba_ssm import Mamba

# 💡 從你原本的程式碼中，無縫借用 DCNv2 的 CNN 區塊與特製的 LayerNorm
from models.model_convnext_v2_3d import ConvNeXtV2Block_3D, LayerNorm3d

class VisionMamba3DBlock(nn.Module):
    """
    🐍 專為 3D 醫療影像設計的 Vision Mamba 區塊 (雙向掃描版)
    以 O(N) 的線性複雜度，取代極度消耗顯存的 Transformer Self-Attention。
    """
    def __init__(self, dim):
        super().__init__()
        # Mamba 處理序列資料時，習慣通道在最後 (channels_last)
        self.norm = LayerNorm3d(dim, eps=1e-6, data_format="channels_last")
        
        # 建立兩個 Mamba 核心：正向與反向掃描
        # d_state=16 (隱藏狀態維度), d_conv=4 (局部卷積寬度) 是視覺任務的最佳實踐
        self.mamba_fwd = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
        self.mamba_rev = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)

    def forward(self, x):
        # x shape: [Batch, Channels, Depth, Height, Width]
        residual = x
        B, C, D, H, W = x.shape
        
        # 1. 通道重排與正規化
        x = x.permute(0, 2, 3, 4, 1) # 轉換為 [B, D, H, W, C]
        x = self.norm(x)
        
        # 2. 空間降維：將 3D 立體空間拉平成 1D 序列 (長度 L = D*H*W)
        x_flat = x.reshape(B, -1, C) 
        
        # 3. 🐍 雙向掃描：賦予模型上帝大局觀
        # 正向：順著乳腺管與組織生長方向閱讀
        out_fwd = self.mamba_fwd(x_flat)
        # 反向：彌補 1D 掃描造成的空間不可逆盲點
        out_rev = self.mamba_rev(x_flat.flip(dims=[1])).flip(dims=[1])
        
        out_mamba = (out_fwd + out_rev) / 2.0
        
        # 4. 摺疊回 3D 空間並恢復通道順序
        out = out_mamba.reshape(B, D, H, W, C).permute(0, 4, 1, 2, 3)
        
        return residual + out


class ConvNeXt_Mamba_3D_Encoder(nn.Module):
    """
    🧠 V3.0 混血編碼器 (Hybrid Encoder)
    - 淺層 (Stage 0, 1): 使用 DCNv2 變形卷積，精準抓取不規則腫瘤邊界。
    - 深層 (Stage 2, 3): 啟動 Mamba 引擎，建立整顆乳房的全局特徵。
    """
    def __init__(self, in_chans=1, depths=[3, 3, 9, 3], dims=[96, 192, 384, 768]):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        
        # [Stem] 初始下採樣 (降維 4 倍)
        stem = nn.Sequential(
            nn.Conv3d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm3d(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)
        
        # 中間層的下採樣 (降維 2 倍)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm3d(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv3d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        for i in range(4):
            if i < 2: 
                # Stage 0 (96維) & Stage 1 (192維): 變形手術刀
                stage = nn.Sequential(*[ConvNeXtV2Block_3D(dim=dims[i]) for _ in range(depths[i])])
            else:
                # Stage 2 (384維) & Stage 3 (768維): 全局 Mamba 掃描
                stage = nn.Sequential(*[VisionMamba3DBlock(dim=dims[i]) for _ in range(depths[i])])
            self.stages.append(stage)

        self.norm = LayerNorm3d(dims[-1], eps=1e-6, data_format="channels_first")

    def forward(self, x, mask=None, extract_features=True):
        features = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            features.append(x)
            
        # 下游分割任務：吐出 4 個尺度的特徵給 Decoder 進行跳躍連接
        if extract_features:
            return features
            
        # 預訓練重建任務
        return self.norm(features[-1])

class ConvNeXtMamba_SimMIM_Wrapper(nn.Module):
    """將 Mamba Encoder 封裝成 SimMIM 預訓練產線可用的模型"""
    def __init__(self, encoder, in_chans=1, embed_dim=768, upsample_stride=32):
        super().__init__()
        self.encoder = encoder
        
        # 💡 修正：Encoder 總共下採樣了 32 倍 (4*2*2*2)
        # 必須使用 kernel_size=32, stride=32 的反卷積，才能將 2x2x2 的特徵精準還原成 64x64x64！
        self.decoder = nn.Sequential(
            nn.Conv3d(embed_dim, embed_dim, kernel_size=1),
            nn.GELU(),
            nn.ConvTranspose3d(embed_dim, in_chans, kernel_size=upsample_stride, stride=upsample_stride)
        )

    def forward(self, x, mask=None):
        # 取得 2x2x2 的深層 Mamba 領悟
        latent = self.encoder(x, mask=mask, extract_features=False)
        # 一次性放大 32 倍還原影像
        x_rec = self.decoder(latent)
        return x_rec