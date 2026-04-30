import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 🧱 U-Net 專用上採樣積木 (Up Block)
# ==========================================
class ConvNeXt_UnetrUpBlock(nn.Module):
    """
    負責將深層特徵放大 (Upsample)，並與淺層特徵 (Skip Connection) 融合。
    採用 3D 轉置卷積 (ConvTranspose3d) 進行空間放大。
    """
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        # 空間放大 2 倍，並壓縮維度以準備與 skip 特徵拼接
        self.transp_conv = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        
        # 融合後的卷積層 (in_channels = 放大後的特徵 + Skip 特徵)
        self.conv_block = nn.Sequential(
            nn.Conv3d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels), # 醫學影像中 InstanceNorm 通常比 BatchNorm 穩
            nn.GELU(),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels),
            nn.GELU()
        )

    def forward(self, x, skip_x):
        # 1. 放大深層特徵
        x_up = self.transp_conv(x)
        # 2. 確保維度與 Skip Connection 一致 (預防裁切邊界導致的微小誤差)
        if x_up.size() != skip_x.size():
            x_up = F.interpolate(x_up, size=skip_x.shape[2:], mode='trilinear', align_corners=False)
        # 3. 在 Channel 維度 (dim=1) 進行拼接
        out = torch.cat([x_up, skip_x], dim=1)
        # 4. 融合特徵
        out = self.conv_block(out)
        return out

# ==========================================
# 🔪 CNN 宇宙的分割手術刀：ConvNeXt_UNETR
# ==========================================
class ABUS_ConvNeXt_UNETR(nn.Module):
    def __init__(self, encoder, num_classes=2, embed_dims=[96, 192, 384, 768]):
        super().__init__()
        # 1. 裝載大腦 (ConvNeXt V2 Encoder)
        self.encoder = encoder

        # 2. U-Net 解碼器 (Decoder) 
        # 對應的特徵維度 (由深到淺)：feat4(768), feat3(384), feat2(192), feat1(96)
        
        # Up1: 接收 feat4(768), 放大並融合 feat3(384) -> 輸出 384
        self.up1 = ConvNeXt_UnetrUpBlock(in_channels=embed_dims[3], skip_channels=embed_dims[2], out_channels=embed_dims[2])
        
        # Up2: 接收 Up1(384), 放大並融合 feat2(192) -> 輸出 192
        self.up2 = ConvNeXt_UnetrUpBlock(in_channels=embed_dims[2], skip_channels=embed_dims[1], out_channels=embed_dims[1])
        
        # Up3: 接收 Up2(192), 放大並融合 feat1(96) -> 輸出 96
        self.up3 = ConvNeXt_UnetrUpBlock(in_channels=embed_dims[1], skip_channels=embed_dims[0], out_channels=embed_dims[0])

        # 3. 終極還原層 (Stem 還原)
        # 由於 Encoder 第一層 Stem 是 kernel=4, stride=4 直接降維
        # 我們需要一個強力放大鏡把它還原回 64x64x64 原始空間
        self.up4 = nn.Sequential(
            nn.ConvTranspose3d(embed_dims[0], embed_dims[0] // 2, kernel_size=4, stride=4),
            nn.Conv3d(embed_dims[0] // 2, embed_dims[0] // 2, kernel_size=3, padding=1),
            nn.InstanceNorm3d(embed_dims[0] // 2),
            nn.GELU()
        )

        # 4. 輸出頭 (Output Head) -> 預測 0 (健康) 或 1 (腫瘤)
        self.out_head = nn.Conv3d(embed_dims[0] // 2, num_classes, kernel_size=1)

    def forward(self, x):
        # [階段一：大腦特徵萃取]
        # features list 會拿到四個不同解析度的 CNN 特徵圖
        features = self.encoder(x, extract_features=True)
        feat1, feat2, feat3, feat4 = features[0], features[1], features[2], features[3]

        # [階段二：U-Net 跳躍融合解碼]
        out = self.up1(feat4, feat3) # [B, 768, 2, 2, 2]  -> [B, 384, 4, 4, 4]
        out = self.up2(out, feat2)   # [B, 384, 4, 4, 4]  -> [B, 192, 8, 8, 8]
        out = self.up3(out, feat1)   # [B, 192, 8, 8, 8]  -> [B, 96, 16, 16, 16]

        # [階段三：還原原始空間與預測]
        out = self.up4(out)          # [B, 96, 16, 16, 16] -> [B, 48, 64, 64, 64]
        logits = self.out_head(out)  # [B, 48, 64, 64, 64] -> [B, 2, 64, 64, 64]

        return logits