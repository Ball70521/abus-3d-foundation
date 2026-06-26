import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 🎯 3D 空間智慧選取核心：Attention Gate 3D
# ==========================================
class AttentionGate3D(nn.Module):
    """
    🧠 3D 注意力閘門機制
    - g (Gating Signal): 來自深層/粗糙解析度的解碼特徵 (擁有 Mamba 的全局零假陽性語義)
    - x (Skip Connection): 來自淺層/高解析度的編碼特徵 (擁有 DCNv2 的銳利腫瘤邊緣)
    - 任務：利用 g 的大局觀，限縮並屏蔽掉 x 區域外的隨機背景雜訊，精雕細琢病灶邊界。
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        # 投影閘門信號 g
        self.W_g = nn.Sequential(
            nn.Conv3d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm3d(F_int)
        )
        # 投影跳躍連接特徵 x
        self.W_x = nn.Sequential(
            nn.Conv3d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm3d(F_int)
        )
        # 計算注意力權重矩陣 (Saliency Map)
        self.psi = nn.Sequential(
            nn.Conv3d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm3d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # 1. 將 g 與 x 投影到相同的通道空間 (F_int)
        g_in = self.W_g(g)
        x_in = self.W_x(x)

        # 2. 智慧對齊空間尺度：若深層語義 g 尺寸較小，利用三線性插值放大至與 x 一致
        if g_in.shape[2:] != x_in.shape[2:]:
            g_in = F.interpolate(g_in, size=x_in.shape[2:], mode='trilinear', align_corners=False)

        # 3. 元素級疊加並通過非線性激活，激發空間聚焦響應
        psi = self.relu(g_in + x_in)
        compatibility_score = self.psi(psi)

        # 4. 用計算出的 3D 權重矩陣過濾原始的跳躍特徵，精準限縮範圍
        return x * compatibility_score


# ==========================================
# 🧱 U-Net 專用上採樣積木 (Up Block)
# ==========================================
class ConvNeXt_UnetrUpBlock(nn.Module):
    """ 負責將深層特徵放大 (Upsample)，並與淺層特徵融合。 """
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.transp_conv = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        
        self.conv_block = nn.Sequential(
            nn.Conv3d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels), 
            nn.GELU(),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels),
            nn.GELU()
        )

    def forward(self, x, skip_x):
        x_up = self.transp_conv(x)
        if x_up.size() != skip_x.size():
            x_up = F.interpolate(x_up, size=skip_x.shape[2:], mode='trilinear', align_corners=False)
        out = torch.cat([x_up, skip_x], dim=1)
        out = self.conv_block(out)
        return out


# ==========================================
# 🔪 混血宇宙分割手術刀：ConvNeXt_UNETR (V3.1)
# ==========================================
class ABUS_ConvNeXt_UNETR(nn.Module):
    def __init__(self, encoder, num_classes=2, embed_dims=[96, 192, 384, 768], use_attention_gate=False):
        super().__init__()
        self.encoder = encoder
        self.use_attention_gate = use_attention_gate

        # 💡 當開啟配置時，在 3 條跳躍連接橋樑上銲接注意力閘門
        if self.use_attention_gate:
            print("🛡️ [V3.1 核心修復] 成功加裝 3D Attention Gate 改良解碼管線！")
            # ag1: g=feat4(768), x=feat3(384) -> 中間特徵通道 192
            self.ag1 = AttentionGate3D(F_g=embed_dims[3], F_l=embed_dims[2], F_int=embed_dims[2] // 2)
            # ag2: g=up1_out(384), x=feat2(192) -> 中間特徵通道 96
            self.ag2 = AttentionGate3D(F_g=embed_dims[2], F_l=embed_dims[1], F_int=embed_dims[1] // 2)
            # ag3: g=up2_out(192), x=feat1(96) -> 中間特徵通道 48
            self.ag3 = AttentionGate3D(F_g=embed_dims[1], F_l=embed_dims[0], F_int=embed_dims[0] // 2)
        else:
            print("🔴 [解碼配置] 未啟用 Attention Gate，使用常規跳躍連接。")

        # U-Net 解碼器
        self.up1 = ConvNeXt_UnetrUpBlock(in_channels=embed_dims[3], skip_channels=embed_dims[2], out_channels=embed_dims[2])
        self.up2 = ConvNeXt_UnetrUpBlock(in_channels=embed_dims[2], skip_channels=embed_dims[1], out_channels=embed_dims[1])
        self.up3 = ConvNeXt_UnetrUpBlock(in_channels=embed_dims[1], skip_channels=embed_dims[0], out_channels=embed_dims[0])

        # 終極還原層
        self.up4 = nn.Sequential(
            nn.ConvTranspose3d(embed_dims[0], embed_dims[0] // 2, kernel_size=4, stride=4),
            nn.Conv3d(embed_dims[0] // 2, embed_dims[0] // 2, kernel_size=3, padding=1),
            nn.InstanceNorm3d(embed_dims[0] // 2),
            nn.GELU()
        )

        self.out_head = nn.Conv3d(embed_dims[0] // 2, num_classes, kernel_size=1)

    def forward(self, x):
        # [階段一：大腦特徵提取]
        features = self.encoder(x, extract_features=True)
        feat1, feat2, feat3, feat4 = features[0], features[1], features[2], features[3]

        # [階段二：U-Net 跳躍融合解碼 - 注意力過濾流]
        
        # 1. 融合第四層與第三層
        if self.use_attention_gate:
            feat3 = self.ag1(g=feat4, x=feat3) # 用 Mamba 全局資訊過濾 Stage 2 的特徵
        out = self.up1(feat4, feat3)

        # 2. 融合第二層
        if self.use_attention_gate:
            feat2 = self.ag2(g=out, x=feat2)   # 用解碼語義過濾 Stage 1 (DCNv2) 的假陽性
        out = self.up2(out, feat2)

        # 3. 融合第一層 (最細緻的邊緣層)
        if self.use_attention_gate:
            feat1 = self.ag3(g=out, x=feat1)   # 用上採樣語義鎖定 Stage 0 最清晰的腫瘤細節
        out = self.up3(out, feat1)

        # [階段三：還原原始空間與預測]
        out = self.up4(out)
        logits = self.out_head(out)

        return logits