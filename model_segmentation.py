import torch
import torch.nn as nn
import torch.nn.functional as F
from model_encoder import ABUS_3D_Encoder

class SingleConv3D(nn.Module):
    """輕量級 3D 卷積基礎塊 (Conv + BatchNorm + GELU)"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.GELU()
        )
    def forward(self, x):
        return self.conv(x)


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        """
        param F_g: Gating 訊號的通道數 (Decoder 來的深層特徵)
        param F_l: Skip Connection 訊號的通道數 (Encoder 來的淺層特徵)
        param F_int: 中間轉換的通道數 (通常取 F_l / 2)
        """
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv3d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm3d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv3d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm3d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv3d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm3d(1),
            nn.Sigmoid() # 💡 輸出 0-1 的 Attention Map
        )
        
        self.gelu = nn.GELU()

    def forward(self, g, x):
        """
        param g: Gating Signal (B, F_g, D_g, H_g, W_g)
        param x: Skip Connection Signal (B, F_l, D_l, H_l, W_l)
        """
        g1 = self.W_g(g) # 將 gating 特徵對齊尺寸
        # 如果尺寸不一致，將 gating 特徵插值放大到與 skip 特徵一致
        if g1.shape[2:] != x.shape[2:]:
            g1 = F.interpolate(g1, size=x.shape[2:], mode='trilinear', align_corners=False)
            
        x1 = self.W_x(x)
        psi = self.gelu(g1 + x1)
        psi = self.psi(psi) # 產生 Attention Map
        
        return x + (x * psi)


class ABUS_3D_Segmenter(nn.Module):
    def __init__(self, encoder, embed_dim=768, num_classes=2, patch_size=(2, 16, 16)):
        super().__init__()
        self.encoder = encoder
        self.patch_size = patch_size 
        
        # ==========================================================
        # 💡 UNETR 投影器 (Projectors)：將 ViT 的特徵放大到對應的解析度
        # ==========================================================
        # 從 Layer 9 來的特徵 (16x8x8) -> 放大到 (16x16x16)
        self.proj_z3 = nn.Sequential(
            nn.Upsample(scale_factor=(1, 2, 2), mode='trilinear', align_corners=False),
            SingleConv3D(embed_dim, 256)
        )
        # 從 Layer 6 來的特徵 (16x8x8) -> 放大到 (32x32x32)
        self.proj_z2 = nn.Sequential(
            nn.Upsample(scale_factor=(2, 4, 4), mode='trilinear', align_corners=False),
            SingleConv3D(embed_dim, 128)
        )
        # 從 Layer 3 來的特徵 (16x8x8) -> 放大到 (32x64x64)
        self.proj_z1 = nn.Sequential(
            nn.Upsample(scale_factor=(2, 8, 8), mode='trilinear', align_corners=False),
            SingleConv3D(embed_dim, 64)
        )
        # 💡 秘密武器：將原始圖片 (32x128x128) 直接投射成 32 通道的特徵，提供最銳利的邊緣
        self.proj_z0 = SingleConv3D(1, 32)

        # ==========================================================
        # 💡 UNETR 階梯式解碼器 (Decoder)：結合 Skip Connections 逐步還原
        # ==========================================================
        self.dec_base = SingleConv3D(embed_dim, 512)

        # Stage 1: (16x8x8) -> (16x16x16)
        self.up_1 = nn.Upsample(scale_factor=(1, 2, 2), mode='trilinear', align_corners=False)
        self.dec_1 = SingleConv3D(512 + 256, 256) # 512(Base) + 256(Skip3)

        # Stage 2: (16x16x16) -> (32x32x32)
        self.up_2 = nn.Upsample(scale_factor=(2, 2, 2), mode='trilinear', align_corners=False)
        self.dec_2 = SingleConv3D(256 + 128, 128) # 256(Stage1) + 128(Skip2)

        # Stage 3: (32x32x32) -> (32x64x64)
        self.up_3 = nn.Upsample(scale_factor=(1, 2, 2), mode='trilinear', align_corners=False)
        self.dec_3 = SingleConv3D(128 + 64, 64)   # 128(Stage2) + 64(Skip1)

        # Stage 4: (32x64x64) -> (32x128x128)
        self.up_4 = nn.Upsample(scale_factor=(1, 2, 2), mode='trilinear', align_corners=False)
        self.dec_4 = SingleConv3D(64 + 32, 32)    # 64(Stage3) + 32(Raw Image)

        self.att3 = AttentionGate(F_g=512, F_l=256, F_int=128) #對應 Stage 1
        self.att2 = AttentionGate(F_g=256, F_l=128, F_int=64)  #對應 Stage 2
        self.att1 = AttentionGate(F_g=128, F_l=64, F_int=32)   #對應 Stage 3

        # 最終輸出層
        self.out_conv = nn.Conv3d(32, num_classes, kernel_size=1)

    def load_pretrained_encoder(self, model_path, device="cuda"):
        print(f"🌟 正在啟動智慧型權重載入: {model_path} ...")
        checkpoint = torch.load(model_path, map_location=device)
        pretrained_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
        
        encoder_dict = {}
        for k, v in pretrained_dict.items():
            if k.startswith('decoder.'):
                continue
            elif k.startswith('encoder.'):
                new_k = k.replace('encoder.', '')
                encoder_dict[new_k] = v
            else:
                encoder_dict[k] = v
                
        missing_keys, unexpected_keys = self.encoder.load_state_dict(encoder_dict, strict=False)
        print(f"📊 成功過濾並載入 {len(encoder_dict)} 個特徵提取參數到 Encoder！")

    def forward(self, x):
        # 1. 啟動 UNETR 模式，向 Encoder 索取多層特徵
        _, features = self.encoder(x, mask_ratio=0.0, extract_features=True)
        # features 內容: [Layer3, Layer6, Layer9, Layer12]

        def reshape_feat(feat):
            """拔除 CLS Token 並摺疊回 3D 立體網格 (16x8x8)"""
            feat = feat[:, 1:, :] 
            B, L, C = feat.shape
            D_g, H_g, W_g = x.shape[2] // self.patch_size[0], x.shape[3] // self.patch_size[1], x.shape[4] // self.patch_size[2]
            return feat.transpose(1, 2).contiguous().view(B, C, D_g, H_g, W_g)

        # 2. 轉換所有 ViT 特徵
        z1 = reshape_feat(features[0]) # Layer 3
        z2 = reshape_feat(features[1]) # Layer 6
        z3 = reshape_feat(features[2]) # Layer 9
        z4 = reshape_feat(features[3]) # Layer 12 (Base)

        # 3. 準備 Skip Connections 投影
        skip3 = self.proj_z3(z3) # [B, 256, 16, 16, 16]
        skip2 = self.proj_z2(z2) # [B, 128, 32, 32, 32]
        skip1 = self.proj_z1(z1) # [B, 64, 32, 64, 64]
        skip0 = self.proj_z0(x)  # [B, 32, 32, 128, 128] (極致邊緣細節)

        # 4. 開始階梯式解碼與特徵融合 (Concat)
        base = self.dec_base(z4) # [B, 512, 16, 8, 8]
        
        out = self.up_1(base)
        # 💡 套用 Attention Gate：讓 base 訊號去濾除 skip3 裡的背景雜訊
        skip3_att = self.att3(g=out, x=skip3) 
        out = torch.cat([out, skip3_att], dim=1)
        out = self.dec_1(out) # [B, 256, 16, 16, 16]

        out = self.up_2(out)
        # 💡 套用 Attention Gate：讓上層 decoder 訊號去濾除 skip2 裡的背景雜訊
        skip2_att = self.att2(g=out, x=skip2)
        out = torch.cat([out, skip2_att], dim=1)
        out = self.dec_2(out) # [B, 128, 32, 32, 32]

        out = self.up_3(out)
        # 💡 套用 Attention Gate
        skip1_att = self.att1(g=out, x=skip1)
        out = torch.cat([out, skip1_att], dim=1)
        out = self.dec_3(out) # [B, 64, 32, 64, 64]

        # Stage 4 原始影像 z0 不需要 Attention
        out = self.up_4(out)
        out = torch.cat([out, skip0], dim=1)
        out = self.dec_4(out) # [B, 32, 32, 128, 128]

        # 5. 輸出預測
        logits = self.out_conv(out)
        return logits

# ==========================================
# 測試區塊 
# ==========================================
if __name__ == "__main__":
    print("🚀 正在初始化 3D UNETR 分割模型...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = ABUS_3D_Encoder(img_size=(32, 128, 128), patch_size=(2, 16, 16))
    segmenter = ABUS_3D_Segmenter(encoder=encoder, patch_size=(2, 16, 16)).to(device)
    
    dummy_input = torch.randn(4, 1, 32, 128, 128).to(device)
    print(f"📦 輸入 3D 影像形狀: {dummy_input.shape}")
    
    predicted_mask = segmenter(dummy_input)
    print(f"🎯 輸出的 3D 分割遮罩 (Logits) 形狀: {predicted_mask.shape}")
    print("✅ 維度對齊完美，無損融合成功！")