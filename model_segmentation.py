import torch
import torch.nn as nn
from model_swin_encoder import ABUS_3D_SwinEncoder

class SingleConv3D(nn.Module):
    """輕量級 3D 卷積基礎塊，使用 BatchNorm 保護超音波對比度"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_ch), 
            nn.GELU()
        )
    def forward(self, x):
        return self.conv(x)

class SpatialAttention3D(nn.Module):
    """專對付超音波聲影的輕量級空間注意力機制"""
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv3d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        scale = torch.cat([avg_out, max_out], dim=1)
        scale = self.conv1(scale)
        return x * self.sigmoid(scale)

class ABUS_Swin_UNETR(nn.Module):
    def __init__(self, encoder, num_classes=2):
        super().__init__()
        self.encoder = encoder
        
        self.dec_base = SingleConv3D(768, 384)

        # Stage 1: 結合 f3 
        self.up_1 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_1 = SingleConv3D(384 + 384, 192)

        # Stage 2: 結合 f2 
        self.up_2 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_2 = SingleConv3D(192 + 192, 96)

        # Stage 3: ✂️ 拒收 f1，阻絕雜訊
        self.up_3 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_3 = SingleConv3D(96, 48)

        # Stage 4: ✂️ 拒收 f0，阻絕雜訊
        self.up_4 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_4 = SingleConv3D(48, 32)
        
        # 結合原始影像，保留最終邊界銳利度
        self.up_5 = nn.Upsample(scale_factor=(2, 4, 4), mode='trilinear', align_corners=False)
        self.proj_raw = SingleConv3D(1, 16)
        self.dec_final = SingleConv3D(32 + 16, 16)
        
        # 掛載武器
        self.spatial_att = SpatialAttention3D(kernel_size=7)
        self.out_conv = nn.Conv3d(16, num_classes, kernel_size=1)

    def load_from_mae(self, weight_path, device="cuda"):
        print(f"🌟 啟動智慧型換腦手術: 載入 Foundation Model 權重 {weight_path} ...")
        state_dict = torch.load(weight_path, map_location=device)
        clean_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        encoder_weights = {}
        for k, v in clean_dict.items():
            if k.startswith('encoder.'):
                new_k = k.replace('encoder.', '')
                if new_k == 'mask_token':
                    continue
                encoder_weights[new_k] = v
                
        missing_keys, unexpected_keys = self.encoder.load_state_dict(encoder_weights, strict=False)
        print(f"📊 成功移植 {len(encoder_weights)} 個神經層參數到 Swin Encoder！")

    def forward(self, x):
        features = self.encoder(x, extract_features=True)
        
        # 強制記憶體連續化，避免底層報錯
        f0 = features[0].contiguous()
        f1 = features[1].contiguous()
        f2 = features[2].contiguous()
        f3 = features[3].contiguous()
        f4 = features[4].contiguous()

        out = self.dec_base(f4)
        
        out = self.up_1(out)
        out = torch.cat([out, f3], dim=1)
        out = self.dec_1(out) 

        out = self.up_2(out)
        out = torch.cat([out, f2], dim=1)
        out = self.dec_2(out) 

        # ✂️ 拒絕拼接 f1
        out = self.up_3(out)
        out = self.dec_3(out) 

        # ✂️ 拒絕拼接 f0
        out = self.up_4(out)
        out = self.dec_4(out) 
        
        out = self.up_5(out)
        raw_feat = self.proj_raw(x)
        out = torch.cat([out, raw_feat], dim=1)
        out = self.dec_final(out)

        out = self.spatial_att(out)
        logits = self.out_conv(out)
        return logits