import torch
import torch.nn as nn
from model_swin_encoder import ABUS_3D_SwinEncoder

class SingleConv3D(nn.Module):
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
        
        # 退回最穩定的 SingleConv3D 瓶頸
        self.dec_base = SingleConv3D(768, 384)

        self.up_1 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_1 = SingleConv3D(384 + 384, 192)

        self.up_2 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_2 = SingleConv3D(192 + 192, 96)
        # 深層監督 1：在 Stage 2 開設監考分支
        self.ds2_conv = nn.Conv3d(96, num_classes, kernel_size=1)

        self.up_3 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_3 = SingleConv3D(96, 48) # ✂️ 拒收 f1
        # 深層監督 2：在 Stage 3 開設監考分支
        self.ds3_conv = nn.Conv3d(48, num_classes, kernel_size=1)

        self.up_4 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_4 = SingleConv3D(48, 32) # ✂️ 拒收 f0
        
        self.up_5 = nn.Upsample(scale_factor=(2, 4, 4), mode='trilinear', align_corners=False)
        self.proj_raw = SingleConv3D(1, 16)
        self.dec_final = SingleConv3D(32 + 16, 16)
        
        self.spatial_att = SpatialAttention3D(kernel_size=7)
        self.out_conv = nn.Conv3d(16, num_classes, kernel_size=1)

    def load_from_mae(self, weight_path, device="cuda"):
        print(f"🌟 啟動智慧型換腦手術: 載入 Foundation Model 權重 {weight_path} ...")
        state_dict = torch.load(weight_path, map_location=device)
        clean_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        encoder_weights = {k.replace('encoder.', ''): v for k, v in clean_dict.items() if k.startswith('encoder.') and 'mask_token' not in k}
        self.encoder.load_state_dict(encoder_weights, strict=False)
        print(f"📊 成功移植 {len(encoder_weights)} 個神經層參數到 Swin Encoder！")

    def forward(self, x):
        features = self.encoder(x, extract_features=True)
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
        out_ds2 = out 

        out = self.up_3(out)
        out = self.dec_3(out) 
        out_ds3 = out 

        out = self.up_4(out)
        out = self.dec_4(out) 
        
        out = self.up_5(out)
        raw_feat = self.proj_raw(x)
        out = torch.cat([out, raw_feat], dim=1)
        out = self.dec_final(out)

        out = self.spatial_att(out)
        logits = self.out_conv(out)

        if self.training:
            target_size = x.shape[2:]
            ds2_logits = nn.functional.interpolate(self.ds2_conv(out_ds2), size=target_size, mode='trilinear', align_corners=False)
            ds3_logits = nn.functional.interpolate(self.ds3_conv(out_ds3), size=target_size, mode='trilinear', align_corners=False)
            return logits, ds2_logits, ds3_logits
        else:
            return logits