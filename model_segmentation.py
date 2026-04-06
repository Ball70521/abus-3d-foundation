import torch
import torch.nn as nn

class SingleConv3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        # 把 Sequential 拆開，讓我們可以在中間攔截
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.norm = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.conv(x)
        
        # 💡 深海奇點防禦機制：
        # 如果空間維度是 1x1x1，InstanceNorm 無法計算變異數，我們直接跳過它！
        # 只要 D, H, W 任一維度大於 1，就正常執行 InstanceNorm。
        if x.shape[2] > 1 or x.shape[3] > 1 or x.shape[4] > 1:
            x = self.norm(x)
            
        return self.act(x)

class AttentionGate3D(nn.Module):
    def __init__(self, skip_ch, gating_ch, inter_ch):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv3d(gating_ch, inter_ch, kernel_size=1, bias=True),
            nn.BatchNorm3d(inter_ch)
        )
        self.W_x = nn.Sequential(
            nn.Conv3d(skip_ch, inter_ch, kernel_size=1, bias=True),
            nn.BatchNorm3d(inter_ch)
        )
        self.psi = nn.Sequential(
            nn.Conv3d(inter_ch, 1, kernel_size=1, bias=True),
            nn.BatchNorm3d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        g1 = nn.functional.interpolate(g1, size=x1.shape[2:], mode='trilinear', align_corners=False)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class ABUS_Swin_UNETR(nn.Module):
    def __init__(self, encoder, num_classes=2):
        super().__init__()
        self.encoder = encoder
        
        # 導盲管與 Base
        self.stem_32 = SingleConv3D(1, 24, stride=2) 
        self.dec_base = SingleConv3D(768, 384)

        # ==========================================
        # 💡 學長終極殺手鐧：重新接上 3D Attention Gates
        # 注意力閘門的參數：(skip_ch, gating_ch, inter_ch)
        # ==========================================
        # Stage 1: 用 out(384) 過濾 f3(384)
        self.ag1 = AttentionGate3D(skip_ch=384, gating_ch=384, inter_ch=192)
        self.up_1 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_1 = SingleConv3D(384 + 384, 192)

        # Stage 2: 用 out(192) 過濾 f2(192)
        self.ag2 = AttentionGate3D(skip_ch=192, gating_ch=192, inter_ch=96)
        self.up_2 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_2 = SingleConv3D(192 + 192, 96)
        self.ds2_conv = nn.Conv3d(96, num_classes, kernel_size=1) 

        # Stage 3: 用 out(96) 過濾 f1(96)
        self.ag3 = AttentionGate3D(skip_ch=96, gating_ch=96, inter_ch=48)
        self.up_3 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_3 = SingleConv3D(96 + 96, 48) 
        self.ds3_conv = nn.Conv3d(48, num_classes, kernel_size=1) 

        # Stage 4: 用 out(48) 過濾 f0(48)
        self.ag4 = AttentionGate3D(skip_ch=48, gating_ch=48, inter_ch=24)
        self.up_4 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_4 = SingleConv3D(48 + 48, 24) 
        
        # 最淺層的 CNN 輔助特徵通常就不用 Attention 濾了，直接拼接即可
        self.up_5 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.dec_5 = SingleConv3D(24 + 24, 16)
        
        self.up_6 = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.proj_raw = SingleConv3D(1, 16)
        self.dec_final = SingleConv3D(16 + 16, 16)
        
        self.spatial_att = SingleConv3D(16, 16)
        self.out_conv = nn.Conv3d(16, num_classes, kernel_size=1)

    def load_from_mae(self, weight_path, device="cuda"):
        print(f"🌟 啟動智慧型換腦手術: 載入 Foundation Model 權重 {weight_path} ...")
        state_dict = torch.load(weight_path, map_location=device)

        clean_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

        encoder_weights = {k.replace('encoder.', ''): v for k, v in clean_dict.items() if k.startswith('encoder.') and 'mask_token' not in k}

        # ==========================================
        # 💡 核心拆彈區：處理絕對位置編碼的維度不匹配
        # ==========================================
        ape_key = "absolute_pos_embed"
        if ape_key in encoder_weights and hasattr(self.encoder, 'absolute_pos_embed'):
            pretrained_ape = encoder_weights[ape_key]     # 舊的尺寸: [1, 48, 16, 16, 16]
            current_ape = self.encoder.absolute_pos_embed # 新的尺寸: [1, 48, 24, 24, 24]
            
            # 如果發現尺寸不一樣，啟動 3D 插值放大！
            if pretrained_ape.shape != current_ape.shape:
                import torch.nn.functional as F
                print(f"🔄 偵測到視野改變！正在將位置編碼從 {pretrained_ape.shape} 插值放大至 {current_ape.shape}...")
                
                # 使用 trilinear (三線性插值) 將 16x16x16 平滑拉伸成 24x24x24
                interpolated_ape = F.interpolate(
                    pretrained_ape, 
                    size=current_ape.shape[2:], # 目標大小: (24, 24, 24)
                    mode='trilinear', 
                    align_corners=False
                )
                # 將放大後的位置編碼塞回權重字典中，準備載入
                encoder_weights[ape_key] = interpolated_ape
        # ==========================================

        # 載入權重到目前的 Encoder
        self.encoder.load_state_dict(encoder_weights, strict=False)
        print(f"📊 成功移植 {len(encoder_weights)} 個神經層參數到 Swin Encoder (位置編碼已自動對齊)！")

    def forward(self, x):
        features = self.encoder(x, extract_features=True)
        
        f0 = features[0].contiguous() 
        f1 = features[1].contiguous() 
        f2 = features[2].contiguous() 
        f3 = features[3].contiguous() 
        f4 = features[4].contiguous() 
        f_stem_32 = self.stem_32(x).contiguous() 

        out = self.dec_base(f4)
        
        # ==========================================
        # 💡 啟動 Attention 攔截網：在拼接前，用 out 當守衛過濾 fn
        # ==========================================
        # Stage 1
        att_f3 = self.ag1(g=out, x=f3) # 用深層的 out 去過濾 f3
        out = nn.functional.interpolate(out, size=att_f3.shape[2:], mode='trilinear', align_corners=False)
        out = torch.cat([out, att_f3], dim=1) # 拼接被過濾過乾淨的特徵
        out = self.dec_1(out) 

        # Stage 2
        att_f2 = self.ag2(g=out, x=f2)
        out = nn.functional.interpolate(out, size=att_f2.shape[2:], mode='trilinear', align_corners=False)
        out = torch.cat([out, att_f2], dim=1)
        out = self.dec_2(out) 
        out_ds2 = out 

        # Stage 3
        att_f1 = self.ag3(g=out, x=f1)
        out = nn.functional.interpolate(out, size=att_f1.shape[2:], mode='trilinear', align_corners=False)
        out = torch.cat([out, att_f1], dim=1)
        out = self.dec_3(out) 
        out_ds3 = out 

        # Stage 4
        att_f0 = self.ag4(g=out, x=f0)
        out = nn.functional.interpolate(out, size=att_f0.shape[2:], mode='trilinear', align_corners=False)
        out = torch.cat([out, att_f0], dim=1)
        out = self.dec_4(out) 
        
        # 最淺層直接拼接
        out = nn.functional.interpolate(out, size=f_stem_32.shape[2:], mode='trilinear', align_corners=False)
        out = torch.cat([out, f_stem_32], dim=1)
        out = self.dec_5(out)
        
        raw_feat = self.proj_raw(x).contiguous()
        out = nn.functional.interpolate(out, size=raw_feat.shape[2:], mode='trilinear', align_corners=False)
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