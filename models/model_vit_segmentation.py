import torch
import torch.nn as nn
from models.model_encoder import ABUS_3D_Encoder

class ABUS_ViT_UNETR(nn.Module):
    def __init__(self, img_size=(64, 64, 64), patch_size=(4, 4, 4), in_chans=1, num_classes=1, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
        # 1. Encoder (使用預訓練時的純 ViT 結構)
        self.encoder = ABUS_3D_Encoder(img_size=img_size, patch_size=patch_size)
        
        # 2. Decoder (將 1D 序列還原回 3D 空間)
        # 若 crop_size=64, patch=4 -> 得到 16x16x16 的 Grid
        # 我們透過兩次 2x 上採樣回到 64x64x64
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(embed_dim, 256, kernel_size=2, stride=2),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
        )
        
        # 輸出 2 通道 (背景, 腫瘤)
        self.final_conv = nn.Conv3d(128, num_classes + 1, kernel_size=1) 

    def forward(self, x):
        # 微調時不使用 masking (mask_ratio=0)
        # 注意：此處需根據你 model_encoder.py 的輸出格式調整
        x_encoded, _, _ = self.encoder(x, mask_ratio=0)
        
        # 移除 CLS token [B, 1, C]，取剩餘的 N 個 Tokens [B, N, C]
        x_latent = x_encoded[:, 1:, :] 
        
        B, N, C = x_latent.shape
        pd, ph, pw = self.patch_size
        gd, gh, gw = self.img_size[0]//pd, self.img_size[1]//ph, self.img_size[2]//pw
        
        # 將 1D 序列變形回 3D 特徵圖: (B, C, GD, GH, GW)
        x_3d = x_latent.transpose(1, 2).reshape(B, C, gd, gh, gw)
        
        # 透過反捲積放大回原始尺寸
        feat = self.decoder(x_3d)
        logits = self.final_conv(feat)
        
        return logits