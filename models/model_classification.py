import torch
import torch.nn as nn
from models.model_swin_encoder import ABUS_3D_SwinEncoder

class ABUS_3D_SwinClassifier(nn.Module):
    def __init__(self, img_size=(64, 64, 64), embed_dim=48, num_classes=1):
        super().__init__()
        # 1. 核心大腦：Swin Encoder
        self.encoder = ABUS_3D_SwinEncoder(img_size=img_size, embed_dim=embed_dim)
        
        # 2. 全局池化：將 [B, C, D, H, W] 壓扁成 [B, C, 1, 1, 1]
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        
        # 3. 分類頭：針對 Swin-T，最後的 C 通常是 embed_dim * 8 (384)
        # 我們動態取得最後一層的 channel 數
        feature_dim = embed_dim * 8 
        
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes) # 輸出 1 維 (用 Sigmoid 做二分類)
        )

    def forward(self, x):
        # 提取高階特徵
        feat = self.encoder(x, extract_features=False) 
        # 池化與分類
        out = self.avgpool(feat)
        logits = self.head(out)
        return logits