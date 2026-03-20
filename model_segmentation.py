import torch
import torch.nn as nn
import torch.nn.functional as F
from model_encoder import ABUS_3D_Encoder

class ABUS_3D_Segmenter(nn.Module):
    def __init__(self, encoder, embed_dim=768, num_classes=2, patch_size=(2, 16, 16)):
        super().__init__()
        self.encoder = encoder
        self.patch_size = patch_size 
        
        # ---------------------------------------------------------
        # 💡 輕量級高解析度引擎 (Upsample + Conv3d)
        # 取代笨重的 ConvTranspose3d，避免棋盤格效應，讓模型快速收斂！
        # ---------------------------------------------------------
        self.smooth_head = nn.Sequential(
            # 第一次放大：先用無參數的三線性插值放大 (Zx2, XYx4)
            nn.Upsample(scale_factor=(2, 4, 4), mode='trilinear', align_corners=False),
            # 再用標準 3D 卷積學習特徵，修飾邊緣
            nn.Conv3d(embed_dim, embed_dim // 4, kernel_size=3, padding=1),
            nn.BatchNorm3d(embed_dim // 4),
            nn.GELU(),
            
            # 第二次放大：Z軸不變(x1)，XY軸再放大 4 倍
            nn.Upsample(scale_factor=(1, 4, 4), mode='trilinear', align_corners=False),
            nn.Conv3d(embed_dim // 4, embed_dim // 8, kernel_size=3, padding=1),
            nn.BatchNorm3d(embed_dim // 8),
            nn.GELU(),
            
            # 最終層：壓縮 Channel 輸出兩個類別
            nn.Conv3d(embed_dim // 8, num_classes, kernel_size=1)
        )

    # 💡 智慧型權重載入器 (保留這個最棒的功能)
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
        latent_x, _, _ = self.encoder(x, mask_ratio=0.0) 
        latent_x = latent_x[:, 1:, :] 
        
        B, L, C = latent_x.shape
        D_grid, H_grid, W_grid = x.shape[2] // self.patch_size[0], x.shape[3] // self.patch_size[1], x.shape[4] // self.patch_size[2]
        
        x_3d = latent_x.transpose(1, 2).contiguous().view(B, C, D_grid, H_grid, W_grid)

        # 💡 直接過平滑預測頭輸出
        logits = self.smooth_head(x_3d)
        
        return logits

if __name__ == "__main__":
    print("🚀 正在初始化 3D ABUS 分割模型 (Upsample 版)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = ABUS_3D_Encoder(img_size=(32, 128, 128), patch_size=(2, 16, 16))
    segmenter = ABUS_3D_Segmenter(encoder=encoder, patch_size=(2, 16, 16)).to(device)
    dummy_input = torch.randn(4, 1, 32, 128, 128).to(device)
    predicted_mask = segmenter(dummy_input)
    print(f"🎯 輸出的 3D 分割遮罩 (Logits) 形狀: {predicted_mask.shape}")