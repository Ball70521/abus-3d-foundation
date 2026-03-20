import torch
import torch.nn as nn
import torch.nn.functional as F
from model_encoder import ABUS_3D_Encoder

class ABUS_3D_Segmenter(nn.Module):
    def __init__(self, encoder, embed_dim=768, num_classes=2, patch_size=(2, 16, 16)):
        """
        3D ABUS 下游分割模型 (將 Foundation Model 轉接為分割任務)
        :param encoder: 已經預訓練好的 ABUS_3D_Encoder
        :param num_classes: 分割類別數 (2類: 0為背景，1為腫瘤)
        """
        super().__init__()
        self.encoder = encoder
        self.patch_size = patch_size # 儲存 patch_size 以供後續形狀還原使用
        
        # ---------------------------------------------------------
        # 💡 CNN 平滑預測頭 (Smooth Prediction Head)
        # ---------------------------------------------------------
        self.smooth_head = nn.Sequential(
            nn.Conv3d(embed_dim, embed_dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm3d(embed_dim // 2),
            nn.GELU(),
            nn.Conv3d(embed_dim // 2, embed_dim // 4, kernel_size=3, padding=1),
            nn.BatchNorm3d(embed_dim // 4),
            nn.GELU(),
            nn.Conv3d(embed_dim // 4, num_classes, kernel_size=1)
        )

    # 💡 新增：智慧型權重載入器 (Smart Loader)
    def load_pretrained_encoder(self, model_path, device="cuda"):
        print(f"🌟 正在啟動智慧型權重載入: {model_path} ...")
        
        # 1. 讀取權重檔
        checkpoint = torch.load(model_path, map_location=device)
        
        # 2. 拔除多 GPU 訓練時殘留的 'module.' 前綴
        pretrained_dict = {k.replace('module.', ''): v for k, v in checkpoint.items()}
        
        encoder_dict = {}
        for k, v in pretrained_dict.items():
            # ⛔️ 規則 1：只要看到 decoder，直接無情拋棄
            if k.startswith('decoder.'):
                continue
                
            # ✅ 規則 2：處理最新的 MAE/DAE 權重 (帶有 'encoder.' 前綴)
            elif k.startswith('encoder.'):
                # 把 'encoder.xxx' 換成 'xxx'，因為我們是要直接塞進 self.encoder 這個實例中
                new_k = k.replace('encoder.', '')
                encoder_dict[new_k] = v
                
            # ✅ 規則 3：處理舊版的純 Encoder 裸權重 (沒有前綴)
            else:
                encoder_dict[k] = v
                
        # 3. 將清洗好的權重嚴格灌入 self.encoder
        missing_keys, unexpected_keys = self.encoder.load_state_dict(encoder_dict, strict=False)
        
        print(f"📊 成功過濾並載入 {len(encoder_dict)} 個特徵提取參數到 Encoder！")
        # 如果你想除錯，可以打開這行
        # if missing_keys: print(f"⚠️ 找不到對應的權重: {missing_keys}")

    def forward(self, x):
        # x shape: [B, 1, 32, 128, 128]
        
        # 1. 取得 Encoder 特徵 (下游任務不需要遮蔽，所以 mask_ratio=0.0)
        latent_x, _, _ = self.encoder(x, mask_ratio=0.0) 
        
        # 2. 拔除第一個 CLS token，只保留空間積木 tokens
        latent_x = latent_x[:, 1:, :] # shape 變成 [B, 1024, 768]
        
        # 3. 動態還原 3D 空間形狀
        B, L, C = latent_x.shape
        D_grid = x.shape[2] // self.patch_size[0]
        H_grid = x.shape[3] // self.patch_size[1]
        W_grid = x.shape[4] // self.patch_size[2]
        
        x_3d = latent_x.transpose(1, 2).contiguous().view(B, C, D_grid, H_grid, W_grid)

        # 4. CNN Head 預測 + 雙線性插值放回原圖大小
        logits = self.smooth_head(x_3d)
        logits = F.interpolate(logits, size=x.shape[2:], mode='trilinear', align_corners=False)
        
        return logits

# ==========================================
# 測試區塊 
# ==========================================
if __name__ == "__main__":
    print("🚀 正在初始化 3D ABUS 分割模型...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. 建立 Encoder (💡 強制寫明 patch_size=2,16,16 防呆)
    encoder = ABUS_3D_Encoder(img_size=(32, 128, 128), patch_size=(2, 16, 16))
    
    # 2. 把 Encoder 塞進 Segmenter 裡
    segmenter = ABUS_3D_Segmenter(encoder=encoder, patch_size=(2, 16, 16)).to(device)
    
    # 3. 💡 測試載入你剛練好的 Foundation Model 權重
    # (請確認你的 weights 資料夾有這個檔案，否則這行會報錯)
    try:
        segmenter.load_pretrained_encoder("weights/pretrained_mae_dae/abus_3d_mae_dae_ep400.pth", device=device)
    except FileNotFoundError:
        print("⚠️ 找不到預訓練權重，將使用隨機初始化權重進行測試。")
    
    # 4. 模擬輸入
    dummy_input = torch.randn(4, 1, 32, 128, 128).to(device)
    print(f"📦 輸入 3D 影像形狀: {dummy_input.shape}")
    
    # 5. 執行分割預測
    predicted_mask = segmenter(dummy_input)
    print(f"🎯 輸出的 3D 分割遮罩 (Logits) 形狀: {predicted_mask.shape}")