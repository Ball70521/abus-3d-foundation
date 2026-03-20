import torch
import torch.nn as nn

class ABUS_3D_Decoder(nn.Module):
    def __init__(self, patch_size=(2, 16, 16), embed_dim=768, decoder_embed_dim=384, decoder_depth=4, decoder_num_heads=6, num_patches=1024):
        super().__init__()
        self.patch_size = patch_size
        
        # 計算一塊積木裡面有幾個像素 (2 * 16 * 16 * 1通道 = 512 像素)
        self.num_pixels_per_patch = patch_size[0] * patch_size[1] * patch_size[2]

        # 1. 降維映射 (Encoder feature 轉換給輕量級 Decoder)
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        # 2. Mask Token (代表那 75% 被挖掉的空白積木)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        # 3. Decoder 的位置編碼 (包含所有 1024 個位置 + 1個 CLS)
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim))

        # 4. 輕量級 Transformer Decoder Blocks
        decoder_layer = nn.TransformerEncoderLayer(d_model=decoder_embed_dim, nhead=decoder_num_heads, batch_first=True, norm_first=True)
        self.decoder_blocks = nn.TransformerEncoder(decoder_layer, num_layers=decoder_depth)
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)

        # 5. 預測像素頭 (Prediction Head) - 把特徵轉回真實的灰階像素值
        self.pred = nn.Linear(decoder_embed_dim, self.num_pixels_per_patch, bias=True)

    def forward(self, latent_x, ids_restore):
        # latent_x shape: [B, 257, 768] (來自 Encoder)
        
        # Step 1: 降維到 Decoder 的運算維度
        x = self.decoder_embed(latent_x) # 變成 [B, 257, 384]

        # Step 2: 分離 CLS Token 與真實影像特徵
        cls_token = x[:, :1, :]
        x_ = x[:, 1:, :] # [B, 256, 384]

        # Step 3: 把 Mask Token 補好補滿
        B, L, D = x_.shape
        # ids_restore.shape[1] 就是 1024，減去可見的 L (256)，就是要補的 Mask 數量 (768)
        mask_tokens = self.mask_token.expand(B, ids_restore.shape[1] - L, -1)
        x_ = torch.cat([x_, mask_tokens], dim=1) # 拼起來變成 [B, 1024, 384]

        # Step 4: 空間還原魔法！依照 ids_restore 把打亂的積木排回原本的 3D 空間位置
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x_.shape[2]))

        # Step 5: 把 CLS Token 裝回去，並加上位置編碼
        x = torch.cat([cls_token, x_], dim=1)
        x = x + self.decoder_pos_embed

        # Step 6: 通過 Decoder 網路思考
        x = self.decoder_blocks(x)
        x = self.decoder_norm(x)

        # Step 7: 預測像素值 (移除 CLS Token，只輸出 1024 塊積木的像素)
        x = self.pred(x[:, 1:, :]) # 變成 [B, 1024, 512]

        return x

# ==========================================
# 測試區塊 
# ==========================================
if __name__ == "__main__":
    print("🚀 正在初始化 3D ABUS Decoder...")
    decoder = ABUS_3D_Decoder()
    
    # 模擬剛剛從 Encoder 吐出來的特徵與還原索引
    dummy_latent = torch.randn(4, 257, 768)
    dummy_ids_restore = torch.argsort(torch.rand(4, 1024), dim=1)
    
    # 執行解碼還原
    predicted_pixels = decoder(dummy_latent, dummy_ids_restore)
    
    print(f"🎨 Decoder 最終輸出的還原像素形狀: {predicted_pixels.shape}")