import torch
import torch.nn as nn

class PatchEmbed3D(nn.Module):
    def __init__(self, img_size=(32, 128, 128), patch_size=(2, 16, 16), in_chans=1, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
        # 動態計算積木數量
        self.grid_size = (
            img_size[0] // patch_size[0], 
            img_size[1] // patch_size[1], 
            img_size[2] // patch_size[2]
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]
        
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x

class ABUS_3D_Encoder(nn.Module):
    def __init__(self, img_size=(32, 128, 128), patch_size=(2, 16, 16), embed_dim=768, depth=12, num_heads=12):
        super().__init__()
        
        # 1. 初始化 Patch Embedding
        self.patch_embed = PatchEmbed3D(img_size, patch_size, in_chans=1, embed_dim=embed_dim)
        
        # 💡 2. 核心修正：強制向 PatchEmbed3D 索取正確的積木數量！
        num_patches = self.patch_embed.num_patches
        
        # 3. 初始化動態長度的 Positional Embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        
        # 4. Transformer Blocks
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def random_masking(self, x, mask_ratio=0.75):
        """
        MAE 的核心魔法：隨機遮蔽 3D 特徵
        """
        N, L, D = x.shape  # Batch size, Length (num_patches), Dimension
        len_keep = int(L * (1 - mask_ratio))
        
        # 產生隨機雜訊來決定哪些 Patch 要保留
        noise = torch.rand(N, L, device=x.device)  
        
        # 根據雜訊排序 (由小到大)，取得對應的 Index
        ids_shuffle = torch.argsort(noise, dim=1)  
        ids_restore = torch.argsort(ids_shuffle, dim=1) # 讓 Decoder 知道怎麼把順序拼回去
        
        # 只保留前 len_keep 個 Patch
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # 產生 mask 矩陣 (1 代表被遮蔽，0 代表保留)，給 Decoder 計算 Loss 用
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward(self, x, mask_ratio=0.75):
        # Step 1: 變成 3D 積木 (Tokens)
        x = self.patch_embed(x)
        
        # Step 2: 加上位置編碼 (不含 CLS Token)
        x = x + self.pos_embed[:, 1:, :]
        
        # Step 3: 執行隨機遮蔽 (Masking)
        x, mask, ids_restore = self.random_masking(x, mask_ratio)
        
        # Step 4: 串接 [CLS] Token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # Step 5: 通過 Transformer Blocks
        x = self.blocks(x)
        x = self.norm(x)
        
        return x, mask, ids_restore

# ==========================================
# 測試區塊 
# ==========================================
if __name__ == "__main__":
    print("🚀 正在初始化 3D ABUS Encoder...")
    model = ABUS_3D_Encoder(img_size=(32, 128, 128), patch_size=(2, 16, 16))
    
    # 模擬從 DataLoader 進來的一個 Batch [4, 1, 32, 128, 128]
    dummy_input = torch.randn(4, 1, 32, 128, 128)
    print(f"📦 輸入 Tensor 形狀: {dummy_input.shape}")
    
    # 執行前向傳播，設定 75% 遮蔽率
    latent_x, mask, ids_restore = model(dummy_input, mask_ratio=0.75)
    
    print(f"✨ 經過 75% 遮蔽與 Encoder 處理後的特徵 (Latent) 形狀: {latent_x.shape}")
    print(f"🎭 遮蔽矩陣 (Mask) 形狀: {mask.shape}")
    print(f"🔄 還原索引 (ids_restore) 形狀: {ids_restore.shape}")