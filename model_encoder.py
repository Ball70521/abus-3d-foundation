import torch
import torch.nn as nn

class PatchEmbed3D(nn.Module):
    def __init__(self, img_size=(32, 128, 128), patch_size=(2, 16, 16), in_chans=1, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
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
        
        self.patch_embed = PatchEmbed3D(img_size, patch_size, in_chans=1, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def random_masking(self, x, mask_ratio=0.75):
        N, L, D = x.shape  
        len_keep = int(L * (1 - mask_ratio))
        
        noise = torch.rand(N, L, device=x.device)  
        ids_shuffle = torch.argsort(noise, dim=1)  
        ids_restore = torch.argsort(ids_shuffle, dim=1) 
        
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    # 💡 核心手術區：新增 extract_features 開關
    def forward(self, x, mask_ratio=0.75, extract_features=False):
        # Step 1: 變成 3D 積木 (Tokens)
        x_patch = self.patch_embed(x) 
        x = x_patch

        # Step 2: 加上位置編碼 (不含 CLS Token)
        x = x + self.pos_embed[:, 1:, :]
        
        # Step 3: 執行隨機遮蔽 (Masking)
        x, mask, ids_restore = self.random_masking(x, mask_ratio)
        
        # Step 4: 串接 [CLS] Token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # ==========================================================
        # Step 5: Transformer Blocks 處理
        # ==========================================================
        if not extract_features:
            # 【預訓練模式】: 一口氣跑完 12 層，只回傳最終結果 (相容舊版 pretrain 程式碼)
            x = self.blocks(x)
            x = self.norm(x)
            return x, mask, ids_restore
            
        else:
            # 💡【UNETR 微調模式】: 逐層手動過網，並偷偷拷貝第 3, 6, 9, 12 層的特徵
            features = []
            extract_layers = [2, 5, 8, 11] # 對應第 3, 6, 9, 12 層 (索引從 0 開始)
            
            # 遍歷 nn.TransformerEncoder 裡面的每一層
            for i, layer in enumerate(self.blocks.layers):
                x = layer(x)
                if i in extract_layers:
                    features.append(x)
            
            # 對最後一層出來的結果做最終的 LayerNorm
            features[-1] = self.norm(features[-1])
            
            # 回傳：1.最原始未進 Transformer 的特徵, 2.中間四層的高級特徵
            return x_patch, features

# ==========================================
# 測試區塊 
# ==========================================
if __name__ == "__main__":
    print("🚀 正在初始化 3D ABUS Encoder (UNETR Ready)...")
    model = ABUS_3D_Encoder(img_size=(32, 128, 128), patch_size=(2, 16, 16))
    
    dummy_input = torch.randn(4, 1, 32, 128, 128)
    print(f"📦 輸入 Tensor 形狀: {dummy_input.shape}")
    
    # 💡 測試抽取模式 (mask_ratio 設為 0.0)
    print("\n--- 啟動 UNETR 抽取模式 ---")
    x_patch, features = model(dummy_input, mask_ratio=0.0, extract_features=True)
    
    print(f"✨ 原始 Patch 特徵形狀 (Skip 0): {x_patch.shape}")
    for i, feat in enumerate(features):
        print(f"🔗 中間層特徵形狀 (Skip {i+1}): {feat.shape}")