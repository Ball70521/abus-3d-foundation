import torch
import torch.nn as nn
from monai.networks.nets.swin_unetr import SwinTransformer

class ABUS_SwinMAE_Encoder(SwinTransformer):
    """
    繼承 MONAI 官方的 SwinTransformer，並魔改加入 MAE 預訓練機制。
    """
    def __init__(self, img_size=(32, 128, 128), patch_size=(2, 4, 4), in_chans=1, embed_dim=48, depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24), *args, **kwargs):
        # 初始化 MONAI 官方的 Swin
        super().__init__(
            in_chans=in_chans,
            embed_dim=embed_dim,
            window_size=(7, 7, 7),
            patch_size=patch_size,
            depths=depths,       # 💡 定義 4 個階段各自的 Transformer Block 層數
            num_heads=num_heads, # 💡 定義 4 個階段各自的 Multi-head Attention 數量
            *args, **kwargs
        )
        
        # 💡 魔改 1：新增可學習的 Mask Token
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim, 1, 1, 1))
        
        # 💡 魔改 2：新增 3D 絕對位置編碼 (APE)
        self.grid_size = (
            img_size[0] // patch_size[0], 
            img_size[1] // patch_size[1], 
            img_size[2] // patch_size[2]
        )
        self.absolute_pos_embed = nn.Parameter(
            torch.zeros(1, embed_dim, self.grid_size[0], self.grid_size[1], self.grid_size[2])
        )
        
        # 參數初始化
        nn.init.trunc_normal_(self.mask_token, std=.02)
        nn.init.trunc_normal_(self.absolute_pos_embed, std=.02)

    def generate_tube_mask(self, B, D, H, W, mask_ratio, device):
        """
        💡 魔改 3：3D Tube Masking (管狀遮蔽)
        """
        N_2d = H * W
        num_mask = int(N_2d * mask_ratio)
        
        noise = torch.rand(B, N_2d, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        mask_2d = torch.ones([B, N_2d], device=device)
        mask_2d[:, :num_mask] = 0
        mask_2d = torch.gather(mask_2d, dim=1, index=ids_restore)
        
        mask_2d = mask_2d.view(B, 1, H, W)
        mask_3d = mask_2d.unsqueeze(2).expand(-1, -1, D, -1, -1)
        
        return mask_3d.bool()

    def forward_encoder(self, x, mask_ratio=0.75):
        """
        攔截並覆寫原版的特徵提取流程
        """
        # 1. 通過原版的 Patch Embedding
        x = self.patch_embed(x)
        if isinstance(x, tuple):
            x = x[0]
            
        B, C, D, H, W = x.shape
        
        # 2. 注入絕對位置編碼
        x = x + self.absolute_pos_embed
        
        # 3. 產生 Tube Mask 並進行替換
        mask_bool = self.generate_tube_mask(B, D, H, W, mask_ratio, x.device)
        mask_tokens = self.mask_token.expand(B, -1, D, H, W)
        x_masked = torch.where(mask_bool, x, mask_tokens)
        
        # 4. 依序通過 MONAI 內建的 4 個 Stages
        if hasattr(self, "pos_drop"):
            x_masked = self.pos_drop(x_masked)
            
        x0 = x_masked.contiguous() # 💡 確保記憶體連續
        
        # 💡 修正：因為 layersX 是 ModuleList，必須用 [0] 取出真正的 BasicLayer
        x1 = self.layers1[0](x0)
        x2 = self.layers2[0](x1.contiguous())
        x3 = self.layers3[0](x2.contiguous())
        x4 = self.layers4[0](x3.contiguous())
        
        # 收集特徵金字塔 (從小尺度到大尺度)
        hidden_states_out = [x0, x1, x2, x3, x4]
            
        return hidden_states_out, mask_bool

# ==========================================
# 測試區塊
# ==========================================
if __name__ == "__main__":
    print("🚀 正在初始化 魔改版 3D Swin-MAE Encoder...")
    model = ABUS_SwinMAE_Encoder(img_size=(32, 128, 128))
    
    dummy_input = torch.randn(2, 1, 32, 128, 128)
    x_patch = model.patch_embed(dummy_input)[0] if isinstance(model.patch_embed(dummy_input), tuple) else model.patch_embed(dummy_input)
    B, C, D, H, W = x_patch.shape
    
    mask_bool = model.generate_tube_mask(B, D, H, W, mask_ratio=0.75, device="cpu")
    
    print(f"📦 Patch 轉換後形狀: {x_patch.shape}")
    print(f"🎯 Tube Mask 形狀: {mask_bool.shape}")
    print(f"🧩 保留的 Token 比例: {mask_bool.float().mean().item():.2f} (預期約 0.25)")