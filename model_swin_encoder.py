import torch
import torch.nn as nn
from monai.networks.nets.swin_unetr import SwinTransformer

class ABUS_3D_SwinEncoder(SwinTransformer):
    """
    專為分割微調設計的 Swin Encoder。
    繼承 MONAI 官方架構，保留預訓練的絕對位置編碼 (APE)，但拔除 MAE 遮蔽邏輯。
    """
    def __init__(self, img_size=(32, 128, 128), patch_size=(4, 4, 4), in_chans=1, embed_dim=48, depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24), *args, **kwargs):
        super().__init__(
            in_chans=in_chans,
            embed_dim=embed_dim,
            window_size=(7, 7, 7),
            patch_size=patch_size,
            depths=depths,
            num_heads=num_heads,
            *args, **kwargs
        )
        # 💡 關鍵：必須保留絕對位置編碼的參數，才能載入預訓練的空間記憶！
        self.grid_size = (
            img_size[0] // patch_size[0], 
            img_size[1] // patch_size[1], 
            img_size[2] // patch_size[2]
        )
        self.absolute_pos_embed = nn.Parameter(
            torch.zeros(1, embed_dim, self.grid_size[0], self.grid_size[1], self.grid_size[2])
        )

    def forward(self, x, extract_features=True):
        x = self.patch_embed(x)
        if isinstance(x, tuple):
            x = x[0]
            
        # 注入絕對位置記憶
        x = x + self.absolute_pos_embed
        
        if hasattr(self, "pos_drop"):
            x = self.pos_drop(x)
            
        x0 = x.contiguous()
        x1 = self.layers1[0](x0)
        x2 = self.layers2[0](x1.contiguous())
        x3 = self.layers3[0](x2.contiguous())
        x4 = self.layers4[0](x3.contiguous())
        
        if extract_features:
            # 吐出完美的多尺度特徵金字塔
            return [x0, x1, x2, x3, x4]
        return x4