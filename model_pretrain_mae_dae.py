import torch
import torch.nn as nn
from model_encoder import ABUS_3D_Encoder

class ABUS_3D_Decoder(nn.Module):
    def __init__(self, embed_dim=768, decoder_embed_dim=384, depth=4, num_heads=6, 
                 patch_size=(2, 16, 16), in_chans=1, crop_size=(32, 128, 128)):
        super().__init__()
        self.patch_size = patch_size
        
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        
        # 自動計算真實的 Patch 數量 (16 * 8 * 8 = 1024)
        num_patches_d = crop_size[0] // patch_size[0]
        num_patches_h = crop_size[1] // patch_size[1]
        num_patches_w = crop_size[2] // patch_size[2]
        self.num_patches = num_patches_d * num_patches_h * num_patches_w
        
        # 1024 + 1(cls) = 1025
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, decoder_embed_dim))
        
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_embed_dim, nhead=num_heads, 
            dim_feedforward=decoder_embed_dim * 4, activation="gelu", 
            batch_first=True, norm_first=True
        )
        self.decoder_blocks = nn.TransformerEncoder(decoder_layer, num_layers=depth)
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        
        # 預測還原的像素: 2 * 16 * 16 = 512
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size[0] * patch_size[1] * patch_size[2] * in_chans, bias=True)

    def forward(self, x, ids_restore):
        x = self.decoder_embed(x)
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1)
        x = x + self.decoder_pos_embed
        x = self.decoder_blocks(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x[:, 1:, :])
        return x

class ABUS_MAE_DAE_Pretrainer(nn.Module):
    def __init__(self, mask_ratio=0.75, patch_size=(2, 16, 16), crop_size=(32, 128, 128)):
        super().__init__()
        self.mask_ratio = mask_ratio
        
        # 載入你寫好的 Encoder
        self.encoder = ABUS_3D_Encoder(img_size=crop_size, patch_size=patch_size)
        self.decoder = ABUS_3D_Decoder(
            embed_dim=768, 
            patch_size=patch_size,
            crop_size=crop_size
        )

    def forward(self, noisy_imgs):
        # 💡 修正 2：極度優雅！直接呼叫你 Encoder 內建的遮蔽功能
        x_encoded, mask, ids_restore = self.encoder(noisy_imgs, mask_ratio=self.mask_ratio)
        
        # 交給 Decoder 畫圖
        pred_pixels = self.decoder(x_encoded, ids_restore)
        
        return pred_pixels, mask