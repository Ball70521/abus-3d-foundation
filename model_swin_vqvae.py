import torch
import torch.nn as nn
import torch.nn.functional as F
# 💡 只從舊檔案引入 Encoder
from model_swin_mae import ABUS_SwinMAE_Encoder 

# ==========================================
# 💡 輕量級 3D Decoder (直接寫在這裡，保持檔案獨立性)
# ==========================================
class ABUS_VQVAE_Decoder(nn.Module):
    def __init__(self, img_size=(64, 64, 64), embed_dim=768, out_chans=1):
        super().__init__()
        self.up1 = nn.ConvTranspose3d(embed_dim, 384, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose3d(384, 192, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose3d(192, 96, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose3d(96, 48, kernel_size=2, stride=2)
        
        self.final_up = nn.Upsample(size=img_size, mode='trilinear', align_corners=False)
        self.head = nn.Conv3d(48, out_chans, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.gelu(self.up1(x))
        x = F.gelu(self.up2(x))
        x = F.gelu(self.up3(x))
        x = F.gelu(self.up4(x))
        x = self.final_up(x)
        x = self.head(x) 
        return x

# ==========================================
# 💡 核心外掛：3D 向量量化器 (Vector Quantizer / 密碼本)
# ==========================================
class VectorQuantizer3D(nn.Module):
    def __init__(self, num_embeddings=1024, embedding_dim=256, commitment_cost=0.25):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost

        # 📖 建立字典 (Codebook)
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)
        self.embedding.weight.data.uniform_(-1/self.num_embeddings, 1/self.num_embeddings)

    def forward(self, inputs):
        # 1. 調整維度以利計算距離 [B, C, D, H, W] -> [B, D, H, W, C]
        inputs = inputs.permute(0, 2, 3, 4, 1).contiguous()
        input_shape = inputs.shape
        flat_inputs = inputs.view(-1, self.embedding_dim)

        # 2. 計算與字典中所有單字的距離
        distances = (torch.sum(flat_inputs**2, dim=1, keepdim=True)
                    + torch.sum(self.embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_inputs, self.embedding.weight.t()))

        # 3. 查字典：找出距離最近的單字編號
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)

        # 4. 提取對應的字典單字
        quantized = torch.matmul(encodings, self.embedding.weight).view(input_shape)

        # 💡 VQ-VAE 專屬 Loss
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        vq_loss = q_latent_loss + self.commitment_cost * e_latent_loss

        # 💡 直通估計器 (STE)
        quantized = inputs + (quantized - inputs).detach()

        # 轉回 [B, C, D, H, W]
        quantized = quantized.permute(0, 4, 1, 2, 3).contiguous()

        return quantized, vq_loss, encoding_indices

# ==========================================
# 🚀 頂層架構：Swin VQ-VAE
# ==========================================
class ABUS_3D_Swin_VQVAE(nn.Module):
    def __init__(self, img_size=(64, 64, 64), num_embeddings=1024, embedding_dim=256): 
        super().__init__()
        
        # 1. 沿用 Swin Encoder
        self.encoder = ABUS_SwinMAE_Encoder(img_size=img_size)
        
        # 2. 降維器
        self.pre_quant_conv = nn.Conv3d(768, embedding_dim, kernel_size=1)
        
        # 3. 字典 (Codebook)
        self.quantizer = VectorQuantizer3D(num_embeddings, embedding_dim)
        
        # 4. 升維器
        self.post_quant_conv = nn.Conv3d(embedding_dim, 768, kernel_size=1)
        
        # 5. 💡 使用我們剛剛寫在上面的 Decoder
        self.decoder = ABUS_VQVAE_Decoder(img_size=img_size, embed_dim=768, out_chans=1)
        
    def forward(self, imgs):
        # 💡 VQ-VAE 不做遮蔽，直接看全圖
        features, _ = self.encoder.forward_encoder(imgs, mask_ratio=0.0)
        
        latent = features[-1] 
        
        # 查字典流程
        z = self.pre_quant_conv(latent)
        quantized_z, vq_loss, _ = self.quantizer(z)
        quantized_latent = self.post_quant_conv(quantized_z)
        
        # 重建影像
        pred = self.decoder(quantized_latent)
        
        return pred, vq_loss

# ==========================================
# 測試區塊 
# ==========================================
if __name__ == "__main__":
    print("🚀 啟動 Foundation Model: Swin-VQVAE 產線單元測試...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = ABUS_3D_Swin_VQVAE(img_size=(64, 64, 64), num_embeddings=1024).to(device)
    dummy_imgs = torch.randn(2, 1, 64, 64, 64).to(device)
    
    pred, vq_loss = model(dummy_imgs)
    
    print(f"📦 輸入影像: {dummy_imgs.shape}")
    print(f"🎯 重建影像: {pred.shape}")
    print(f"🔥 VQ 字典 Loss: {vq_loss.item():.4f}")
    print("✅ Swin-VQVAE 產線閉環成功！不會再有 Import 錯誤啦。")