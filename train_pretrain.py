import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import ABUS_3D_Pretrain_Dataset
from model_encoder import ABUS_3D_Encoder
from model_decoder import ABUS_3D_Decoder

# --------------------------------------------------------
# 核心魔法：把原始 3D 影像也切成積木，當作對答案的「標準解答 (Target)」
# --------------------------------------------------------
def patchify_3d(imgs, patch_size=(2, 16, 16)):
    """
    將原始影像 [B, 1, 32, 128, 128] 轉換成 [B, 1024, 512] 的形狀
    """
    p_d, p_h, p_w = patch_size
    B, C, D, H, W = imgs.shape
    
    # 維度重組大挪移
    x = imgs.reshape(B, C, D // p_d, p_d, H // p_h, p_h, W // p_w, p_w)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)
    x = x.reshape(B, (D // p_d) * (H // p_h) * (W // p_w), C * p_d * p_h * p_w)
    return x # 輸出形狀: [B, 1024, 512]

# --------------------------------------------------------
# 主程式開始
# --------------------------------------------------------
if __name__ == "__main__":
    print("🌟 啟動 3D ABUS Foundation Model 預訓練流程...")

    # 1. 硬體設定 (自動抓取你的神級顯卡)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  使用訓練裝置: {device}")

    # 2. 載入資料 (這裡先設定 batch_size=4 來測試，之後可以開到 16 或 32 榨乾 VRAM)
    RAW_DATA_DIR = "/data/flyang_storage/ABUSdata/datasets/pretrain_105G"
    dataset = ABUS_3D_Pretrain_Dataset(data_dir=RAW_DATA_DIR, crop_size=(32, 128, 128))
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4)

    # 3. 初始化你的 3D 大腦 (Encoder + Decoder) 並放到 GPU 上
    encoder = ABUS_3D_Encoder()
    decoder = ABUS_3D_Decoder()

    # 檢查看得到的 GPU 數量，如果大於 1 張，就啟動多卡平行運算 (DataParallel)
    if torch.cuda.device_count() > 1:
        print(f"🔥 偵測到 {torch.cuda.device_count()} 張顯卡！啟動 DataParallel 多卡平行運算模式！")
        encoder = nn.DataParallel(encoder)
        decoder = nn.DataParallel(decoder)

    # 將模型送上 GPU (如果有多卡，這行會把它們分配到所有可見的卡上)
    encoder = encoder.to(device)
    decoder = decoder.to(device)

    # 4. 設定優化器 (Optimizer) - Vision Transformer 標配 AdamW
    # 我們要把 Encoder 和 Decoder 的神經元權重包在一起訓練
    optimizer = optim.AdamW(list(encoder.parameters()) + list(decoder.parameters()), lr=1.5e-4, weight_decay=0.05)

    # 5. 開始訓練迴圈 (先跑 2 個 Epoch 試試水溫)
    epochs = 400
    for epoch in range(epochs):
        print(f"\n🚀 ====== 進入第 {epoch+1}/{epochs} 回合 (Epoch) ======")
        
        encoder.train()
        decoder.train()
        total_loss = 0.0
        
        for batch_idx, batch_imgs in enumerate(dataloader):
            # 將資料送上 GPU
            batch_imgs = batch_imgs.to(device) # [B, 1, 32, 128, 128]
            
            # 梯度歸零
            optimizer.zero_grad()
            
            # 前向傳播 (Forward Pass)
            latent_x, mask, ids_restore = encoder(batch_imgs, mask_ratio=0.75)
            pred_pixels = decoder(latent_x, ids_restore) # [B, 1024, 512]
            
            # 製作標準答案 (Target)
            target_pixels = patchify_3d(batch_imgs) # [B, 1024, 512]
            
            # 計算 Loss (MSE) - 只計算那 75% 被遮蔽的區域！
            loss = (pred_pixels - target_pixels) ** 2  # 計算所有像素的平方差
            loss = loss.mean(dim=-1)                   # 計算每一塊積木的平均誤差 -> [B, 1024]
            loss = (loss * mask).sum() / mask.sum()    # 乘上 mask(0和1)，代表只算被遮蔽積木的誤差，然後平均
            
            # 反向傳播與權重更新 (Backward Pass & Step)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # 每處理 10 個 batch 印一次進度
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(dataloader):
                avg_loss = total_loss / (batch_idx + 1)
                print(f"   ⚙️ Batch [{batch_idx+1}/{len(dataloader)}] | 目前平均 Loss (重建誤差): {avg_loss:.6f}")

    print("\n🎉 太神啦！你的 3D ABUS-FM 完整流程已經成功運轉了！")
    # 把這階段的成果存下來
    torch.save(encoder.state_dict(), "abus_3d_encoder_checkpoint.pth")
    torch.save(decoder.state_dict(), "abus_3d_decoder_checkpoint.pth")
    print("💾 Encoder 權重已儲存為 abus_3d_encoder_checkpoint.pth")

    