import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3" # 依照你的顯卡配置調整
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import wandb

# 載入我們剛剛寫好的模組
from dataset_pretrain_mae_dae import ABUS_Pretrain_Dataset
from model_pretrain_mae_dae import ABUS_MAE_DAE_Pretrainer

def patchify(imgs, patch_size=(16, 16, 16)):
    """
    💡 3D 空間切割器
    將 [N, 1, 32, 128, 128] 的完整影像
    轉換成 [N, 128, 4096] 的積木序列，用來跟 Decoder 的輸出對答案。
    """
    p_d, p_h, p_w = patch_size
    N, C, D, H, W = imgs.shape
    
    # 計算各維度能切出幾個 Patch
    num_d, num_h, num_w = D // p_d, H // p_h, W // p_w
    
    # 重新排列矩陣維度 (這是 3D Vision 中非常經典的 Reshape 技巧)
    x = imgs.reshape(N, C, num_d, p_d, num_h, p_h, num_w, p_w)
    x = x.permute(0, 2, 4, 6, 3, 5, 7, 1) # [N, num_d, num_h, num_w, p_d, p_h, p_w, C]
    x = x.reshape(N, num_d * num_h * num_w, p_d * p_h * p_w * C) # [N, 128, 4096]
    return x

if __name__ == "__main__":
    print("🌟 啟動 ABUS 3D 無監督雙重預訓練 (MAE + DAE)...")
    
    # 1. 初始化 WandB
    wandb.init(
        project="ABUS_3D_Pretraining",
        name="MAE_DAE_Speckle_Pretrain_400ep",
        config={
            "learning_rate": 1.5e-4, 
            "weight_decay": 0.05,
            "epochs": 400,
            "batch_size": 4,         
            "accumulation_steps": 8, 
            "mask_ratio": 0.75,
            "noise_std": 0.2,
            "patch_size": (2, 16, 16),
            "crop_size": (32, 128, 128)
        }
    )
    config = wandb.config
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 2. 準備無標註資料集
    # 💡 這裡指向你的訓練影像資料夾，不需要 Mask！
    IMG_DIR = "/data/flyang_storage/ABUSdata/datasets/pretrain_105G"
    
    dataset = ABUS_Pretrain_Dataset(
        img_dir=IMG_DIR, 
        crop_size=config.crop_size, 
        noise_std=config.noise_std
    )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True)

    # 3. 初始化複合模型
    model = ABUS_MAE_DAE_Pretrainer(mask_ratio=config.mask_ratio)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    # 4. 優化器設定 (預訓練不用差分學習率，全體一起訓練)
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    # ==========================================
    # 🚀 訓練大迴圈
    # ==========================================
    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        
        print(f"\n🔥 ====== 進入第 {epoch+1}/{config.epochs} 回合 (Pre-training) ======")
        
        for batch_idx, (noisy_imgs, clean_imgs) in enumerate(dataloader):
            noisy_imgs = noisy_imgs.to(device)
            clean_imgs = clean_imgs.to(device)
            
            # 💡 模型吃進去的是「髒圖」，吐出來的是「預測的像素」與「遮蔽標籤」
            pred_pixels, mask = model(noisy_imgs)
            
            # 把「乾淨的原圖」切成積木，準備對答案
            target_pixels = patchify(clean_imgs, patch_size=config.patch_size)
            
            # ----------------------------------------------------
            # 💡 終極 Loss 計算：MSE 均方誤差 (全體積木計算)
            # ----------------------------------------------------
            # 標準的 MAE 只算被挖掉的 75% 誤差。
            # 但因為我們有 DAE 任務，那 25% 沒被挖掉的積木是「帶有雜訊的」！
            # 為了逼迫模型學會去噪，我們要求它輸出的 100% 積木都要跟「乾淨原圖」一模一樣。
            loss_all = (pred_pixels - target_pixels) ** 2
            loss = loss_all.mean() # 計算所有像素的 MSE
            
            # 梯度累積與反向傳播
            loss = loss / config.accumulation_steps
            loss.backward()
            
            if ((batch_idx + 1) % config.accumulation_steps == 0) or ((batch_idx + 1) == len(dataloader)):
                # 梯度裁剪防護罩
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                
            real_batch_loss = loss.item() * config.accumulation_steps
            total_loss += real_batch_loss
            
            # 回報進度
            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == len(dataloader):
                print(f"   🎯 Batch [{batch_idx+1}/{len(dataloader)}] | MSE Loss: {real_batch_loss:.4f}")
                wandb.log({
                    "epoch": epoch + 1,
                    "mse_loss": real_batch_loss,
                    "learning_rate": optimizer.param_groups[0]['lr']
                })
                
        # ----------------------------------------------------
        # 💾 存檔機制
        # ----------------------------------------------------
        avg_loss = total_loss / len(dataloader)
        print(f"📊 第 {epoch+1} 回合結束 | 平均 MSE 誤差: {avg_loss:.4f}")
        
        # 💡 新增：自動建立專屬的預訓練權重資料夾
        save_dir = "weights/pretrained_mae_dae"
        os.makedirs(save_dir, exist_ok=True)
        
        # 每個 Epoch 都更新最新的大腦
        save_name = os.path.join(save_dir, "abus_3d_mae_dae_latest.pth")
        if isinstance(model, nn.DataParallel):
            torch.save(model.module.state_dict(), save_name)
        else:
            torch.save(model.state_dict(), save_name)
            
        # 每 50 個 Epoch 存一個里程碑 (方便以後看哪一個階段的權重微調效果最好)
        if (epoch + 1) % 50 == 0:
            milestone_name = os.path.join(save_dir, f"abus_3d_mae_dae_ep{epoch+1}.pth")
            if isinstance(model, nn.DataParallel):
                torch.save(model.module.state_dict(), milestone_name)
            else:
                torch.save(model.state_dict(), milestone_name)
            print(f"🏆 達成里程碑！已儲存 {milestone_name}")

    wandb.finish()
    print("🎉 MAE + DAE 400 回合預訓練正式完成！")