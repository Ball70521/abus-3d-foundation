import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3" 
import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import wandb
import glob
import math
import random
from scipy.ndimage import gaussian_filter

from models.model_swin_simmim import ABUS_3D_Swin_SimMIM
from models.model_swin_mae import ABUS_3D_SwinMAE
from models.model_mae import ABUS_3D_ViT_MAE
from models.model_swin_lejepa import ABUS_3D_Swin_LeJEPA
from models.model_convnext_v2_3d import ConvNeXtV2_SimMIM_DAE
from models.model_convnext_v2_3d import ConvNeXtV2_DualObjective_Pretrainer
from models.model_convnext_v2_lejepa import ConvNeXt_SwinJEPA_Alignment
from models.model_dual_foundation import ConvNeXt_Dual_Foundation
from models.model_convnext_mamba_3d import ConvNeXt_Mamba_3D_Encoder, ConvNeXtMamba_SimMIM_Wrapper
# ==========================================
# 🏭 預訓練模型兵工廠 (Factory Pattern)
# ==========================================
def build_pretrain_model(config, device):
    model_name = config.model_name
    img_size = tuple(config.crop_size)
    patch_size = tuple(config.get("patch_size", [4, 4, 4]))
    stg = config.get("mamba_stage", 2)
    f_type = config.get("fusion_type", "channel_spatial")
    print(f"🏭 預訓練兵工廠啟動，正在組裝: {model_name}...")
    
    if model_name == "Swin_SimMIM":
        model = ABUS_3D_Swin_SimMIM(img_size=img_size, patch_size=patch_size)
        
    elif model_name == "Swin_MAE":
        use_edge = config.get("use_edge_target", False) 
        print(f"   🔧 [Swin_MAE] 學長邊緣特調模式: {'開啟 🟢' if use_edge else '關閉 🔴'}")
        model = ABUS_3D_SwinMAE(img_size=img_size, patch_size=patch_size, use_edge_target=use_edge)
        
    elif model_name == "ViT_MAE":
        model = ABUS_3D_ViT_MAE(img_size=img_size, patch_size=patch_size)
    
    elif model_name == "Swin_LeJEPA":
        model = ABUS_3D_Swin_LeJEPA(img_size=img_size, patch_size=patch_size)
    elif config.model_name == "ConvNeXt_V2":
        model = ConvNeXtV2_SimMIM_DAE(
            img_size=tuple(config.img_size),
            in_chans=config.in_chans,
            embed_dim=config.embed_dim
        )
    elif config.model_name == "ConvNeXt_DualObj":
        model = ConvNeXtV2_DualObjective_Pretrainer(
            img_size=tuple(config.img_size),
            in_chans=config.in_chans,
            embed_dim=config.embed_dim
        )
    elif config.model_name == "ConvNeXt_SwinJEPA_Alignment":
        model = ConvNeXt_SwinJEPA_Alignment(
            img_size=tuple(config.img_size),
            in_chans=config.in_chans,
            cnn_dims=config.get("cnn_dims", [96, 192, 384, 768]),
            jepa_embed_dim=config.get("jepa_embed_dim", 48)
        )
    elif config.model_name == "ConvNeXt_Dual_Foundation":
        model = ConvNeXt_Dual_Foundation(
            img_size=tuple(config.img_size),
            in_chans=config.in_chans,
            cnn_dims=config.get("cnn_dims", [96, 192, 384, 768]),
            jepa_embed_dim=config.get("jepa_embed_dim", 48)
        )
    elif config.model_name == "ConvNeXt_Mamba_SimMIM":
        stg = config.get("mamba_stage", 2)
        f_type = config.get("fusion_type", "channel_spatial")
        
        encoder = ConvNeXt_Mamba_3D_Encoder(
            in_chans=1, depths=[3, 3, 9, 3], dims=[96, 192, 384, 768],
            mamba_stage=stg, fusion_type=f_type
        )
        
        model = ConvNeXtMamba_SimMIM_Wrapper(encoder, in_chans=1, embed_dim=96)
    elif model_name == "STUNet_DAE":
        raise NotImplementedError("STU-Net 預訓練尚未實作")
        
    else:
        raise ValueError(f"❌ 找不到指定的預訓練模型: {model_name}")
        
    return model.to(device)


# ==========================================
# 📦 預訓練無標註資料集 (DAE 髒圖生成器)
# ==========================================
class ABUS_Unlabeled_Dataset(Dataset):
    def __init__(self, img_dir, crop_size=(128, 128, 128), use_dae=False):
        self.img_dir = img_dir
        self.crop_size = crop_size
        self.file_list = sorted(glob.glob(os.path.join(img_dir, '*.npy')))
        self.use_dae = use_dae
        print(f"📦 預訓練資料集載入完成，共 {len(self.file_list)} 個案例。")

    def __len__(self):
        return len(self.file_list)

    def add_ultrasound_noise(self, img_array):
        noisy_img = img_array.copy().astype(np.float32)
        if random.random() < 0.5: 
            speckle_noise = np.random.normal(0, 0.15, noisy_img.shape) 
            noisy_img = noisy_img * (1 + speckle_noise)
        if random.random() < 0.3: 
            gauss_noise = np.random.normal(0, 10, noisy_img.shape) 
            noisy_img = noisy_img + gauss_noise
        if random.random() < 0.2: 
            sigma = random.uniform(0.5, 1.5)
            noisy_img = gaussian_filter(noisy_img, sigma=sigma)
        noisy_img = np.clip(noisy_img, 0, 255)
        return noisy_img

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        img = np.load(file_path, mmap_mode='r')
        d, h, w = img.shape
        cd, ch, cw = self.crop_size

        pad_d = max(0, cd - d)
        pad_h = max(0, ch - h)
        pad_w = max(0, cw - w)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            img = np.pad(img, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            d, h, w = img.shape

        start_d = np.random.randint(0, max(1, d - cd + 1))
        start_h = np.random.randint(0, max(1, h - ch + 1))
        start_w = np.random.randint(0, max(1, w - cw + 1))

        clean_crop = img[start_d:start_d+cd, start_h:start_h+ch, start_w:start_w+cw]
        if self.use_dae:
            noisy_crop = self.add_ultrasound_noise(clean_crop)
        else:
            noisy_crop = clean_crop
        
        clean_tensor = torch.from_numpy(clean_crop.copy()).float().unsqueeze(0) / 255.0
        noisy_tensor = torch.from_numpy(noisy_crop.copy()).float().unsqueeze(0) / 255.0

        return noisy_tensor, clean_tensor


# ==========================================
# 🚀 主預訓練產線
# ==========================================
if __name__ == "__main__":
    print("🌟 啟動 ABUS Foundation Model: Config-Driven 預訓練產線...")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="YAML 設定檔路徑")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        yaml_config = yaml.safe_load(f)

    wandb.init(
        project=yaml_config.get("project_name", "ABUS_Foundation_Model"),
        name=yaml_config["run_name"],
        tags=yaml_config.get("tags", ["Pretrain"]),
        config=yaml_config
    )
    config = wandb.config
    
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    IMG_DIR = config.get("img_dir", "../ABUSdata/datasets/pretrain_fix")
    crop_size_tuple = tuple(config.crop_size)
    
    dataset = ABUS_Unlabeled_Dataset(
        img_dir=IMG_DIR, 
        crop_size=crop_size_tuple, 
        use_dae=(config.get("dae_weight", 0.0) > 0)
    )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    model = build_pretrain_model(config, device)
    
    if torch.cuda.device_count() > 1:
        print(f"🔥 偵測到 {torch.cuda.device_count()} 張 GPU，啟動 DataParallel 並行運算！")
        model = nn.DataParallel(model)

    optimizer = optim.AdamW(model.parameters(), lr=float(config.learning_rate), betas=(0.9, 0.999), weight_decay=float(config.weight_decay))
    
    def lr_lambda(epoch):
        if epoch < config.warmup_epochs:
            return float(epoch) / float(max(1, config.warmup_epochs))
        progress = float(epoch - config.warmup_epochs) / float(max(1, config.epochs - config.warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_loss = float('inf')
    global_step = 0
    
    for epoch in range(config.epochs):
        print(f"\n🚀 ====== [{config.model_name}] 預訓練 第 {epoch+1}/{config.epochs} 回合 ======")
        model.train()
        epoch_loss_sum = 0.0
        optimizer.zero_grad()
        
        for batch_idx, (batch_noisy, batch_clean) in enumerate(dataloader):
            batch_noisy = batch_noisy.to(device)
            batch_clean = batch_clean.to(device)
            
            # --- 💡 處理不同模型的輸出差異 ---
            if config.model_name == "Swin_SimMIM":
                pred_imgs, mask_bool = model(batch_noisy, mask_ratio=config.mask_ratio)
                mask_upsampled = F.interpolate(mask_bool.float(), size=crop_size_tuple, mode='nearest')
                masked_regions = 1.0 - mask_upsampled
                pixel_loss = F.l1_loss(pred_imgs, batch_clean, reduction='none')
                loss_mim = (pixel_loss * masked_regions).sum() / (masked_regions.sum() + 1e-8)
                loss_dae = (pixel_loss * mask_upsampled).sum() / (mask_upsampled.sum() + 1e-8)
                loss = loss_mim + config.dae_weight * loss_dae
                
            elif config.model_name == "Swin_MAE": 
                loss, pred_imgs, mask_bool = model(batch_noisy, mask_ratio=config.mask_ratio)
                loss = loss.mean()
                
            elif config.model_name == "ViT_MAE": 
                loss, pred_imgs, mask_bool = model(imgs=batch_noisy, target_imgs=batch_clean, mask_ratio=config.mask_ratio)
                loss = loss.mean()
                
            elif config.model_name == "Swin_LeJEPA":
                global_step += 1
                lambd = config.get("lambda_sigreg", 0.5)
                
                # 💡 [新增] 判斷是否開啟 DAE，如果有，就把 batch_clean 餵給模型當解答
                use_dae = config.get("dae_weight", 0.0) > 0
                clean_input = batch_clean if use_dae else None
                
                # 💡 將 clean_input 傳進 forward 裡面
                loss, masked_feat, mask_grid = model(batch_noisy, imgs_clean=clean_input, global_step=global_step, mask_ratio=config.mask_ratio, lambd=lambd)
                loss = loss.mean()
            elif config.model_name == "ConvNeXt_V2":
                # 💡 1. 動態生成 3D Mask (對應 Stem 降維 4 倍後的 16x16x16 空間)
                B, _, D, H, W = batch_noisy.shape
                fD, fH, fW = D // 4, H // 4, W // 4
                num_patches = fD * fH * fW
                num_mask = int(num_patches * config.mask_ratio)
                
                mask = torch.zeros(B, num_patches, device=device, dtype=torch.bool)
                for i in range(B):
                    idx = torch.randperm(num_patches)[:num_mask]
                    mask[i, idx] = True
                mask_grid = mask.view(B, fD, fH, fW)
                
                # 💡 2. CNN 前向傳播 (傳入影像與 Mask，模型會自動把對應區域替換成 Mask Token)
                pred_imgs = model(batch_noisy, mask=mask_grid)
                
                # 💡 3. 計算 Loss (SimMIM+DAE 精神：直接對整張圖算 L1 Loss，強迫重建乾淨影像)
                loss = F.l1_loss(pred_imgs, batch_clean)
            elif config.model_name == "ConvNeXt_DualObj":
                # 1. 動態生成 3D Mask (與純 SimMIM 相同)
                B, _, D, H, W = batch_noisy.shape
                fD, fH, fW = D // 4, H // 4, W // 4
                num_patches = fD * fH * fW
                num_mask = int(num_patches * config.mask_ratio)
                
                mask = torch.zeros(B, num_patches, device=device, dtype=torch.bool)
                for i in range(B):
                    idx = torch.randperm(num_patches)[:num_mask]
                    mask[i, idx] = True
                mask_grid = mask.view(B, fD, fH, fW)
                
                # 2. 啟動雙生大腦！獲得重建圖、預測特徵、標準答案特徵
                # 注意：Student 看髒圖 (batch_noisy)，Teacher 看乾淨原圖 (batch_clean) 建立語義！
                x_rec, student_pred_feat, teacher_latent = model(batch_noisy, batch_clean, mask=mask_grid)
                
                # 3. 計算 任務 A：像素重建 Loss (L1 Loss)
                loss_pixel = F.l1_loss(x_rec, batch_clean)
                
                # 4. 計算 任務 B：特徵對齊 Loss (Cosine Similarity)
                # 使用 F.cosine_similarity 並取負值，因為優化器是讓 Loss 越小越好 (-1 代表完全同向)
                # 維度是在 channel 維度 (dim=1) 進行計算，然後對空間維度取平均
                cos_sim = F.cosine_similarity(student_pred_feat, teacher_latent, dim=1)
                loss_feature = -cos_sim.mean()
                
                # 5. 總和 Loss (使用 config.feature_weight 控制兩者的比例)
                loss = loss_pixel + config.get("feature_weight", 1.0) * loss_feature
            elif config.model_name == "ConvNeXt_SwinJEPA_Alignment":
                global_step += 1
                
                loss, align_loss, sigreg_loss = model(
                    batch_noisy, 
                    batch_clean, 
                    global_step=global_step, 
                    mask_ratio=config.mask_ratio,
                    lambda_sigreg=config.get("lambda_sigreg", 0.5)
                )
                
                loss = loss.mean()
                align_loss = align_loss.mean()
                sigreg_loss = sigreg_loss.mean()
                
                wandb.log({
                    "Loss/Align (Teacher-Student)": align_loss.item(),
                    "Loss/SIGReg (Anti-Collapse)": sigreg_loss.item(),
                }, commit=False) # commit=False 讓它跟後面的 epoch 數據合併成同一筆
            elif config.model_name == "ConvNeXt_Dual_Foundation":
                global_step += 1
                # 因為可能被 DataParallel 包裝，回傳的是 Tensor，我們要用 .mean() 把雙卡的 Loss 合併
                total_loss, align_loss, sigreg_loss, recon_loss = model(
                    batch_noisy, 
                    batch_clean, 
                    global_step=global_step, 
                    mask_ratio=config.mask_ratio,
                    lambda_align=config.get("lambda_align", 1.0),
                    lambda_sigreg=config.get("lambda_sigreg", 0.5),
                    lambda_recon=config.get("lambda_recon", 1.0)
                )
                loss = total_loss.mean()
                
                # 獨立監控三種 Loss 的拔河狀態
                wandb.log({
                    "Loss/Align (Teacher-Student)": align_loss.mean().item(),
                    "Loss/SIGReg (Anti-Collapse)": sigreg_loss.mean().item(),
                    "Loss/Recon (Pixel DAE)": recon_loss.mean().item(),
                }, commit=False)
            elif config.model_name == "ConvNeXt_Mamba_SimMIM":
                # 💡 1. 動態生成 3D Mask (對應 Stem 降維 4 倍後的 16x16x16 空間)
                B, _, D, H, W = batch_noisy.shape
                fD, fH, fW = D // 4, H // 4, W // 4
                num_patches = fD * fH * fW
                num_mask = int(num_patches * config.mask_ratio)
                
                mask = torch.zeros(B, num_patches, device=device, dtype=torch.bool)
                for i in range(B):
                    idx = torch.randperm(num_patches)[:num_mask]
                    mask[i, idx] = True
                mask_grid = mask.view(B, fD, fH, fW)
                
                # 💡 2. Mamba 前向傳播與重建
                pred_imgs = model(batch_noisy, mask=mask_grid)
                
                # 💡 3. 計算 L1 重建 Loss (對抗髒圖雜訊)
                loss = F.l1_loss(pred_imgs, batch_clean)
            elif config.model_name == "STUNet_DAE":
                pass
            # ---------------------------------
            
            (loss / config.accumulation_steps).backward()
            
            if ((batch_idx + 1) % config.accumulation_steps == 0) or ((batch_idx + 1) == len(dataloader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                if config.model_name == "ConvNeXt_DualObj":
                    # 處理 DataParallel 的包裝問題
                    base_model = model.module if isinstance(model, nn.DataParallel) else model
                    # 使用預設的 0.996 動量進行更新
                    base_model.update_teacher(momentum=config.get("ema_momentum", 0.996))
                
                optimizer.zero_grad()
                
            epoch_loss_sum += loss.item()
            
            wandb.log({
                "epoch": epoch + 1,
                "pretrain_loss": loss.item(),
                "learning_rate": optimizer.param_groups[0]['lr']
            })
            
            if (batch_idx + 1) % 10 == 0:
                print(f"   🎯 Batch [{batch_idx+1}/{len(dataloader)}] | {config.model_name} Loss: {loss.item():.4f}")

        avg_loss = epoch_loss_sum / len(dataloader)
        scheduler.step()
        
        print(f"📊 第 {epoch+1} 回合結束 | 平均 Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        os.makedirs("weights", exist_ok=True)
        save_latest = f"pretrain_{config.run_name}_latest.pth"
        latest_path = os.path.join("weights", save_latest)
        torch.save(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict(), latest_path)
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = config.get("save_path", os.path.join("weights", f"pretrain_{config.run_name}_best.pth"))
            
            # 存下完整的 Checkpoint (用來日後恢復訓練)
            model_to_save = model.module if isinstance(model, nn.DataParallel) else model
            torch.save(model_to_save.state_dict(), best_path)
            
            if config.model_name in ["ConvNeXt_SwinJEPA_Alignment", "ConvNeXt_Dual_Foundation", "ConvNeXt_Mamba_SimMIM"]:
                student_only_path = os.path.join("weights", f"FM_ConvNeXt_Student_{config.run_name}.pth")
                
                # 判斷要抽取的對象名稱 (因為 Mamba Wrapper 叫 encoder，DualObj 叫 student_encoder)
                if hasattr(model_to_save, "student_encoder"):
                    student_weights = model_to_save.student_encoder.state_dict()
                else:
                    student_weights = model_to_save.encoder.state_dict()
                    
                torch.save(student_weights, student_only_path)
                print(f"🌟 已成功萃取 Foundation Model 學生權重至: {student_only_path}")

            print(f"🎉 發現更低的 Loss，已更新最佳權重至 {best_path}")

    print("\n🏆 主預訓練產線全數執行完畢！")
    wandb.finish()