import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3"
import yaml
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb

from dataset_seg_fixed import ABUS_MultiFile_Dataset 
from models.model_swin_encoder import ABUS_3D_SwinEncoder
from models.model_vit_segmentation import ABUS_ViT_UNETR
from models.model_segmentation import ABUS_Swin_UNETR
from models.model_convnext_v2_3d import ConvNeXtV2_3D_Encoder
from models.model_convnext_unetr import ABUS_ConvNeXt_UNETR
from models.model_convnext_mamba_3d import ConvNeXt_Mamba_3D_Encoder

# ==========================================
# 🏭 分割兵工廠 (Segmentation Factory)
# ==========================================
def build_segmentation_model(model_name, img_size, pretrained_path=None, device="cuda"):
    print(f"🏭 分割兵工廠啟動，正在組裝: {model_name}...")
    
    if model_name == "Swin_UNETR":
        encoder = ABUS_3D_SwinEncoder(img_size=img_size)
        if pretrained_path and os.path.exists(pretrained_path):
            print(f"🧠 [{model_name}] 正在解析上帝之腦: {pretrained_path}")
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            clean_encoder_weights = {}
            for k, v in checkpoint.items():
                if any(noise in k for noise in ['mask_token', 'sigreg', 'decoder', 'head']):
                    continue
                raw_key = k.replace("encoder.", "") if k.startswith("encoder.") else k
                clean_encoder_weights[raw_key] = v
            missing, unexpected = encoder.load_state_dict(clean_encoder_weights, strict=False)
            print(f"✅ [{model_name}] Encoder 知識灌輸完成！")
        model = ABUS_Swin_UNETR(encoder=encoder)
            
    elif model_name == "ViT_UNETR":
        model = ABUS_ViT_UNETR(img_size=img_size, patch_size=(4, 4, 4))
        
    elif model_name == "ConvNeXt_UNETR":
        # 1. 建立空的大腦 (Encoder)
        encoder = ConvNeXtV2_3D_Encoder(in_chans=1, dims=[96, 192, 384, 768])
        
        # [終極安全載入機制]：支援 Foundation Model 的無縫接軌
        if pretrained_path and os.path.exists(pretrained_path):
            print(f"🧠 [{model_name}] 正在解析上帝之腦: {pretrained_path}")
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            
            clean_encoder_weights = {}
            for k, v in checkpoint.items():
                # 過濾掉預訓練大腦的雜質
                if any(noise in k for noise in ['mask_token', 'sigreg', 'decoder', 'head', 'bridge', 'predictor', 'teacher']):
                    continue
                
                # 智慧抹除前綴
                raw_key = k
                if raw_key.startswith("student_encoder."): raw_key = raw_key.replace("student_encoder.", "")
                elif raw_key.startswith("encoder."): raw_key = raw_key.replace("encoder.", "")
                elif raw_key.startswith("module."): raw_key = raw_key.replace("module.", "")
                
                clean_encoder_weights[raw_key] = v
                
            # 灌輸知識並嚴格監控
            missing, unexpected = encoder.load_state_dict(clean_encoder_weights, strict=False)
            print(f"✅ [{model_name}] Encoder 知識灌輸完成！")
            
            # 💡 [關鍵監控] 確認沒有漏掉重要卷積層
            filtered_missing = [m for m in missing if 'mask_token' not in m]
            if filtered_missing:
                print(f"   ⚠️ [注意] 缺少的權重 (Missing): {filtered_missing}")
            if unexpected:
                print(f"   ⚠️ [注意] 多出的權重 (Unexpected): {unexpected}")

        # 2. 裝入 U-Net 身體 (加上龐大的 Decoder)
        model = ABUS_ConvNeXt_UNETR(encoder=encoder, num_classes=2)
    elif model_name == "ConvNeXt_Mamba_UNETR":
        # 1. 建立空的大腦
        encoder = ConvNeXt_Mamba_3D_Encoder(depths=[3, 3, 9, 3], dims=[96, 192, 384, 768])
        
        # 2. 掛載預訓練大腦 (把剛才的 400 epochs 知識灌進去！)
        if pretrained_path and os.path.exists(pretrained_path):
            print(f"🧠 [{model_name}] 正在掛載 Mamba 預訓練大腦權重: {pretrained_path}")
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            
            # 過濾掉可能不小心存進來的雜質
            clean_weights = {}
            for k, v in checkpoint.items():
                if any(noise in k for noise in ['decoder', 'head', 'bridge', 'predictor']):
                    continue
                # 抹除前綴
                raw_key = k.replace("student_encoder.", "").replace("encoder.", "").replace("module.", "")
                clean_weights[raw_key] = v
                
            missing, unexpected = encoder.load_state_dict(clean_weights, strict=False)
            print(f"✅ [{model_name}] Mamba Encoder 知識灌輸完成！")
            
            # 監控缺失的層
            if missing:
                print(f"   ⚠️ [注意] 缺少的權重 (Missing): {missing}")

        # 3. 裝上 UNETR 身體
        model = ABUS_ConvNeXt_UNETR(encoder=encoder, num_classes=2)
    else:
        raise ValueError(f"❌ 找不到指定的分割模型: {model_name}")

    return model.to(device)


class TverskyFocal_Loss(nn.Module):
    def __init__(self, alpha=0.8, beta=0.2, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = torch.nn.functional.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss) 
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()

        probs = torch.softmax(logits, dim=1)[:, 1, ...] 
        targets_fg = (targets > 0).float() 
        
        smooth = 1.0 
        tp = (probs * targets_fg).sum(dim=[1, 2, 3]) 
        fp = (probs * (1.0 - targets_fg)).sum(dim=[1, 2, 3]) 
        fn = ((1.0 - probs) * targets_fg).sum(dim=[1, 2, 3]) 
        
        tversky_score = (tp + smooth) / (tp + self.alpha * fp + self.beta * fn + smooth)
        tversky_loss = 1.0 - tversky_score.mean()
        
        return focal_loss, tversky_score.mean(), focal_loss + tversky_loss


class DiceCE_Loss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets.squeeze(1).long())
        probs = torch.softmax(logits, dim=1)[:, 1, ...] 
        targets_fg = (targets > 0).float()
        
        smooth = 1e-5
        intersection = (probs * targets_fg).sum(dim=[1, 2, 3])
        union = probs.sum(dim=[1, 2, 3]) + targets_fg.sum(dim=[1, 2, 3])
        
        dice_score = (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = 1.0 - dice_score.mean()
        return ce_loss, dice_score.mean(), ce_loss + dice_loss


# ==========================================
# 🚀 主微調產線 (Config-Driven)
# ==========================================
if __name__ == "__main__":
    print("🌟 啟動 ABUS Foundation Model: 設定驅動微調產線...")
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--config", type=str, required=True, help="YAML 設定檔路徑") # 💡 接收外部 YAML
    args = parser.parse_args()

    # 1. 讀取 SSOT 設定檔
    with open(args.config, "r") as f:
        yaml_config = yaml.safe_load(f)

    # 2. 讀取 K-Fold 切分計畫
    with open(yaml_config.get("k_fold_plan", "kfold_plan.json"), "r") as f:
        plans = json.load(f)
    current_plan = next(p for p in plans if p["fold"] == args.fold)

    # 3. 啟動 W&B，並將整個 yaml_config 餵進去託管
    wandb.init(
        project=yaml_config["project_name"],
        name=f"{yaml_config['run_name']}_Fold_{args.fold}", 
        tags=yaml_config["tags"],
        config=yaml_config 
    )
    config = wandb.config 
    
    # 💡 啟動雙卡加速
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 4. 初始化 Dataset，參數全部從 config 動態取得
    crop_size_tuple = tuple(config.crop_size) # YAML 解析出來是 list，安全轉型為 tuple
    dataset = ABUS_MultiFile_Dataset(
        img_dir=config.img_dir, 
        mask_dir=config.mask_dir, 
        file_list=current_plan["train"], 
        crop_size=crop_size_tuple, 
        pos_ratio=config.pos_ratio
    )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True)

    # 5. 兵工廠自動組裝模型
    segmenter = build_segmentation_model(
        model_name=config.model_name, 
        img_size=crop_size_tuple, 
        pretrained_path=config.pretrained_path, 
        device=device
    )

    if torch.cuda.device_count() > 1:
        segmenter = nn.DataParallel(segmenter)

    criterion = DiceCE_Loss()
    # criterion = TverskyFocal_Loss(alpha=0.6, beta=0.4, gamma=2.0)

    # 6. 設定差異化學習率
    encoder_params, mamba_params, decoder_params = [], [], []
    for name, param in segmenter.named_parameters():
        if 'stages.2' in name or 'stages.3' in name: # 攔截 Mamba 參數
            mamba_params.append(param)
        elif 'encoder' in name:                      # 攔截淺層 CNN 參數
            encoder_params.append(param)
        else:                                        # Decoder 參數
            decoder_params.append(param)

    # 💡 Mamba 學習率必須極低 (甚至前幾 Epoch 可以設為 0 凍結它)
    optimizer = optim.AdamW([
        {'params': mamba_params, 'lr': 1.0e-6},       # 🛡️ 絕對保護 Mamba 的記憶
        {'params': encoder_params, 'lr': 1.0e-5},     # 🛡️ 保護變形卷積的邊界感知
        {'params': decoder_params, 'lr': 3.0e-4}      # ⚔️ 讓 Decoder 放手去學
    ], weight_decay=float(config.weight_decay))
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-6)

    best_dice_score = 0.0

    # 7. 主訓練迴圈
    for epoch in range(config.epochs):
        print(f"\n🚀 ====== 微調 第 {epoch+1}/{config.epochs} 回合 (Fold {args.fold}) ======")
        segmenter.train()
        total_loss, epoch_dice_sum = 0.0, 0.0
        
        optimizer.zero_grad() 
        
        decay_factor = (1.0 - (epoch / config.epochs)) ** 2 
        weight_ds2 = 0.5 * decay_factor
        weight_ds3 = 0.25 * decay_factor
        
        for batch_idx, (batch_imgs, batch_masks) in enumerate(dataloader):
            batch_imgs, batch_masks = batch_imgs.to(device), batch_masks.to(device)
            
            outputs = segmenter(batch_imgs)
            
            # 💡 處理深層監督 Tuple 輸出
            if isinstance(outputs, tuple):
                logits, ds2_logits, ds3_logits = outputs
                
                ce_loss, dice_score, loss_main = criterion(logits, batch_masks)
                _, _, loss_ds2 = criterion(ds2_logits, batch_masks)
                _, _, loss_ds3 = criterion(ds3_logits, batch_masks)
                
                loss = loss_main + (weight_ds2 * loss_ds2) + (weight_ds3 * loss_ds3)
            else:
                logits = outputs
                ce_loss, dice_score, loss = criterion(logits, batch_masks)
                
            loss = loss / config.accumulation_steps 
            loss.backward()
            
            if ((batch_idx + 1) % config.accumulation_steps == 0) or ((batch_idx + 1) == len(dataloader)):
                torch.nn.utils.clip_grad_norm_(segmenter.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad() 
                
            real_batch_loss = loss.item() * config.accumulation_steps
            total_loss += real_batch_loss
            epoch_dice_sum += dice_score.item()
            
            wandb.log({
                "epoch": epoch + 1,
                "batch_loss": real_batch_loss,
                "dice_score": dice_score.item(),
                "learning_rate_encoder": optimizer.param_groups[0]['lr'],
                "learning_rate_decoder": optimizer.param_groups[1]['lr']
            })
            
            if (batch_idx + 1) % 2 == 0 or (batch_idx + 1) == len(dataloader):
                print(f"   🎯 Batch [{batch_idx+1}/{len(dataloader)}] | Loss: {real_batch_loss:.4f} (重疊率: {dice_score.item():.4f})")

        avg_epoch_dice = epoch_dice_sum / len(dataloader)
        scheduler.step()
        print(f"📊 第 {epoch+1} 回合結束 | 平均重疊率: {avg_epoch_dice:.4f} | Decoder LR: {optimizer.param_groups[1]['lr']:.6f}")
        
        os.makedirs("weights", exist_ok=True)
        if avg_epoch_dice > best_dice_score:
            best_dice_score = avg_epoch_dice
            # 💡 存檔名稱自動吃 YAML 裡的 save_tag
            save_path = os.path.join("weights", f"abus_3d_{config.model_name.lower()}_best_fold{args.fold}_{config.save_tag}.pth") 
            torch.save(segmenter.module.state_dict() if isinstance(segmenter, nn.DataParallel) else segmenter.state_dict(), save_path)
            print(f"🎉 發現更高重疊率，已更新最佳權重至 {save_path}")

    print(f"\n🏆 Fold {args.fold} 微調完成！最佳模型重疊率為: {best_dice_score:.4f}")
    wandb.finish()