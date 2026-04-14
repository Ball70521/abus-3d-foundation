import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3"
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb
import argparse
import json

from dataset_seg_fixed import ABUS_MultiFile_Dataset 
# 💡 引入模型庫
from model_swin_encoder import ABUS_3D_SwinEncoder
from model_segmentation import ABUS_Swin_UNETR

# ==========================================
# 🏭 分割兵工廠 (Segmentation Factory)
# ==========================================
def build_segmentation_model(model_name, img_size, pretrained_path=None, device="cuda"):
    """
    統一配發分割模型，並自動處理各種預訓練權重 (SimMIM, MAE 等) 的載入。
    """
    print(f"🏭 分割兵工廠啟動，正在組裝: {model_name}...")
    
    if model_name == "Swin_UNETR":
        encoder = ABUS_3D_SwinEncoder(img_size=img_size)
        model = ABUS_Swin_UNETR(encoder=encoder)
        
        # 💡 [萬用權重對接器]：通吃 SimMIM / MAE 的預訓練權重
        if pretrained_path and os.path.exists(pretrained_path):
            print(f"🧠 [Swin] 載入預訓練上帝之腦: {pretrained_path}")
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            
            encoder_weights = {}
            for k, v in checkpoint.items():
                if k.startswith('encoder.'): 
                    encoder_weights[k] = v
                # 如果是預訓練的 Encoder 權重但沒前綴，我們幫它加上 'encoder.'
                elif not k.startswith('decoder') and not k.startswith('out') and not k.startswith('head'):
                    encoder_weights[f'encoder.{k}'] = v
                    
            missing, unexpected = model.load_state_dict(encoder_weights, strict=False)
            print(f"✅ [Swin] Encoder 權重載入完成！(遺漏層數通常是 Decoder，屬正常現象)")
        else:
            print(f"⚠️ 找不到預訓練權重 {pretrained_path}，將從零開始 (Random Initialization)！")
            
    elif model_name == "ViT_UNETR":
        # 預留給未來純 ViT 的分割架構
        raise NotImplementedError("純 ViT 分割模型尚未實作！")
        
    else:
        raise ValueError(f"❌ 找不到指定的分割模型: {model_name}")
        
    return model.to(device)


# ==========================================
# 🎯 Loss 函數區塊 (保持你原本的優秀設計)
# ==========================================
class TverskyFocal_Loss(nn.Module):
    # 💡 啟動「刺客模式」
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
# 🚀 主微調產線
# ==========================================
if __name__ == "__main__":
    print("🌟 啟動 ABUS Foundation Model: 統一微調產線...")
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()

    with open("kfold_plan.json", "r") as f:
        plans = json.load(f)
    current_plan = next(p for p in plans if p["fold"] == args.fold)

    # 💡 核心設定檔 (隨時切換實驗)
    wandb.init(
        project="ABUS_3D_Segmentation",
        name=f"Finetune_SwinMAE_Fold_{args.fold}", 
        config={
            "model_name": "Swin_UNETR",  # 🎯 指定模型架構
            "pretrained": "weights/pretrain_Swin_MAE_Pretrain_128_best.pth", # 🎯 指定預訓練權重來源
            
            "learning_rate_encoder": 3e-5, 
            "learning_rate_decoder": 3e-4, 
            "epochs": 300,
            "batch_size": 4,               
            "accumulation_steps": 4, 
            "crop_size": (64, 64, 64), 
            "pos_ratio": 0.4,
            "save_tag": "SwinMAE_64_Finetune"
        }
    )
    config = wandb.config
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    IMG_DIR = "../ABUSdata/datasets/finetune_fix/train_images"
    MASK_DIR = "../ABUSdata/datasets/finetune_fix/train_masks"
    
    dataset = ABUS_MultiFile_Dataset(img_dir=IMG_DIR, mask_dir=MASK_DIR, file_list=current_plan["train"], crop_size=config.crop_size, pos_ratio=config.pos_ratio)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True)

    # 💡 透過兵工廠動態呼叫分割模型並載入預訓練大腦！
    segmenter = build_segmentation_model(
        model_name=config.model_name, 
        img_size=config.crop_size, 
        pretrained_path=config.pretrained, 
        device=device
    )

    if torch.cuda.device_count() > 1:
        segmenter = nn.DataParallel(segmenter)

    criterion = TverskyFocal_Loss(alpha=0.5, beta=0.5, gamma=2.0)
    # criterion = DiceCE_Loss()

    # 💡 差異化學習率 (Encoder 鎖定微調，Decoder 快速學習)
    encoder_params, decoder_params = [], []
    for name, param in segmenter.named_parameters():
        if 'encoder' in name:
            encoder_params.append(param)
        else:
            decoder_params.append(param)

    optimizer = optim.AdamW([
        {'params': encoder_params, 'lr': config.learning_rate_encoder},
        {'params': decoder_params, 'lr': config.learning_rate_decoder}
    ], weight_decay=1e-4)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-6)

    best_dice_score = 0.0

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
            save_path = os.path.join("weights", f"abus_3d_{config.model_name.lower()}_best_fold{args.fold}_{config.save_tag}.pth") 
            torch.save(segmenter.module.state_dict() if isinstance(segmenter, nn.DataParallel) else segmenter.state_dict(), save_path)
            print(f"🎉 發現更高重疊率，已更新最佳權重至 {save_path}")

    print(f"\n🏆 Fold {args.fold} 微調完成！最佳模型重疊率為: {best_dice_score:.4f}")
    wandb.finish()