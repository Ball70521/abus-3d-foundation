import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3" # 依照你的實體顯卡編號調整
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb
import argparse
import json
import torch.nn.functional as F

from dataset_seg_fixed import ABUS_MultiFile_Dataset
from model_encoder import ABUS_3D_Encoder
from model_segmentation import ABUS_3D_Segmenter

# 確保指向最新出爐的大腦
PRETRAINED_PATH = "weights/pretrained_mae_dae/abus_3d_mae_dae_ep400.pth"

class DiceCE_Loss(nn.Module):
    def __init__(self, weight=None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        probs = torch.softmax(logits, dim=1)[:, 1, ...] 
        targets_fg = (targets > 0).float()

        smooth = 1.0 
        intersection = (probs * targets_fg).sum(dim=[1, 2, 3])
        union = probs.sum(dim=[1, 2, 3]) + targets_fg.sum(dim=[1, 2, 3])
        
        dice_score = (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = 1.0 - dice_score.mean()

        return ce_loss, dice_score.mean(), ce_loss + dice_loss * 2

if __name__ == "__main__":
    print("🌟 啟動 3D ABUS 多檔案標準分割 (含 WandB 監控)...")
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()

    # 讀取 JSON 名單並設定檔名
    with open("kfold_plan.json", "r") as f:
        plans = json.load(f)
    current_plan = next(p for p in plans if p["fold"] == args.fold)
    train_files = current_plan["train"]
    val_files = current_plan["val"]

    # 1. 初始化 WandB
    wandb.init(
        project="ABUS_3D_Segmentation",
        name=f"Finetune_Baseline_Fold_{args.fold}", 
        config={
            "learning_rate_encoder": 5e-5,
            "learning_rate_decoder": 5e-4,
            "epochs": 300,
            "batch_size": 8,
            "accumulation_steps": 4, 
            "virtual_batch_size": 32, 
            "crop_size": (32, 128, 128),
            "pos_ratio": 0.8,
            "grad_clip_norm": 1.0,
            "architecture": "3D_ViT_Unet_SpatialAtt",
            "pretrained": PRETRAINED_PATH,
            "save_tag": "baseline_057"
        }
    )
    config = wandb.config

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    IMG_DIR = "../ABUSdata/datasets/finetune_public_fixed/train_images"
    MASK_DIR = "../ABUSdata/datasets/finetune_public_fixed/train_masks"
    
    dataset = ABUS_MultiFile_Dataset(img_dir=IMG_DIR, mask_dir=MASK_DIR, file_list=train_files, crop_size=config.crop_size, pos_ratio=config.pos_ratio)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True)

    # 2. 建立模型
    encoder = ABUS_3D_Encoder(img_size=(32, 128, 128), patch_size=(2, 16, 16))
    segmenter = ABUS_3D_Segmenter(encoder=encoder, patch_size=(2, 16, 16))

    # 3. 呼叫新的智慧型載入器
    if os.path.exists(PRETRAINED_PATH):
        segmenter.load_pretrained_encoder(PRETRAINED_PATH, device)
    else:
        print(f"⚠️ 找不到預訓練權重 {PRETRAINED_PATH}，使用隨機初始化。")

    if torch.cuda.device_count() > 1:
        segmenter = nn.DataParallel(segmenter)
    segmenter = segmenter.to(device)

    criterion = DiceCE_Loss()

    # 4. 差分學習率設定
    encoder_params = []
    decoder_params = []
    
    for name, param in segmenter.named_parameters():
        if 'encoder' in name:
            encoder_params.append(param)
        else:
            decoder_params.append(param)

    optimizer = optim.AdamW([
        {'params': encoder_params, 'lr': config.learning_rate_encoder},
        {'params': decoder_params, 'lr': config.learning_rate_decoder}
    ], weight_decay=1e-4)
    
    # 餘弦退火學習率排程器 (自動煞車系統)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-6)

    best_dice_score = 0.0

    for epoch in range(config.epochs):
        print(f"\n🚀 ====== 進入第 {epoch+1}/{config.epochs} 回合 (Fold {args.fold}) ======")
        segmenter.train()
        total_loss = 0.0
        
        # DataParallel 解耦：使用迴圈內區域變數來計算總分
        epoch_dice_sum = 0.0 
        
        optimizer.zero_grad() 
        
        for batch_idx, (batch_imgs, batch_masks) in enumerate(dataloader):
            batch_imgs = batch_imgs.to(device)
            batch_masks = batch_masks.to(device)
            
            logits = segmenter(batch_imgs)
            ce_loss, dice_score, loss = criterion(logits, batch_masks)
            
            loss = loss / config.accumulation_steps 
            loss.backward()
            
            if ((batch_idx + 1) % config.accumulation_steps == 0) or ((batch_idx + 1) == len(dataloader)):
                torch.nn.utils.clip_grad_norm_(segmenter.parameters(), max_norm=config.grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad() 
                
            real_batch_loss = loss.item() * config.accumulation_steps
            total_loss += real_batch_loss
            
            # 直接累加區域變數
            epoch_dice_sum += dice_score.item()
            
            wandb.log({
                "epoch": epoch + 1,
                "batch_loss": real_batch_loss,
                "ce_loss": ce_loss.item(),
                "dice_score": dice_score.item(),
                "learning_rate_encoder": optimizer.param_groups[0]['lr'],
                "learning_rate_decoder": optimizer.param_groups[1]['lr']
            })
            
            if (batch_idx + 1) % 2 == 0 or (batch_idx + 1) == len(dataloader):
                print(f"   🎯 Batch [{batch_idx+1}/{len(dataloader)}] | Loss: {real_batch_loss:.4f} (重疊率: {dice_score.item():.4f})")

        # 計算平均
        avg_epoch_dice = epoch_dice_sum / len(dataloader)
        scheduler.step()
        
        print(f"📊 第 {epoch+1} 回合結束 | 平均重疊率: {avg_epoch_dice:.4f} | Decoder LR: {optimizer.param_groups[1]['lr']:.6f}")
        
        os.makedirs("weights", exist_ok=True)
        if avg_epoch_dice > best_dice_score:
            best_dice_score = avg_epoch_dice
            # 動態防呆存檔：統一讀取 config.save_tag
            save_path = os.path.join("weights", f"abus_3d_segmenter_best_fold{args.fold}_{config.save_tag}.pth") 
            if isinstance(segmenter, nn.DataParallel):
                torch.save(segmenter.module.state_dict(), save_path)
            else:
                torch.save(segmenter.state_dict(), save_path)
        
        # 最新權重也套用防呆存檔
        latest_path = os.path.join("weights", f"abus_3d_segmenter_latest_fold{args.fold}_{config.save_tag}.pth") 
        if isinstance(segmenter, nn.DataParallel):
            torch.save(segmenter.module.state_dict(), latest_path)
        else:
            torch.save(segmenter.state_dict(), latest_path)

    print(f"\n🎉 Fold {args.fold} 訓練完成！最佳模型重疊率為: {best_dice_score:.4f}")
    wandb.finish()