import os
import yaml
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import wandb
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

# 💡 載入「智慧採樣」分類資料集與模型
from dataset_classification import ABUS_Classification_Dataset
from models.model_swin_encoder import ABUS_3D_SwinEncoder
from models.model_convnext_v2_3d import ConvNeXtV2_Classifier

# ==========================================
# 🧠 1. 分類模型架構 (Backbone + GAP + MLP Head)
# ==========================================
class ABUS_3D_SwinClassifier(nn.Module):
    def __init__(self, img_size=(64, 64, 64), embed_dim=48, num_classes=1):
        super().__init__()
        self.encoder = ABUS_3D_SwinEncoder(img_size=img_size, in_chans=1, embed_dim=embed_dim)
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        feature_dim = embed_dim * 16
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        feat = self.encoder(x, extract_features=False) 
        out = self.avgpool(feat)
        logits = self.head(out)
        return logits

# ==========================================
# 🏭 2. 分類兵工廠 (Safe Load & Freeze 機制)
# ==========================================
def build_classifier(config, device):
    print(f"🏭 分類兵工廠啟動，正在組裝: {config.model_name}...")
    img_size_tuple = tuple(config.crop_size)

    if config.model_name == "Swin_Classifier":
        model = ABUS_3D_SwinClassifier(img_size=img_size_tuple)
    elif config.model_name == "ConvNeXt_V2_Classifier":
        # 💡 確認這裡的 embed_dim 與你預訓練時的設定 (通常是 96) 一致
        model = ConvNeXtV2_Classifier(in_chans=1, embed_dim=96, num_classes=1)
    else:
        raise ValueError(f"❌ 找不到指定的分類模型架構: {config.model_name}")

    # ==========================================
    # 🧠 上帝之腦 (Foundation Model) 載入模組
    # ==========================================
    if config.get("pretrained_path") and os.path.exists(config.pretrained_path):
        print(f"🧠 正在解析上帝之腦 (預訓練權重): {config.pretrained_path}")
        checkpoint = torch.load(config.pretrained_path, map_location='cpu')
        
        clean_weights = {}
        for k, v in checkpoint.items():
            # 1. 濾掉所有不屬於 Encoder 的預訓練雜質
            # (排除預訓練時的 bridge, predictor, jepa 老師等)
            if any(noise in k for noise in ['mask_token', 'sigreg', 'decoder', 'head', 'bridge', 'predictor', 'teacher']):
                continue
                
            # 2. 智慧抹除前綴 (Smart Prefix Stripping)
            # 處理各種可能的前綴，只留下純淨的層名稱 (例如 stages.0.0.dwconv.weight)
            raw_key = k
            if raw_key.startswith("student_encoder."):
                raw_key = raw_key.replace("student_encoder.", "")
            elif raw_key.startswith("encoder."):
                raw_key = raw_key.replace("encoder.", "")
            elif raw_key.startswith("module."): # 預防 DDP 殘留
                raw_key = raw_key.replace("module.", "")
                
            clean_weights[raw_key] = v
                
        # 3. 嚴格模式關閉 (strict=False)，允許不載入 mask_token
        missing, unexpected = model.encoder.load_state_dict(clean_weights, strict=False)
        print(f"✅ Encoder 知識灌輸完成！")
        
        # 💡 [關鍵監控] 印出資訊，讓你肉眼確認沒有漏掉重要的神經層
        if missing:
            # mask_token 找不到是正常的，因為分類任務不需要它
            filtered_missing = [m for m in missing if 'mask_token' not in m]
            if filtered_missing:
                print(f"⚠️ [注意] 缺少的權重: {filtered_missing}")
        if unexpected:
            print(f"⚠️ [注意] 多出的權重被忽略: {unexpected}")

    # ==========================================
    # ❄️ 凍結模式 (Linear Probing)
    # ==========================================
    if config.get("freeze_encoder", False):
        print("❄️ [Linear Probing 模式] 已凍結 Encoder 權重，專注訓練分類頭！")
        for param in model.encoder.parameters():
            param.requires_grad = False

    return model.to(device)


# ==========================================
# 🚀 3. 主訓練產線
# ==========================================
if __name__ == "__main__":
    print("🌟 啟動 ABUS Foundation Model: 疾病分類檢驗產線...")
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True, help="指定訓練第幾個 Fold")
    parser.add_argument("--config", type=str, required=True, help="YAML 設定檔路徑")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        yaml_config = yaml.safe_load(f)

    with open(yaml_config.get("k_fold_plan", "kfold_plan.json"), "r") as f:
        plans = json.load(f)
    current_plan = next(p for p in plans if p["fold"] == args.fold)

    wandb.init(
        project=yaml_config["project_name"],
        name=f"{yaml_config['run_name']}_Fold_{args.fold}", 
        tags=yaml_config["tags"],
        config=yaml_config 
    )
    config = wandb.config 
    
    os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 💡 [關鍵修正] 同時準備 Train 與 Val 的 Dataset
    train_dataset = ABUS_Classification_Dataset(
        img_dir=config.img_dir, 
        mask_dir=config.mask_dir, 
        file_list=current_plan["train"], 
        crop_size=tuple(config.crop_size), 
        pos_ratio=config.get("pos_ratio", 0.5),
        hard_neg_dir="datasets/hard_negatives",
        fold=args.fold
    )
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True)

    val_dataset = ABUS_Classification_Dataset(
        img_dir=config.img_dir, 
        mask_dir=config.mask_dir, 
        file_list=current_plan["val"], # 使用驗證集
        crop_size=tuple(config.crop_size), 
        pos_ratio=0.5 # 驗證集固定保持 1:1 公平測試
    )
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=8, pin_memory=True)

    classifier = build_classifier(config, device)
    if torch.cuda.device_count() > 1:
        classifier = nn.DataParallel(classifier)

    criterion = nn.BCEWithLogitsLoss()

    encoder_params, head_params = [], []
    for name, param in classifier.named_parameters():
        if not param.requires_grad: continue
        if 'encoder' in name: encoder_params.append(param)
        else: head_params.append(param)

    lr_encoder = float(config.get('learning_rate_encoder', 1e-5))
    lr_head = float(config.get('learning_rate_head', 1e-3))

    optimizer = optim.AdamW([
        {'params': encoder_params, 'lr': lr_encoder},
        {'params': head_params, 'lr': lr_head}
    ], weight_decay=1e-4)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-6)

    best_val_auc = 0.0

    for epoch in range(config.epochs):
        print(f"\n🚀 ====== 分類訓練 第 {epoch+1}/{config.epochs} 回合 (Fold {args.fold}) ======")
        
        # ------------------------------------------
        # 🏋️ 訓練階段
        # ------------------------------------------
        classifier.train()
        train_loss = 0.0
        
        for batch_idx, (batch_imgs, batch_labels) in enumerate(train_loader):
            batch_imgs = batch_imgs.to(device)
            batch_labels = batch_labels.view(-1, 1).to(device) 
            
            optimizer.zero_grad()
            logits = classifier(batch_imgs)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        scheduler.step()

        # ------------------------------------------
        # 🧪 驗證階段 (決定最佳模型的關鍵)
        # ------------------------------------------
        classifier.eval()
        val_loss = 0.0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for batch_imgs, batch_labels in val_loader:
                batch_imgs = batch_imgs.to(device)
                batch_labels = batch_labels.view(-1, 1).to(device)
                
                logits = classifier(batch_imgs)
                loss = criterion(logits, batch_labels)
                val_loss += loss.item()
                
                probs = torch.sigmoid(logits).cpu().numpy()
                all_preds.extend(probs)
                all_labels.extend(batch_labels.cpu().numpy())

        all_preds = np.array(all_preds).flatten()
        all_labels = np.array(all_labels).flatten()
        preds_binary = (all_preds > 0.5).astype(int) 
        
        val_acc = accuracy_score(all_labels, preds_binary)
        val_f1 = f1_score(all_labels, preds_binary, zero_division=0)
        try:
            val_auc = roc_auc_score(all_labels, all_preds)
        except ValueError:
            val_auc = 0.5 
            
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"📊 第 {epoch+1} 回合結束 | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"   🧪 驗證成績 -> Acc: {val_acc:.4f} | F1: {val_f1:.4f} | 🌟 AUROC: {val_auc:.4f}")
        
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_accuracy": val_acc,
            "val_f1_score": val_f1,
            "val_auroc": val_auc,
            "learning_rate": optimizer.param_groups[0]['lr']
        })
        
        # 💾 儲存最佳 AUROC 模型 (依據驗證集)
        os.makedirs("weights", exist_ok=True)
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            # 💡 [關鍵修正] 檔名完全對齊 evaluate_model.py 的讀取規則
            model_prefix = "abus_3d_convnext_v2_classifier" if "ConvNeXt" in config.model_name else "abus_3d_swin_classifier"
            save_path = os.path.join("weights", f"{model_prefix}_best_fold{args.fold}_{config.run_name}.pth") 
            torch.save(classifier.module.state_dict() if isinstance(classifier, nn.DataParallel) else classifier.state_dict(), save_path)
            print(f"🎉 發現更高 Val AUROC ({best_val_auc:.4f})，已更新權重至 {save_path}")

    print(f"\n🏆 Fold {args.fold} 分類訓練完成！最佳 Val AUROC 為: {best_val_auc:.4f}")
    wandb.finish()

# for i in {1..5}; do
#     echo "========================================="
#     echo "🚀 開始訓練分類海關 Fold $i"
#     echo "========================================="
#     python train_classification.py --fold $i --config configs/classification/convnext_mod_deform_cls.yaml
# done