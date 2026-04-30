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

# 💡 載入你剛剛寫好的「智慧採樣」分類資料集
from dataset_classification import ABUS_Classification_Dataset
from model_swin_encoder import ABUS_3D_SwinEncoder
from model_convnext_v2_3d import ConvNeXtV2_Classifier

# ==========================================
# 🧠 1. 分類模型架構 (Backbone + GAP + MLP Head)
# ==========================================
class ABUS_3D_SwinClassifier(nn.Module):
    def __init__(self, img_size=(64, 64, 64), embed_dim=48, num_classes=1):
        super().__init__()
        # 上帝之腦 (Encoder)
        self.encoder = ABUS_3D_SwinEncoder(img_size=img_size, in_chans=1, embed_dim=embed_dim)
        
        # 全局池化 (壓扁成 1D 向量)
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        
        # 分類頭
        feature_dim = embed_dim * 16
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes) # 輸出 1 維 Logit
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

    # 💡 依據 YAML 動態組裝模型
    if config.model_name == "Swin_Classifier":
        model = ABUS_3D_SwinClassifier(img_size=img_size_tuple)
    elif config.model_name == "ConvNeXt_V2_Classifier":
        # CNN 的架構天生自帶全局池化，不需要傳入 img_size
        model = ConvNeXtV2_Classifier(in_chans=1, embed_dim=96, num_classes=1)
    else:
        raise ValueError(f"❌ 找不到指定的分類模型架構: {config.model_name}")

    if config.get("pretrained_path") and os.path.exists(config.pretrained_path):
        print(f"🧠 正在解析上帝之腦: {config.pretrained_path}")
        checkpoint = torch.load(config.pretrained_path, map_location='cpu')
        
        # 安全過濾：只抓 encoder 開頭的，並且脫掉前綴
        clean_weights = {}
        for k, v in checkpoint.items():
            # 這個過濾網對 ConvNeXt_V2 一樣完美生效！
            if 'encoder' in k and not any(noise in k for noise in ['mask_token', 'sigreg', 'decoder', 'head']):
                raw_key = k.replace("encoder.", "") if k.startswith("encoder.") else k
                clean_weights[raw_key] = v
                
        missing, unexpected = model.encoder.load_state_dict(clean_weights, strict=False)
        print(f"✅ Encoder 知識灌輸完成！")

    # 💡 核心機制：Linear Probing (鎖住大腦，只練分類頭)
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
    parser.add_argument("--fold", type=int, default=1)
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
    
    # 初始化 Dataset 與 Dataloader
    dataset = ABUS_Classification_Dataset(
        img_dir=config.img_dir, 
        mask_dir=config.mask_dir, 
        file_list=current_plan["train"], 
        crop_size=tuple(config.crop_size), 
        pos_ratio=config.get("pos_ratio", 0.5)
    )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=8, pin_memory=True)

    # 建立模型
    classifier = build_classifier(config, device)
    if torch.cuda.device_count() > 1:
        classifier = nn.DataParallel(classifier)

    # 損失函數：BCEWithLogitsLoss 最適合這種單節點輸出的二分類任務
    criterion = nn.BCEWithLogitsLoss()

    # 篩選出需要計算梯度的參數 (如果 Freeze 了 Encoder，優化器就不該管它)
    encoder_params = []
    head_params = []
    
    for name, param in classifier.named_parameters():
        if not param.requires_grad:
            continue
        if 'encoder' in name:
            encoder_params.append(param)
        else:
            head_params.append(param)

    # 讀取 YAML 中的分層 LR，如果沒設定則給預設值
    lr_encoder = float(config.get('learning_rate_encoder', 1e-5))
    lr_head = float(config.get('learning_rate_head', 1e-3))

    optimizer = optim.AdamW([
        {'params': encoder_params, 'lr': lr_encoder},
        {'params': head_params, 'lr': lr_head}
    ], weight_decay=1e-4)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-6)

    best_auc = 0.0

    for epoch in range(config.epochs):
        print(f"\n🚀 ====== 分類訓練 第 {epoch+1}/{config.epochs} 回合 (Fold {args.fold}) ======")
        classifier.train()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        for batch_idx, (batch_imgs, batch_labels) in enumerate(dataloader):
            batch_imgs = batch_imgs.to(device)
            # 確保 label 也是 2D tensor [B, 1] 才能和 logits 對齊
            batch_labels = batch_labels.view(-1, 1).to(device) 
            
            optimizer.zero_grad()
            logits = classifier(batch_imgs)
            
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # 💡 將 Logits 轉成 0~1 的機率，存起來算 AUROC
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_preds.extend(probs)
            all_labels.extend(batch_labels.cpu().numpy())
            
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(dataloader):
                print(f"   🎯 Batch [{batch_idx+1}/{len(dataloader)}] | Loss: {loss.item():.4f}")

        # 📊 計算 Epoch 級別的醫學指標
        all_preds = np.array(all_preds).flatten()
        all_labels = np.array(all_labels).flatten()
        
        # 轉換為 0 或 1 的硬標籤
        preds_binary = (all_preds > 0.5).astype(int) 
        
        epoch_acc = accuracy_score(all_labels, preds_binary)
        epoch_f1 = f1_score(all_labels, preds_binary, zero_division=0)
        
        # 預防整個 Epoch 都剛好抽到同一種類別 (雖然 pos_ratio=0.5 很難發生)
        try:
            epoch_auc = roc_auc_score(all_labels, all_preds)
        except ValueError:
            epoch_auc = 0.5 
            
        avg_loss = total_loss / len(dataloader)
        scheduler.step()
        
        print(f"📊 第 {epoch+1} 回合結束 | Loss: {avg_loss:.4f} | Acc: {epoch_acc:.4f} | F1: {epoch_f1:.4f} | 🌟 AUROC: {epoch_auc:.4f}")
        
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "train_accuracy": epoch_acc,
            "train_f1_score": epoch_f1,
            "train_auroc": epoch_auc,
            "learning_rate": optimizer.param_groups[0]['lr']
        })
        
        # 💾 儲存最佳 AUROC 模型
        os.makedirs("weights", exist_ok=True)
        if epoch_auc > best_auc:
            best_auc = epoch_auc
            save_path = os.path.join("weights", f"abus_3d_cls_best_fold{args.fold}_{config.run_name}.pth") 
            torch.save(classifier.module.state_dict() if isinstance(classifier, nn.DataParallel) else classifier.state_dict(), save_path)
            print(f"🎉 發現更高 AUROC ({best_auc:.4f})，已更新權重至 {save_path}")

    print(f"\n🏆 Fold {args.fold} 分類訓練完成！最佳 AUROC 為: {best_auc:.4f}")
    wandb.finish()