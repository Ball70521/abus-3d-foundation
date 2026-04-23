import os
import yaml
import json
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

# 載入你的資料集與模型架構
from dataset_classification import ABUS_Classification_Dataset
from train_classification import ABUS_3D_SwinClassifier

def evaluate_and_visualize(args):
    print("🌟 啟動分類任務視覺化產線...")
    
    # 1. 讀取設定檔與驗證集名單
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
        
    with open(config.get("k_fold_plan", "kfold_plan.json"), "r") as f:
        plans = json.load(f)
    current_plan = next(p for p in plans if p["fold"] == args.fold)
    val_files = current_plan.get("val", current_plan.get("test", [])) # 支援 val 或 test 命名
    
    print(f"📦 準備對 Fold {args.fold} 的 {len(val_files)} 筆驗證資料進行推論...")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 2. 初始化驗證資料集 (注意：驗證集不需要 pos_ratio，我們要看真實分佈，且不亂飄移)
    all_files = current_plan["train"] + current_plan.get("val", [])
    
    # 建立 Dataset，並且把長度強制放大 (或是讓 Dataloader 多跑幾圈)
    dataset = ABUS_Classification_Dataset(
        img_dir=config["img_dir"], 
        mask_dir=config["mask_dir"], 
        file_list=all_files, 
        crop_size=tuple(config["crop_size"]), 
        pos_ratio=0.5 
    )
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=4)

    # 3. 載入模型與最佳權重
    model = ABUS_3D_SwinClassifier(img_size=tuple(config["crop_size"])).to(device)
    if not os.path.exists(args.weight):
        raise FileNotFoundError(f"找不到權重檔: {args.weight}")
        
    state_dict = torch.load(args.weight, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    print("✅ 模型與權重載入完成！")

    all_labels = []
    all_probs = []
    all_features = [] # 用來存 768 維的高階特徵

    print("🚀 開始進行深度特徵萃取...")
    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            
            # 💡 [攔截特徵的奧義]
            # 我們手動拆解 forward，把送進 MLP 前的特徵偷拿出來
            feat = model.encoder(imgs, extract_features=False)
            pooled_out = model.avgpool(feat)
            
            # 將 [B, 768, 1, 1, 1] 壓平並存起來
            flat_features = pooled_out.view(pooled_out.size(0), -1).cpu().numpy()
            all_features.extend(flat_features)
            
            # 繼續走完分類頭
            logits = model.head(pooled_out)
            probs = torch.sigmoid(logits).cpu().numpy()
            
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    all_labels = np.array(all_labels).flatten()
    all_probs = np.array(all_probs).flatten()
    all_features = np.array(all_features)
    preds_binary = (all_probs > 0.5).astype(int)

    os.makedirs("visualizations", exist_ok=True)

    # ==========================================
    # 📊 圖表 1: ROC 曲線
    # ==========================================
    print("📈 正在繪製 ROC 曲線...")
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig("visualizations/cls_roc_curve.png", dpi=300, bbox_inches='tight')
    plt.close()

    # ==========================================
    # 📊 圖表 2: 混淆矩陣 (Confusion Matrix)
    # ==========================================
    print("🧮 正在繪製混淆矩陣...")
    cm = confusion_matrix(all_labels, preds_binary)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=['Healthy (0)', 'Tumor (1)'], 
                yticklabels=['Healthy (0)', 'Tumor (1)'],
                annot_kws={"size": 16})
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.savefig("visualizations/cls_confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()

    # ==========================================
    # 📊 圖表 3: t-SNE 特徵空間降維投影
    # ==========================================
    print("🌌 正在執行 t-SNE 特徵空間降維投影 (這可能需要幾秒鐘)...")
    # 保護機制：如果驗證集太小，調低 perplexity 避免報錯
    perplexity = min(30, len(all_features) - 1) 
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, init='pca')
    features_2d = tsne.fit_transform(all_features)

    plt.figure(figsize=(10, 8))
    # 畫健康組織 (Label 0)
    plt.scatter(features_2d[all_labels == 0, 0], features_2d[all_labels == 0, 1], 
                color='royalblue', alpha=0.7, label='Healthy Tissue (0)', edgecolors='w', s=80)
    # 畫腫瘤組織 (Label 1)
    plt.scatter(features_2d[all_labels == 1, 0], features_2d[all_labels == 1, 1], 
                color='crimson', alpha=0.7, label='Tumor (1)', edgecolors='w', s=80)
    
    plt.title('t-SNE Projection of LeJEPA 768D Latent Space')
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("visualizations/cls_tsne_projection.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("🎉 所有視覺化圖表已成功輸出至 'visualizations/' 資料夾中！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/classification/swin_lejepa.yaml", help="YAML 設定檔路徑")
    parser.add_argument("--fold", type=int, default=1, help="要驗證的 Fold")
    parser.add_argument("--weight", type=str, required=True, help="剛剛訓練好的分類器權重路徑 (.pth)")
    args = parser.parse_args()
    
    evaluate_and_visualize(args)