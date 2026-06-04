import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import rbf_kernel

# 💡 載入你的 ConvNeXt 預訓練大腦
from models.model_convnext_v2_3d import ConvNeXtV2_3D_Encoder

def compute_mmd(X, Y, gamma=None):
    """ 
    計算 MMD (Maximum Mean Discrepancy)
    分數越接近 0，代表兩個分佈越重疊、越相似。
    """
    XX = rbf_kernel(X, X, gamma)
    YY = rbf_kernel(Y, Y, gamma)
    XY = rbf_kernel(X, Y, gamma)
    return XX.mean() + YY.mean() - 2 * XY.mean()

def extract_whole_volume_features(img_numpy, model, device, patch_size=(64, 64, 64), stride=(32, 32, 32)):
    """ 
    全圖滑窗特徵融合：
    在整張圖上滑動切出多個 64x64x64 的 Patch，分別萃取特徵後取平均，代表整張影像。
    """
    d, h, w = img_numpy.shape
    pd, ph, pw = patch_size
    sd, sh, sw = stride
    
    # 計算滑窗座標
    z_steps = np.arange(0, max(1, d - pd + sd), sd)
    y_steps = np.arange(0, max(1, h - ph + sh), sh)
    x_steps = np.arange(0, max(1, w - pw + sw), sw)
    
    # 確保不會切出邊界外
    z_steps = [min(z, max(0, d - pd)) for z in z_steps]
    y_steps = [min(y, max(0, h - ph)) for y in y_steps]
    x_steps = [min(x, max(0, w - pw)) for x in x_steps]
    
    # 去除重複的座標
    z_steps, y_steps, x_steps = np.unique(z_steps), np.unique(y_steps), np.unique(x_steps)

    avg_pool = nn.AdaptiveAvgPool3d(1)
    patch_features = []

    for z in z_steps:
        for y in y_steps:
            for x in x_steps:
                # 切出 Patch
                patch = img_numpy[z:z+pd, y:y+ph, x:x+pw]
                
                # 防呆：如果原圖比 64 小，做 Padding
                if patch.shape != patch_size:
                    pad_patch = np.zeros(patch_size, dtype=patch.dtype)
                    pad_patch[:patch.shape[0], :patch.shape[1], :patch.shape[2]] = patch
                    patch = pad_patch
                
                # 轉 Tensor 萃取特徵
                tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
                feats = model(tensor, extract_features=True)
                deepest_feat = feats[-1] 
                
                # [1, 768, D', H', W'] -> [768]
                pooled_feat = avg_pool(deepest_feat).flatten()
                patch_features.append(pooled_feat)
                
    # 將所有 Patch 的 768 維特徵堆疊起來並取平均
    # [N, 768] -> [768]
    volume_feature = torch.stack(patch_features).mean(dim=0).cpu().numpy()
    return volume_feature

def load_and_extract_features(folder_path, model, device, num_samples=150, desc="Extracting"):
    """ 載入資料並萃取全圖特徵 """
    all_files = [f for f in os.listdir(folder_path) if f.endswith('.npy')]
    
    # 💡 提示：因為現在每張圖要切很多塊，計算量變大，可以把 num_samples 降到 150 左右
    if len(all_files) > num_samples:
        selected_files = random.sample(all_files, num_samples)
    else:
        selected_files = all_files

    features = []
    model.eval()

    with torch.no_grad():
        for f_name in tqdm(selected_files, desc=desc):
            img_path = os.path.join(folder_path, f_name)
            img = np.load(img_path)
            
            # 正規化
            img = img.astype(np.float32)
            if img.max() > 0:
                img = img / img.max()

            # 💡 [完美升級] 呼叫全圖滑窗特徵融合
            volume_feat = extract_whole_volume_features(img, model, device)
            features.append(volume_feat)

    return np.array(features)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="領域偏移 (Domain Shift) 檢驗儀")
    parser.add_argument("--pretrain_dir", type=str, required=True, help="預訓練資料夾路徑")
    parser.add_argument("--downstream_dir", type=str, required=True, help="下游任務資料夾路徑")
    parser.add_argument("--weight_path", type=str, required=True, help="上帝之腦 .pth 權重路徑")
    parser.add_argument("--num_samples", type=int, default=300, help="每個 Domain 抽樣數量 (預設 300)")
    args = parser.parse_args()

    print("🌟 啟動潛在空間觀測儀...")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==========================================
    # 🧠 1. 組裝並載入上帝之腦
    # ==========================================
    print(f"📥 正在載入模型權重: {args.weight_path}")
    model = ConvNeXtV2_3D_Encoder(in_chans=1, dims=[96, 192, 384, 768]).to(device)
    
    checkpoint = torch.load(args.weight_path, map_location=device)
    clean_weights = {}
    for k, v in checkpoint.items():
        if any(noise in k for noise in ['mask_token', 'sigreg', 'decoder', 'head', 'bridge', 'predictor', 'teacher']):
            continue
        raw_key = k
        if raw_key.startswith("student_encoder."): raw_key = raw_key.replace("student_encoder.", "")
        elif raw_key.startswith("encoder."): raw_key = raw_key.replace("encoder.", "")
        clean_weights[raw_key] = v
        
    model.load_state_dict(clean_weights, strict=False)
    print("✅ 大腦載入完成！")

    # ==========================================
    # 🧬 2. 萃取兩批資料的特徵
    # ==========================================
    random.seed(42)
    feat_pretrain = load_and_extract_features(args.pretrain_dir, model, device, args.num_samples, desc="萃取預訓練特徵")
    feat_downstream = load_and_extract_features(args.downstream_dir, model, device, args.num_samples, desc="萃取下游特徵")

    print(f"\n📊 萃取完畢！預訓練形狀: {feat_pretrain.shape}, 下游形狀: {feat_downstream.shape}")

    # ==========================================
    # 🧮 3. 計算 MMD 分數
    # ==========================================
    mmd_score = compute_mmd(feat_pretrain, feat_downstream)
    print(f"========================================")
    print(f"🎯 MMD 領域差異指數 (越接近 0 越好): {mmd_score:.6f}")
    print(f"========================================")

    # ==========================================
    # 🎨 4. t-SNE 降維視覺化
    # ==========================================
    print("⏳ 正在執行 t-SNE 高維投影 (這可能需要一分鐘)...")
    
    # 將兩批資料合併
    X_combined = np.vstack((feat_pretrain, feat_downstream))
    y_combined = np.array([0] * len(feat_pretrain) + [1] * len(feat_downstream))

    # 執行降維 (768維 -> 2維)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    X_2d = tsne.fit_transform(X_combined)

    # 繪圖
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        x=X_2d[y_combined == 0, 0], y=X_2d[y_combined == 0, 1], 
        color='#3498db', label='Pretrain Domain', alpha=0.7, s=50, edgecolor=None
    )
    sns.scatterplot(
        x=X_2d[y_combined == 1, 0], y=X_2d[y_combined == 1, 1], 
        color='#e74c3c', label='Downstream Domain', alpha=0.7, s=50, edgecolor=None
    )
    
    plt.title(f'Latent Space Domain Shift (t-SNE)\nMMD Score: {mmd_score:.4f}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # 存檔
    save_img = "domain_shift_tsne.png"
    plt.savefig(save_img, dpi=300, bbox_inches='tight')
    print(f"🎉 視覺化雷達圖已儲存為: {save_img}")