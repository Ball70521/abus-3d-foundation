import os
import json
import torch
import yaml
import numpy as np
from tqdm import tqdm
from scipy.ndimage import label

# 載入你的模型與推論函數
from models.model_convnext_v2_3d import ConvNeXtV2_3D_Encoder
from models.model_convnext_unetr import ABUS_ConvNeXt_UNETR

def sliding_window_inference(model, img, patch_size, stride, device):
    """ 全圖滑窗推論邏輯 (已加入 Padding 保護機制，防止 U-Net 維度坍塌) """
    d, h, w = img.shape
    
    # 1. 影像正規化
    img_f = img.astype(np.float32)
    p_low, p_high = np.percentile(img_f, [0.1, 99.9])
    img_norm = np.clip((img_f - p_low) / (p_high - p_low + 1e-8), 0, 1)

    # 💡 2. [關鍵修正] 邊界填充 (Padding)
    # 如果原始維度小於 patch_size (64)，就計算需要補多少黑邊
    pad_d = max(0, patch_size[0] - d)
    pad_h = max(0, patch_size[1] - h)
    pad_w = max(0, patch_size[2] - w)
    
    # 將影像補上黑邊 (用 minimum 補 0)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        img_norm = np.pad(img_norm, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='minimum')

    # 取出 Padding 後的安全維度
    pd, ph, pw = img_norm.shape
    prob_map = np.zeros_like(img_norm, dtype=np.float32)
    cnt_map = np.zeros_like(img_norm, dtype=np.float32)

    # 3. 計算滑窗步數 (使用安全維度)
    z_steps = np.arange(0, pd - patch_size[0] + stride[0], stride[0])
    y_steps = np.arange(0, ph - patch_size[1] + stride[1], stride[1])
    x_steps = np.arange(0, pw - patch_size[2] + stride[2], stride[2])
    
    # 防止步數超出邊界
    z_steps, y_steps, x_steps = [np.clip(s, 0, img_norm.shape[i] - patch_size[i]) for i, s in enumerate([z_steps, y_steps, x_steps])]

    # 4. 執行模型推論
    model.eval()
    with torch.no_grad():
        # 使用 np.unique 避免在邊界重複計算相同的 Patch
        for z in np.unique(z_steps):
            for y in np.unique(y_steps):
                for x in np.unique(x_steps):
                    z, y, x = int(z), int(y), int(x)
                    patch = img_norm[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]]
                    tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)
                    
                    output = model(tensor)
                    if isinstance(output, tuple): output = output[0]
                    
                    prob = torch.softmax(output, dim=1)[:, 1, ...].cpu().squeeze().numpy()
                    prob_map[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += prob
                    cnt_map[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += 1
                    
    # 5. 計算平均機率
    final_prob = prob_map / (cnt_map + 1e-8)
    
    # 💡 6. [關鍵修正] 把剛剛補的黑邊切掉，還原成原始圖的形狀
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        final_prob = final_prob[:d, :h, :w]
        
    return final_prob

def mine_hard_negatives(fold, config):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 1. 載入當前 Fold 的分割模型
    encoder = ConvNeXtV2_3D_Encoder(in_chans=1, dims=[96, 192, 384, 768])
    model = ABUS_ConvNeXt_UNETR(encoder=encoder, num_classes=2).to(device)
    weight_path = f"weights/abus_3d_convnext_unetr_best_fold{fold}_{config['save_tag']}.pth"
    model.load_state_dict(torch.load(weight_path, map_location=device))
    
    # 2. 取得該 Fold 的訓練集名單
    with open(config["k_fold_plan"], "r") as f:
        plans = json.load(f)
    train_files = next(p for p in plans if p["fold"] == fold)["train"]
    
    # 3. 建立儲存路徑
    output_dir = f"datasets/hard_negatives/fold{fold}"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"🕵️ 啟動情報掃描 [Fold {fold}] | 目標: {len(train_files)} 筆訓練影像")
    
    hard_neg_count = 0
    for f_name in tqdm(train_files):
        img = np.load(os.path.join(config['img_dir'], f_name))
        gt = np.load(os.path.join(config['mask_dir'], f_name))
        
        # 執行推論
        prob_map = sliding_window_inference(model, img, config['crop_size'], (32, 32, 32), device)
        pred_mask = (prob_map > 0.5).astype(np.uint8)
        
        # 找出連通域
        labeled_mask, num_features = label(pred_mask > 0)
        
        for i in range(1, num_features + 1):
            blob_mask = (labeled_mask == i)
            # 💡 判斷是否為 Hard Negative (與 GT 零重疊)
            overlap = np.sum(blob_mask & (gt > 0))
            
            if overlap == 0:
                # 抓到假陽性！計算中心點並裁切
                coords = np.argwhere(blob_mask)
                center = coords.mean(axis=0).astype(int)
                
                cd, ch, cw = config['crop_size']
                d, h, w = img.shape
                # 邊界安全保護
                s_d = max(0, min(center[0] - cd // 2, d - cd))
                s_h = max(0, min(center[1] - ch // 2, h - ch))
                s_w = max(0, min(center[2] - cw // 2, w - cw))
                
                patch = img[s_d:s_d+cd, s_h:s_h+ch, s_w:s_w+cw]
                
                # 存成 .npy
                save_name = f"{f_name.replace('.npy', '')}_neg_{i}.npy"
                np.save(os.path.join(output_dir, save_name), patch)
                hard_neg_count += 1
                
    print(f"✅ 情報收集完畢！共捕獲 {hard_neg_count} 個困難負樣本。")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    
    with open(args.config, "r") as f:
        yaml_config = yaml.safe_load(f)
    
    mine_hard_negatives(args.fold, yaml_config)