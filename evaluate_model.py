import os
import json
import argparse
import torch
import yaml
import numpy as np
from tqdm import tqdm

from models.model_segmentation import ABUS_Swin_UNETR
from models.model_convnext_unetr import ABUS_ConvNeXt_UNETR
from models.model_convnext_v2_3d import ConvNeXtV2_3D_Encoder, ConvNeXtV2_Classifier
from cascade_filter import filter_false_positives_with_classifier

def sliding_window_inference(model, img, patch_size, stride, device):
    """ 全圖滑窗推論邏輯 (已修正全域正規化) """
    d, h, w = img.shape
    prob_map = np.zeros_like(img, dtype=np.float32)
    cnt_map = np.zeros_like(img, dtype=np.float32)
    
    # 💡 [關鍵修正] 在切割前，對「整張 3D 全圖」進行一次性的正規化
    img = img.astype(np.float32)
    p_low, p_high = np.percentile(img, [0.1, 99.9])
    if p_high - p_low > 0:
        img_norm = np.clip(img, p_low, p_high)
        img_norm = (img_norm - p_low) / (p_high - p_low)
    else:
        img_norm = img / (np.max(img) + 1e-8)

    z_steps = np.arange(0, d - patch_size[0] + stride[0], stride[0])
    y_steps = np.arange(0, h - patch_size[1] + stride[1], stride[1])
    x_steps = np.arange(0, w - patch_size[2] + stride[2], stride[2])
    z_steps, y_steps, x_steps = [np.clip(s, 0, img.shape[i] - patch_size[i]) for i, s in enumerate([z_steps, y_steps, x_steps])]

    model.eval()
    with torch.no_grad():
        for z in z_steps:
            for y in y_steps:
                for x in x_steps:
                    # 💡 直接從「已經正規化好的全圖」中切取 Patch
                    patch = img_norm[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]]
                    tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)
                    
                    output = model(tensor)
                    if isinstance(output, tuple): output = output[0]
                    
                    prob = torch.softmax(output, dim=1)[:, 1, ...].cpu().squeeze().numpy()
                    prob_map[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += prob
                    cnt_map[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += 1
                    
    return prob_map / (cnt_map + 1e-8)

def calc_dice_numpy(pred, target):
    intersection = np.sum(pred * (target > 0))
    union = np.sum(pred) + np.sum(target > 0)
    return (2.0 * intersection + 1e-5) / (union + 1e-5)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f: yaml_config = yaml.safe_load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ==========================================
    # 🧠 1. 載入神級分割模型 (Segmenter)
    # ==========================================
    encoder = ConvNeXtV2_3D_Encoder(in_chans=1, dims=[96, 192, 384, 768])
    segmenter = ABUS_ConvNeXt_UNETR(encoder=encoder, num_classes=2).to(device)
    
    seg_weight = f"weights/abus_3d_convnext_unetr_best_fold{args.fold}_{yaml_config['save_tag']}.pth"
    print(f"📥 載入分割權重: {seg_weight}")
    
    # 1. 先把權重讀進記憶體 (字典格式)
    state_dict = torch.load(seg_weight, map_location=device)
    
    # 2. 💡 [關鍵修復] 攔截並替換舊版的變數名稱
    new_state_dict = {}
    for k, v in state_dict.items():
        # 如果發現舊名字 offset_net，就替換成新名字 offset_mask_net
        if "offset_net" in k and "offset_mask_net" not in k:
            new_key = k.replace("offset_net", "offset_mask_net")
            new_state_dict[new_key] = v
        else:
            new_state_dict[k] = v
            
    # 3. 載入修正後的權重字典
    segmenter.load_state_dict(new_state_dict, strict=True)
    # ==========================================
    # 🛂 2. 載入神級分類海關 (Classifier)
    # ==========================================
    classifier = ConvNeXtV2_Classifier(in_chans=1, embed_dim=96, num_classes=1).to(device)
    
    # 💡 [關鍵修正]：從 YAML 動態讀取分類海關的 run_name，如果沒寫，預設使用我們最強的這顆
    cls_run_name = yaml_config.get("cls_run_name", "Cls_FM_ConvNeXt_SwinJEPA")
    cls_weight = f"weights/abus_3d_convnext_v2_classifier_best_fold{args.fold}_{cls_run_name}.pth"
    print(f"📥 載入海關權重: {cls_weight}")
    
    if not os.path.exists(cls_weight):
        raise FileNotFoundError(f"❌ 找不到海關權重: {cls_weight}，請確認是否已完成該 Fold 的分類訓練！")
        
    classifier.load_state_dict(torch.load(cls_weight, map_location=device))
    classifier.eval() # 💡 確保海關處於推論模式

    # ==========================================
    # 🚀 3. 啟動推論與審查
    # ==========================================
    with open(yaml_config.get("k_fold_plan", "kfold_plan.json"), "r") as f: plans = json.load(f)
    test_files = next(p for p in plans if p["fold"] == args.fold)["test"]

    raw_dices, cascade_dices = [], []
    
    print(f"🕵️ Fold {args.fold} 海關與推論啟動...")
    for f_name in tqdm(test_files):
        img = np.load(os.path.join(yaml_config['img_dir'], f_name))
        gt = np.load(os.path.join(yaml_config['mask_dir'], f_name))
        
        # 1. Sliding Window 推論
        prob_map = sliding_window_inference(segmenter, img, yaml_config['crop_size'], (32, 32, 32), device)
        pred_raw = (prob_map > 0.5).astype(np.uint8)
        
        # 2. 原始分數
        raw_dices.append(calc_dice_numpy(pred_raw, gt))
        
        # 3. 級聯審查 (Cascade Filter)
        pred_cascade = filter_false_positives_with_classifier(
            img_numpy=img, 
            pred_mask=pred_raw, 
            classifier_model=classifier, 
            device=device, 
            threshold=0.3, # 💡 0.9780 的海關非常敏銳，0.3 的門檻通常很合適
            gt_mask=gt
        )
        cascade_dices.append(calc_dice_numpy(pred_cascade, gt))

    print(f"FOLD_TEST_DICE: {np.mean(raw_dices):.4f}")
    print(f"FOLD_CASCADE_DICE: {np.mean(cascade_dices):.4f}")