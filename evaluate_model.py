import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3"
import json
import argparse
import torch
import yaml
import numpy as np
from tqdm import tqdm
import scipy.ndimage
from scipy.spatial import cKDTree

from models.model_segmentation import ABUS_Swin_UNETR
from models.model_swin_encoder import ABUS_3D_SwinEncoder
from models.model_vit_segmentation import ABUS_ViT_UNETR
from models.model_convnext_unetr import ABUS_ConvNeXt_UNETR
from models.model_convnext_v2_3d import ConvNeXtV2_3D_Encoder, ConvNeXtV2_Classifier
from models.model_convnext_mamba_3d import ConvNeXt_Mamba_3D_Encoder
from cascade_filter import filter_false_positives_with_classifier

def sliding_window_inference(model, img, patch_size, stride, device):
    d, h, w = img.shape
    prob_map = np.zeros_like(img, dtype=np.float32)
    cnt_map = np.zeros_like(img, dtype=np.float32)
    
    # 💡 嚴格對齊預訓練的全局正規化
    img_norm = img.astype(np.float32) / 255.0

    z_steps = np.arange(0, d - patch_size[0] + stride[0], stride[0])
    y_steps = np.arange(0, h - patch_size[1] + stride[1], stride[1])
    x_steps = np.arange(0, w - patch_size[2] + stride[2], stride[2])
    z_steps, y_steps, x_steps = [np.clip(s, 0, img.shape[i] - patch_size[i]) for i, s in enumerate([z_steps, y_steps, x_steps])]

    model.eval()
    with torch.no_grad():
        for z in z_steps:
            for y in y_steps:
                for x in x_steps:
                    patch = img_norm[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]]
                    tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)
                    
                    output = model(tensor)
                    if isinstance(output, tuple): output = output[0]
                    
                    prob = torch.softmax(output, dim=1)[:, 1, ...].cpu().squeeze().numpy()
                    prob_map[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += prob
                    cnt_map[z:z+patch_size[0], y:y+patch_size[1], x:x+patch_size[2]] += 1
                    
    return prob_map / (cnt_map + 1e-8)

def calc_comprehensive_metrics(pred, target):
    """ 📊 一次計算 Dice, Sensitivity, Precision, HD95 """
    pred_bool = pred > 0
    target_bool = target > 0

    # 1. 基礎重疊計算
    TP = np.sum(pred_bool & target_bool)
    FP = np.sum(pred_bool & ~target_bool)
    FN = np.sum(~pred_bool & target_bool)

    dice = (2.0 * TP + 1e-5) / (2.0 * TP + FP + FN + 1e-5)
    sensitivity = (TP + 1e-5) / (TP + FN + 1e-5) # 召回率 (防漏診)
    precision = (TP + 1e-5) / (TP + FP + 1e-5)   # 精準度 (防誤診)

    # 2. HD95 邊界距離計算 (使用 KDTree 加速)
    try:
        # 取得表面邊界
        pred_border = np.bitwise_xor(pred_bool, scipy.ndimage.binary_erosion(pred_bool))
        target_border = np.bitwise_xor(target_bool, scipy.ndimage.binary_erosion(target_bool))

        pred_pts = np.argwhere(pred_border)
        target_pts = np.argwhere(target_border)

        if len(pred_pts) == 0 or len(target_pts) == 0:
            hd95 = 50.0 # 懲罰值 (如果完全沒切到或全切錯)
        else:
            tree_pred = cKDTree(pred_pts)
            tree_target = cKDTree(target_pts)
            d1, _ = tree_pred.query(target_pts)
            d2, _ = tree_target.query(pred_pts)
            hd95 = np.percentile(np.concatenate([d1, d2]), 95)
    except Exception:
        hd95 = 50.0

    return dice, sensitivity, precision, hd95

def build_evaluation_model(model_name, img_size, device, yaml_config):
    if model_name == "ConvNeXt_UNETR":
        encoder = ConvNeXtV2_3D_Encoder(in_chans=1, dims=[96, 192, 384, 768])
        use_ag = yaml_config.get("use_attention_gate", False)
        model = ABUS_ConvNeXt_UNETR(encoder=encoder, num_classes=2, use_attention_gate=use_ag)
    elif model_name == "ConvNeXt_Mamba_UNETR":
        stg = yaml_config.get("mamba_stage", 2)
        f_type = yaml_config.get("fusion_type", "channel_spatial")
        encoder = ConvNeXt_Mamba_3D_Encoder(
            in_chans=1, depths=[3, 3, 9, 3], dims=[96, 192, 384, 768],
            mamba_stage=stg, fusion_type=f_type
        )
        use_ag = yaml_config.get("use_attention_gate", False)
        model = ABUS_ConvNeXt_UNETR(encoder=encoder, num_classes=2, use_attention_gate=use_ag)
    elif model_name == "Swin_UNETR":
        encoder = ABUS_3D_SwinEncoder(img_size=img_size)
        model = ABUS_Swin_UNETR(encoder=encoder)
    elif model_name == "ViT_UNETR":
        model = ABUS_ViT_UNETR(img_size=img_size, patch_size=(4, 4, 4))
    else:
        raise ValueError(f"❌ 找不到指定的分割評估模型: {model_name}")
    return model.to(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f: yaml_config = yaml.safe_load(f)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model_name = yaml_config.get("model_name", "ConvNeXt_UNETR")
    segmenter = build_evaluation_model(model_name, tuple(yaml_config['crop_size']), device, yaml_config)
    
    seg_weight = f"weights/abus_3d_{model_name.lower()}_best_fold{args.fold}_{yaml_config['save_tag']}.pth"
    state_dict = torch.load(seg_weight, map_location=device)
    
    new_state_dict = {}
    for k, v in state_dict.items():
        clean_key = k.replace("module.", "")
        if "offset_net" in clean_key and "offset_mask_net" not in clean_key:
            clean_key = clean_key.replace("offset_net", "offset_mask_net")
        new_state_dict[clean_key] = v
            
    segmenter.load_state_dict(new_state_dict, strict=False)
    
    classifier = ConvNeXtV2_Classifier(in_chans=1, embed_dim=96, num_classes=1).to(device)
    cls_run_name = yaml_config.get("cls_run_name", "Cls_FM_ConvNeXt_SwinJEPA")
    cls_weight = f"weights/abus_3d_convnext_v2_classifier_best_fold{args.fold}_{cls_run_name}.pth"
    classifier.load_state_dict(torch.load(cls_weight, map_location=device))
    classifier.eval()

    with open(yaml_config.get("k_fold_plan", "kfold_plan.json"), "r") as f: plans = json.load(f)
    test_files = next(p for p in plans if p["fold"] == args.fold)["test"]

    raw_metrics, cascade_metrics = [], []
    
    print(f"🕵️ Fold {args.fold} 海關與推論啟動...")
    for f_name in tqdm(test_files):
        img = np.load(os.path.join(yaml_config['img_dir'], f_name))
        gt = np.load(os.path.join(yaml_config['mask_dir'], f_name))
        
        prob_map = sliding_window_inference(segmenter, img, yaml_config['crop_size'], (32, 32, 32), device)
        pred_raw = (prob_map > 0.5).astype(np.uint8)
        
        # 計算四個指標
        raw_metrics.append(calc_comprehensive_metrics(pred_raw, gt))
        
        pred_cascade = filter_false_positives_with_classifier(
            img_numpy=img, pred_mask=pred_raw, classifier_model=classifier, 
            device=device, threshold=0.3, gt_mask=gt
        )
        cascade_metrics.append(calc_comprehensive_metrics(pred_cascade, gt))

    # 計算平均值
    avg_raw = np.mean(raw_metrics, axis=0)
    avg_cas = np.mean(cascade_metrics, axis=0)

    # 💡 使用特殊格式印出，讓 main_kfold 擷取
    print(f"FOLD_METRICS_RAW: Dice={avg_raw[0]:.4f}, Sens={avg_raw[1]:.4f}, Prec={avg_raw[2]:.4f}, HD95={avg_raw[3]:.4f}")
    print(f"FOLD_METRICS_CASCADE: Dice={avg_cas[0]:.4f}, Sens={avg_cas[1]:.4f}, Prec={avg_cas[2]:.4f}, HD95={avg_cas[3]:.4f}")