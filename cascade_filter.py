import torch
import numpy as np
from scipy.ndimage import label

def filter_false_positives_with_classifier(img_numpy, pred_mask, classifier_model, device, crop_size=(64, 64, 64), threshold=0.5, gt_mask=None):
    """
    img_numpy: 原始 3D 超音波影像 (未裁切的全圖)
    pred_mask: 分割模型輸出的 3D 預測 Mask (0 或 1)
    classifier_model: 已經載入權重的 Swin_Classifier
    """
    # 1. 找尋 3D 空間中所有獨立的「連通塊」(尋找所有被分割出來的潛在腫瘤)
    labeled_mask, num_features = label(pred_mask > 0)
    
    # 建立一張全新的空白 Mask，只存活下來的真腫瘤
    clean_mask = np.zeros_like(pred_mask, dtype=np.uint8)
    
    print(f"\n🕵️ 級聯系統啟動：分割模型共標出 {num_features} 個潛在區域，交給大腦進行審查...")

    if num_features == 0:
        return clean_mask # 根本沒切到東西，直接回傳空圖

    cd, ch, cw = crop_size
    d, h, w = img_numpy.shape
    
    classifier_model.eval()
    
    with torch.no_grad():
        for i in range(1, num_features + 1):
            # 取出第 i 個潛在腫瘤的 3D 座標
            blob_mask = (labeled_mask == i)
            coords = np.argwhere(blob_mask)
            
            # 找到這個團塊的 3D 正中心
            mid_d = int(np.mean(coords[:, 0]))
            mid_h = int(np.mean(coords[:, 1]))
            mid_w = int(np.mean(coords[:, 2]))
            
            # 以中心點為基準，向外擴張切出 64x64x64 的 Patch (並加入邊界安全保護)
            start_d = max(0, min(mid_d - cd // 2, d - cd))
            start_h = max(0, min(mid_h - ch // 2, h - ch))
            start_w = max(0, min(mid_w - cw // 2, w - cw))
            
            crop_img = img_numpy[start_d:start_d+cd, start_h:start_h+ch, start_w:start_w+cw]
            
            # 💡 [關鍵]：必須做與分類器訓練時一模一樣的正規化！
            crop_img = crop_img.astype(np.float32)
            p_low, p_high = np.percentile(crop_img, [0.1, 99.9])
            if p_high - p_low > 0:
                crop_img = np.clip(crop_img, p_low, p_high)
                crop_img = (crop_img - p_low) / (p_high - p_low)
            else:
                crop_img = crop_img / (np.max(crop_img) + 1e-8)
                
            # 轉成 Tensor 送入分類器 [B, C, D, H, W] -> [1, 1, 64, 64, 64]
            tensor_img = torch.from_numpy(crop_img).unsqueeze(0).unsqueeze(0).float().to(device)
            
            # 取得判斷機率
            logits = classifier_model(tensor_img)
            prob = torch.sigmoid(logits).item()
            
            # ==========================================
            # 情報收集：偷看答案，確認是真腫瘤還是假雜訊
            # ==========================================
            if gt_mask is not None:
                # 計算模型切出的這塊，跟醫生標註的 GT 有多少像素重疊
                blob_gt_overlap = np.sum(blob_mask & (gt_mask > 0))
                is_true_tumor = blob_gt_overlap > 10 # 只要重疊超過 10 個 voxel，就視為真腫瘤
                
                if is_true_tumor:
                    print(f"   🟢 [真腫瘤] 惡性機率: {prob:.4f} (與 GT 重疊: {blob_gt_overlap} 像素)")
                else:
                    print(f"   🔴 [假雜訊] 惡性機率: {prob:.4f}")
            # ==========================================
            
            # 判決時刻
            if prob >= threshold:
                print(f"   ✅ 區域 {i}: 惡性機率 {prob:.4f} -> [放行] 保留為真腫瘤！")
                clean_mask[blob_mask] = 1 # 允許存活，寫入最終 Mask
            else:
                print(f"   ❌ 區域 {i}: 惡性機率 {prob:.4f} -> [攔截] 判定為假陽性雜訊。")

    # 統計最終存活下來的數量
    final_features = np.max(label(clean_mask)[0])
    print(f"🛡️ 審查完畢：過濾掉 {num_features - final_features} 個假陽性，最終保留 {final_features} 個真腫瘤。\n")
    
    return clean_mask