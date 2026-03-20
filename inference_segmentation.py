import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from model_encoder import ABUS_3D_Encoder
from model_segmentation import ABUS_3D_Segmenter

def main():
    print("🎨 啟動 3D ABUS 腫瘤預測視覺化 (純淨版)...")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 1. 初始化模型並載入剛剛 Fine-tune 好的權重
    encoder = ABUS_3D_Encoder()
    segmenter = ABUS_3D_Segmenter(encoder=encoder).to(device)
    
    weight_path = "abus_3d_segmenter_best.pth"
    if os.path.exists(weight_path):
        # 處理 DataParallel 存檔可能帶有 module. 的前綴
        state_dict = torch.load(weight_path, map_location=device)
        clean_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        segmenter.load_state_dict(clean_dict, strict=True)
        print("✅ 成功載入微調後的分割模型權重！")
    else:
        print(f"❌ 找不到權重檔 {weight_path}，請確認檔名！")
        return

    segmenter.eval()

    # 2. 讀取乾淨的新版資料 (先看 case_000)
    target_case = "case_000.npy"
    img_path = f"../ABUSdata/datasets/finetune_public_fixed/train_images/{target_case}"
    mask_path = f"../ABUSdata/datasets/finetune_public_fixed/train_masks/{target_case}"

    print(f"📂 正在讀取測試案例: {target_case}")
    img_array = np.load(img_path)
    mask_array = np.load(mask_path)

    # 3. 尋找真實腫瘤 (因為資料很乾淨，直接找 > 0 的地方即可)
    z_idx, y_idx, x_idx = np.where(mask_array > 0)
    
    if len(z_idx) == 0:
        print("❌ 這個案例的 Mask 是空的！請換 case_001.npy 試試看。")
        return
        
    print(f"🎯 鎖定腫瘤！腫瘤包含 {len(z_idx)} 個像素。")

    # 4. 算出腫瘤中心點
    center_z = int(np.median(z_idx))
    center_y = int(np.median(y_idx))
    center_x = int(np.median(x_idx))

    # 5. 切出 (32, 128, 128) 的預測框，並防呆避免越界
    d, h, w = img_array.shape
    cd, ch, cw = 32, 128, 128

    start_z = max(0, min(center_z - cd // 2, d - cd))
    start_y = max(0, min(center_y - ch // 2, h - ch))
    start_x = max(0, min(center_x - cw // 2, w - cw))

    img_crop = img_array[start_z:start_z+cd, start_y:start_y+ch, start_x:start_x+cw]
    mask_crop = mask_array[start_z:start_z+cd, start_y:start_y+ch, start_x:start_x+cw]

    # 轉 Tensor 並正規化
    img_tensor = torch.from_numpy(img_crop).float().unsqueeze(0).unsqueeze(0) / 255.0
    img_tensor = img_tensor.to(device)

    # 6. 讓模型進行預測
    print("🧠 模型思考中...")
    with torch.no_grad():
        logits = segmenter(img_tensor)
        
        # 💡 新增：取得預測機率 (Softmax)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        tumor_prob = probs[1] # 取出「是腫瘤」的機率圖 [32, 128, 128]
        
        # 💡 新增：降低門檻，只要有 20% 信心我們就把它當成腫瘤！
        pred_mask_20 = (tumor_prob > 0.5).astype(np.uint8)

    # 7. 繪圖 (取腫瘤最中間的那一層切片來展示)
    mid_slice = cd // 2
    
    plt.figure(figsize=(20, 5)) # 加寬圖片來放 4 張圖
    
    # 1. 原始超音波影像
    plt.subplot(1, 4, 1)
    plt.title("Ultrasound Image")
    plt.imshow(img_crop[mid_slice, :, :], cmap='gray')
    plt.axis('off')

    # 2. 醫生的 Ground Truth
    plt.subplot(1, 4, 2)
    plt.title("Ground Truth (Doctor)")
    plt.imshow(img_crop[mid_slice, :, :], cmap='gray')
    # 用紅色半透明疊加真實標籤
    plt.imshow(np.ma.masked_where(mask_crop[mid_slice, :, :] == 0, mask_crop[mid_slice, :, :]), cmap='Reds', alpha=0.5)
    plt.axis('off')

    # 3. 模型的真實想法 (機率熱力圖)
    plt.subplot(1, 4, 3)
    plt.title("Model Confidence (Heatmap)")
    plt.imshow(img_crop[mid_slice, :, :], cmap='gray')
    # 使用 jet colormap 顯示機率，越紅代表機率越高，藍色代表機率低
    plt.imshow(tumor_prob[mid_slice, :, :], cmap='jet', alpha=0.5, vmin=0, vmax=1) 
    plt.axis('off')

    # 4. 降低門檻的預測結果 (Threshold = 20%)
    plt.subplot(1, 4, 4)
    plt.title("Prediction (Threshold=0.5)")
    plt.imshow(img_crop[mid_slice, :, :], cmap='gray')
    # 用綠色半透明疊加預測標籤
    plt.imshow(np.ma.masked_where(pred_mask_20[mid_slice, :, :] == 0, pred_mask_20[mid_slice, :, :]), cmap='Greens', alpha=0.5)
    plt.axis('off')

    plt.tight_layout()
    save_file = "segmentation_result_heatmap.png"
    plt.savefig(save_file, dpi=300, bbox_inches='tight')
    print(f"🎉 繪製完成！請查看 {save_file}")

if __name__ == "__main__":
    main()