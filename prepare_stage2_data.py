import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2, 3" # 視你的 GPU 狀況調整
import torch
import numpy as np
import glob
from tqdm import tqdm

# 載入 Stage 1 模型
from model_swin_encoder import ABUS_3D_SwinEncoder
from model_segmentation import ABUS_Swin_UNETR
# 💡 借用 MONAI 的滑動視窗推論，用 128 的框去掃描整張任意大小的圖
from monai.inferers import sliding_window_inference 

def get_crop_bounds(center, crop_size, max_shape):
    """計算裁切邊界，並處理超出影像範圍的狀況"""
    d_c, h_c, w_c = center
    cd, ch, cw = crop_size
    d_max, h_max, w_max = max_shape

    # 計算預計的起點與終點 (以中心點往外擴張一半)
    d_start = int(d_c - cd // 2)
    h_start = int(h_c - ch // 2)
    w_start = int(w_c - cw // 2)

    # 確保起點不小於 0
    d_start = max(0, min(d_start, d_max - cd))
    h_start = max(0, min(h_start, h_max - ch))
    w_start = max(0, min(w_start, w_max - cw))
    
    return d_start, h_start, w_start

def main():
    print("🌟 啟動 Stage 2 離線資料準備產線：ROI 精準裁切")

    # ==========================================
    # 1. 路徑與參數設定
    # ==========================================
    # 💡 這裡放你「最原始、未處理」的整張圖與精細 Mask 路徑
    RAW_IMG_DIR = "../ABUSdata/datasets/pretrain_fix"
    RAW_MASK_DIR = "../ABUSdata/datasets/mask_fix"
    
    # 💡 裁切後的新家 (Stage 2 會從這裡讀資料)
    OUT_IMG_DIR = "../ABUSdata/datasets/stage2_train_64/images"
    OUT_MASK_DIR = "../ABUSdata/datasets/stage2_train_64/masks"
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUT_MASK_DIR, exist_ok=True)

    STAGE1_WEIGHTS = "weights/stage1_128_best.pth"
    STAGE2_CROP_SIZE = (64, 64, 64)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ==========================================
    # 2. 載入 Stage 1 定位大腦
    # ==========================================
    print(f"🧠 載入 Stage 1 導航權重: {STAGE1_WEIGHTS}")
    encoder = ABUS_3D_SwinEncoder(img_size=(128, 128, 128))
    model = ABUS_Swin_UNETR(encoder=encoder, num_classes=1)

    if not os.path.exists(STAGE1_WEIGHTS):
        print("❌ 找不到 Stage 1 權重！請先確認 train_stage1_detection.py 已經跑完並產生存檔。")
        return
        
    state_dict = torch.load(STAGE1_WEIGHTS, map_location=device)
    clean_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state_dict)
    model.to(device)
    model.eval()

    # ==========================================
    # 3. 掃描與裁切迴圈
    # ==========================================
    file_list = sorted(glob.glob(os.path.join(RAW_IMG_DIR, '*.npy')))
    print(f"📦 準備處理 {len(file_list)} 個案例...")

    with torch.no_grad():
        for file_path in tqdm(file_list):
            file_name = os.path.basename(file_path)
            mask_path = os.path.join(RAW_MASK_DIR, file_name)
            
            # 讀取原始 Numpy (D, H, W)
            raw_img = np.load(file_path)
            raw_mask = np.load(mask_path)
            
            # 轉成模型需要的格式: [Batch, Channel, D, H, W] -> [1, 1, D, H, W]
            img_tensor = torch.from_numpy(raw_img.copy()).float().unsqueeze(0).unsqueeze(0) / 255.0
            img_tensor = img_tensor.to(device)

            # 💡 使用滑動視窗推論 (不管原圖多大，都會用 128 的框去掃描組合)
            pred_logits = sliding_window_inference(
                inputs=img_tensor, 
                roi_size=(128, 128, 128), 
                sw_batch_size=4, 
                predictor=model
            )
            
            # 轉成 0/1 的預測 Mask
            pred_prob = torch.sigmoid(pred_logits).squeeze().cpu().numpy()
            pred_binary = (pred_prob > 0.5).astype(np.uint8)

            # 💡 尋找預測框的中心點
            coords = np.argwhere(pred_binary > 0)
            if len(coords) > 0:
                # 算幾何中心
                d_c, h_c, w_c = coords.mean(axis=0)
            else:
                # [例外處理] 如果模型眼瞎沒找到，退回圖片正中央
                print(f"⚠️ 警告: {file_name} 未偵測到目標，採用物理中心點。")
                d_c, h_c, w_c = np.array(raw_img.shape) / 2.0

            # 根據中心點計算 64x64x64 的起點
            d_start, h_start, w_start = get_crop_bounds((d_c, h_c, w_c), STAGE2_CROP_SIZE, raw_img.shape)
            cd, ch, cw = STAGE2_CROP_SIZE

            # 🔪 在原始圖片和精細 Mask 上動刀！
            cropped_img = raw_img[d_start:d_start+cd, h_start:h_start+ch, w_start:w_start+cw]
            cropped_mask = raw_mask[d_start:d_start+cd, h_start:h_start+ch, w_start:w_start+cw]

            # 存檔至 Stage 2 專屬資料夾
            np.save(os.path.join(OUT_IMG_DIR, file_name), cropped_img)
            np.save(os.path.join(OUT_MASK_DIR, file_name), cropped_mask)

    print("\n✅ 所有資料裁切完畢！Stage 2 的專屬彈藥庫已經準備好在：", OUT_IMG_DIR)

if __name__ == "__main__":
    main()