import os
import torch
import numpy as np
import torch.nn.functional as F  # 💡 新增：引入神經網路函數庫來做 Padding
from torch.utils.data import Dataset

# 💡 修正 1：補回 Class 宣告！
class ABUS_MultiFile_Dataset(Dataset):
    
    # 💡 修正 2：確保 __init__、__len__、__getitem__ 都在同一條垂直線上對齊
    def __init__(self, img_dir, mask_dir, file_list=None, crop_size=(32, 128, 128), pos_ratio=0.5):
        """
        pos_ratio: 有多少機率強迫裁切框必須包含腫瘤 (預設 50%)
        """
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.crop_size = crop_size
        self.pos_ratio = pos_ratio

        # 💡 乾淨的名單分流邏輯
        if file_list is not None:
            # 如果 K-Fold 指揮官有發名單，就乖乖照著指派的名單讀取
            self.file_list = file_list
        else:
            # 如果沒有發名單，就抓資料夾裡所有的 .npy
            self.file_list = sorted([f for f in os.listdir(img_dir) if f.endswith('.npy')])
            
        print(f"📦 資料集載入完成，此 Fold 共有 {len(self.file_list)} 個獨立案例。")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_name = self.file_list[idx]
        
        # 讀取獨立檔案 (使用 mmap_mode 省記憶體)
        img = np.load(os.path.join(self.img_dir, file_name), mmap_mode='r')
        mask = np.load(os.path.join(self.mask_dir, file_name), mmap_mode='r')

        d, h, w = img.shape
        cd, ch, cw = self.crop_size

        # 💡 防禦機制：如果原始影像比裁切框還小，先在周圍補零 (Padding)
        pad_d = max(0, cd - d)
        pad_h = max(0, ch - h)
        pad_w = max(0, cw - w)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            img = np.pad(img, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            mask = np.pad(mask, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            d, h, w = img.shape # 更新補完後的尺寸

        # 💡 核心機制：腫瘤導航裁切 (Foreground Oversampling)
        has_tumor = np.any(mask > 0)
        if has_tumor and np.random.rand() < self.pos_ratio:
            # 50% 機率，且真的有腫瘤時 -> 找出腫瘤座標，並將裁切框隨機套在腫瘤附近
            z_coords, y_coords, x_coords = np.where(mask > 0)
            # 隨機挑選腫瘤中的一個像素作為「參考點」
            rand_idx = np.random.randint(0, len(z_coords))
            center_d = z_coords[rand_idx]
            center_h = y_coords[rand_idx]
            center_w = x_coords[rand_idx]
            
            # 計算包含此參考點的合法起點範圍
            start_d = np.random.randint(max(0, center_d - cd + 1), min(d - cd + 1, center_d + 1))
            start_h = np.random.randint(max(0, center_h - ch + 1), min(h - ch + 1, center_h + 1))
            start_w = np.random.randint(max(0, center_w - cw + 1), min(w - cw + 1, center_w + 1))
        else:
            # 50% 機率，或者是健康樣本時 -> 純隨機裁切 (學習背景與雜訊)
            start_d = np.random.randint(0, d - cd + 1)
            start_h = np.random.randint(0, h - ch + 1)
            start_w = np.random.randint(0, w - cw + 1)

        # 執行裁切
        img_crop = img[start_d:start_d+cd, start_h:start_h+ch, start_w:start_w+cw]
        mask_crop = mask[start_d:start_d+cd, start_h:start_h+ch, start_w:start_w+cw]

        # 將 uint8 (0-255) 轉回 Tensor 並除以 255 變成 0-1
        img_tensor = torch.from_numpy(img_crop.copy()).float().unsqueeze(0) / 255.0
        mask_tensor = torch.from_numpy(mask_crop.copy()).long()

        # # ==========================================
        # # 💡 終極戰術：將實心 Label 掏空成 3D 邊界 (Edge Map)
        # # ==========================================
        # # 1. 為了使用卷積等級的切片操作，先把它擴張成 (1, 1, D, H, W) 並轉成浮點數
        # m = mask_tensor.unsqueeze(0).unsqueeze(0).float()
        
        # # 2. 計算三個維度的差異 (梯度)
        # grad_d = torch.abs(m[:, :, 1:, :, :] - m[:, :, :-1, :, :])
        # grad_h = torch.abs(m[:, :, :, 1:, :] - m[:, :, :, :-1, :])
        # grad_w = torch.abs(m[:, :, :, :, 1:] - m[:, :, :, :, :-1])
        
        # # 3. 補零對齊，維持 (D, H, W) 尺寸不變
        # grad_d = F.pad(grad_d, (0, 0, 0, 0, 0, 1))
        # grad_h = F.pad(grad_h, (0, 0, 0, 1, 0, 0))
        # grad_w = F.pad(grad_w, (1, 0, 0, 0, 0, 0))
        
        # # 4. 合併三個方向的梯度，並限制最大值為 1 (形成純粹的 0 與 1 邊界圖)
        # edge_mask = torch.clamp(grad_d + grad_h + grad_w, 0.0, 1.0)
        
        # # 5. 轉回 Dataset 預期的 (D, H, W) 形狀與 long 型態
        # mask_tensor = edge_mask.squeeze(0).squeeze(0).long()
        # # ==========================================
        
        return img_tensor, mask_tensor