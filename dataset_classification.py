import os
import random
import torch
import numpy as np
from torch.utils.data import Dataset

class ABUS_Classification_Dataset(Dataset):
    def __init__(self, img_dir, mask_dir, file_list, crop_size=(64, 64, 64), pos_ratio=0.5):
        """
        pos_ratio: 控制每個 Batch 中，正樣本 (腫瘤) 出現的機率。預設 0.5。
        """
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.file_list = file_list
        self.crop_size = crop_size
        self.pos_ratio = pos_ratio
        print(f"📦 分類資料集載入完成，共 {len(self.file_list)} 個病患案例。")

    def __len__(self):
        return len(self.file_list)

    def _get_valid_tissue_bounds(self, img):
        """ 💡 尋找有效的組織邊界，避免切到純黑的無效區域 """
        # 假設大於 0 的像素就是有效組織 (可依據你的資料集分布微調)
        valid_coords = np.where(img > 10) 
        if len(valid_coords[0]) == 0:
            return 0, img.shape[0], 0, img.shape[1], 0, img.shape[2]
            
        min_d, max_d = np.min(valid_coords[0]), np.max(valid_coords[0])
        min_h, max_h = np.min(valid_coords[1]), np.max(valid_coords[1])
        min_w, max_w = np.min(valid_coords[2]), np.max(valid_coords[2])
        return min_d, max_d, min_h, max_h, min_w, max_w

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        img = np.load(os.path.join(self.img_dir, filename), mmap_mode='r')
        mask = np.load(os.path.join(self.mask_dir, filename), mmap_mode='r')
        
        d, h, w = img.shape
        cd, ch, cw = self.crop_size

        # 決定這次要切正樣本 (1) 還是負樣本 (0)
        is_positive = random.random() < self.pos_ratio
        
        # 檢查該病患是否有腫瘤，如果完全健康 (mask 全 0)，強制設為負樣本
        fg_indices = np.where(mask > 0)
        if len(fg_indices[0]) == 0:
            is_positive = False

        if is_positive:
            # 🎯 [正樣本採樣]：找到腫瘤中心
            mid_d = int(np.mean(fg_indices[0]))
            mid_h = int(np.mean(fg_indices[1]))
            mid_w = int(np.mean(fg_indices[2]))
            
            # 🌪️ [終極資料增強]：大範圍隨機偏移
            # 我們讓腫瘤中心可以在 Patch 的 [-20, 20] 範圍內隨便亂跑
            # 這樣腫瘤有時候會在正中間，有時候會貼著邊緣，逼迫模型看遍整個 64x64x64 空間！
            margin_d = cd // 2 - 12  # 預留一點邊緣，確保腫瘤不會整顆跑出去
            margin_h = ch // 2 - 15
            margin_w = cw // 2 - 15
            
            shift_d = random.randint(-margin_d, margin_d)
            shift_h = random.randint(-margin_h, margin_h)
            shift_w = random.randint(-margin_w, margin_w)

            start_d = max(0, min(mid_d - cd//2 + shift_d, d - cd))
            start_h = max(0, min(mid_h - ch//2 + shift_h, h - ch))
            start_w = max(0, min(mid_w - cw//2 + shift_w, w - cw))
            label = 1.0

        else:
            # 🛡️ [負樣本採樣]：在健康組織內盲切，且必須避開腫瘤
            min_d, max_d, min_h, max_h, min_w, max_w = self._get_valid_tissue_bounds(img)
            
            # 設定安全防護：最多嘗試 50 次，找不到就取正中心
            max_attempts = 50
            start_d, start_h, start_w = 0, 0, 0
            
            for _ in range(max_attempts):
                # 在有效組織範圍內隨機找起點
                temp_d = random.randint(min_d, max(min_d, max_d - cd))
                temp_h = random.randint(min_h, max(min_h, max_h - ch))
                temp_w = random.randint(min_w, max(min_w, max_w - cw))
                
                # 檢查這個區域內有沒有碰到腫瘤的 Mask
                crop_mask = mask[temp_d:temp_d+cd, temp_h:temp_h+ch, temp_w:temp_w+cw]
                
                # 💡 如果這塊區域 100% 沒有腫瘤，就是完美的負樣本！
                if np.sum(crop_mask) == 0:
                    start_d, start_h, start_w = temp_d, temp_h, temp_w
                    break
            
            label = 0.0

        # 進行裁切
        img_crop = img[start_d:start_d+cd, start_h:start_h+ch, start_w:start_w+cw]
        
        # 基本正規化 (與你的預訓練/分割對齊)
        img_crop = img_crop.astype(np.float32)
        p_low, p_high = np.percentile(img_crop, [0.1, 99.9])
        if p_high - p_low > 0:
            img_crop = np.clip(img_crop, p_low, p_high)
            img_crop = (img_crop - p_low) / (p_high - p_low)
        else:
            img_crop = img_crop / (np.max(img_crop) + 1e-8)

        # 轉換為 Tensor (分類任務只需要 Img 和 Label)
        img_tensor = torch.from_numpy(img_crop).unsqueeze(0).float()
        label_tensor = torch.tensor([label]).float() 

        return img_tensor, label_tensor