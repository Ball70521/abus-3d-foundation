import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import label

class ABUS_Classification_Dataset(Dataset):
    def __init__(self, img_dir, mask_dir, file_list, crop_size=(64, 64, 64), pos_ratio=0.5, hard_neg_dir=None, fold=None):
        """
        :param hard_neg_dir: 困難負樣本的根目錄 (例如 "datasets/hard_negatives")
        :param fold: 當前的 Fold，用來確保不發生 Data Leakage
        """
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.file_list = file_list
        self.crop_size = crop_size
        self.pos_ratio = pos_ratio
        
        # 💡 [新增] 困難樣本庫系統
        self.hard_neg_files = []
        if hard_neg_dir and fold is not None:
            fold_dir = os.path.join(hard_neg_dir, f"fold{fold}")
            if os.path.exists(fold_dir):
                self.hard_neg_files = glob.glob(os.path.join(fold_dir, "*.npy"))
                print(f"📦 [Dataset] Fold {fold} 成功掛載 {len(self.hard_neg_files)} 個困難負樣本！")

        # 為了保證每個 Epoch 有足夠的採樣次數，設定虛擬長度
        self.epoch_length = len(file_list) * 10 

    def __len__(self):
        return self.epoch_length

    def _normalize(self, patch):
        """ 標準的局部 0.1~99.9% 正規化 (訓練階段專用) """
        patch = patch.astype(np.float32)
        p_low, p_high = np.percentile(patch, [0.1, 99.9])
        if p_high - p_low > 0:
            patch = np.clip(patch, p_low, p_high)
            patch = (patch - p_low) / (p_high - p_low)
        else:
            patch = patch / (np.max(patch) + 1e-8)
        return patch

    def __getitem__(self, idx):
        # 🎲 第一層擲骰子：決定這個樣本要是 Positive 還是 Negative
        is_positive = random.random() < self.pos_ratio
        
        if is_positive:
            # ==========================================
            # 🟢 產生真腫瘤 (Positive)
            # ==========================================
            while True:
                f_name = random.choice(self.file_list)
                mask = np.load(os.path.join(self.mask_dir, f_name))
                coords = np.argwhere(mask > 0)
                if len(coords) > 0:
                    break
                    
            img = np.load(os.path.join(self.img_dir, f_name))
            center = coords.mean(axis=0).astype(int)
            
            # 稍微加一點隨機偏移 (Data Augmentation)
            offset = [random.randint(-5, 5) for _ in range(3)]
            center = [c + o for c, o in zip(center, offset)]
            
            cd, ch, cw = self.crop_size
            d, h, w = img.shape
            s_d = max(0, min(center[0] - cd // 2, d - cd))
            s_h = max(0, min(center[1] - ch // 2, h - ch))
            s_w = max(0, min(center[2] - cw // 2, w - cw))
            
            patch = img[s_d:s_d+cd, s_h:s_h+ch, s_w:s_w+cw]
            patch = self._normalize(patch)
            
            # 回傳特徵與標籤 (1.0 代表惡性腫瘤)
            return torch.from_numpy(patch).unsqueeze(0).float(), torch.tensor([1.0], dtype=torch.float32)
            
        else:
            # 🎲 第二層擲骰子：決定是 Easy 還是 Hard Negative (各佔 50%)
            use_hard_neg = (random.random() < 0.5) and (len(self.hard_neg_files) > 0)
            
            if use_hard_neg:
                # ==========================================
                # 🔴 產生困難雜訊 (Hard Negative)
                # ==========================================
                # 直接從剛剛挖礦挖到的資料夾裡抽一個出來
                hard_file = random.choice(self.hard_neg_files)
                patch = np.load(hard_file)
                patch = self._normalize(patch)
                
                # 回傳特徵與標籤 (0.0 代表假陽性雜訊)
                return torch.from_numpy(patch).unsqueeze(0).float(), torch.tensor([0.0], dtype=torch.float32)
                
            else:
                # ==========================================
                # ⚪ 產生簡單雜訊 (Easy Negative / 黑色背景)
                # ==========================================
                f_name = random.choice(self.file_list)
                img = np.load(os.path.join(self.img_dir, f_name))
                mask = np.load(os.path.join(self.mask_dir, f_name))
                
                cd, ch, cw = self.crop_size
                d, h, w = img.shape
                
                # 隨機盲切，確保沒有切到 GT 腫瘤
                for _ in range(10): 
                    s_d = random.randint(0, d - cd)
                    s_h = random.randint(0, h - ch)
                    s_w = random.randint(0, w - cw)
                    patch_mask = mask[s_d:s_d+cd, s_h:s_h+ch, s_w:s_w+cw]
                    
                    if np.sum(patch_mask) == 0: # 確保裡面完全沒有腫瘤
                        break
                        
                patch = img[s_d:s_d+cd, s_h:s_h+ch, s_w:s_w+cw]
                patch = self._normalize(patch)
                
                # 回傳特徵與標籤 (0.0 代表安全背景)
                return torch.from_numpy(patch).unsqueeze(0).float(), torch.tensor([0.0], dtype=torch.float32)