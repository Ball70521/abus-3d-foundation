import os
import torch
import numpy as np
from torch.utils.data import Dataset

class ABUS_Pretrain_Dataset(Dataset):
    def __init__(self, img_dir, file_list=None, crop_size=(32, 128, 128), noise_std=0.2):
        """
        img_dir: 超音波影像資料夾路徑 (不需 Mask！)
        file_list: 若有 K-Fold 或特定名單分配，可傳入 list
        crop_size: 隨機裁切的 3D 尺寸
        noise_std: 斑點雜訊的強度 (標準差，預設 0.2 模擬中度超音波雜訊)
        """
        self.img_dir = img_dir
        self.crop_size = crop_size
        self.noise_std = noise_std

        # 乾淨的名單分流邏輯
        if file_list is not None:
            self.file_list = file_list
        else:
            self.file_list = sorted([f for f in os.listdir(img_dir) if f.endswith('.npy')])
            
        print(f"📦 MAE+DAE 預訓練資料集載入完成，共 {len(self.file_list)} 個無標註案例。")

    def __len__(self):
        return len(self.file_list)
        
    def apply_speckle_noise(self, img_tensor):
        """
        💡 核心機制：生成超音波特有的「乘性斑點雜訊 (Multiplicative Speckle Noise)」
        數學模型: I_noisy = I + I * N(0, std^2)
        """
        # 1. 生成與影像同形狀的高斯分佈雜訊 N(0, std^2)
        noise = torch.randn_like(img_tensor) * self.noise_std
        
        # 2. 乘性疊加 (符合超音波物理特性：越亮的地方雜訊波動越大)
        noisy_img = img_tensor + img_tensor * noise
        
        # 3. 確保數值不會因為加上雜訊而超出 0.0 ~ 1.0 的安全範圍
        noisy_img = torch.clamp(noisy_img, 0.0, 1.0)
        return noisy_img

    def __getitem__(self, idx):
        file_name = self.file_list[idx]
        
        # 讀取獨立檔案 (使用 mmap 省記憶體)
        img = np.load(os.path.join(self.img_dir, file_name), mmap_mode='r')

        d, h, w = img.shape
        cd, ch, cw = self.crop_size

        # 防禦機制：如果原始影像比裁切框還小，先在周圍補零 (Padding)
        pad_d = max(0, cd - d)
        pad_h = max(0, ch - h)
        pad_w = max(0, cw - w)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            img = np.pad(img, ((0, pad_d), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
            d, h, w = img.shape # 更新尺寸

        # 💡 差異點 1：完全隨機的 3D 空間裁切 (強迫模型學習所有組織結構)
        start_d = np.random.randint(0, max(1, d - cd + 1))
        start_h = np.random.randint(0, max(1, h - ch + 1))
        start_w = np.random.randint(0, max(1, w - cw + 1))

        # 執行裁切
        img_crop = img[start_d:start_d+cd, start_h:start_h+ch, start_w:start_w+cw]

        # 將 uint8 (0-255) 轉 Tensor 並除以 255 變成 0.0 ~ 1.0 的標準浮點數
        clean_img_tensor = torch.from_numpy(img_crop.copy()).float().unsqueeze(0) / 255.0
        
        # 💡 差異點 2：生成對抗 DAE 的考題 (加上斑點雜訊的圖)
        noisy_img_tensor = self.apply_speckle_noise(clean_img_tensor)

        # 回傳一對資料：(要餵給模型當輸入的髒圖, 拿來算 Loss 對答案的乾淨原圖)
        return noisy_img_tensor, clean_img_tensor