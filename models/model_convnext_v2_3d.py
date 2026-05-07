import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 🛠️ 基礎建設：支援 3D 的特製層
# ==========================================

class LayerNorm3d(nn.Module):
    """ 
    為 3D CNN 量身打造的 LayerNorm。
    PyTorch 內建的 LayerNorm 預設處理最後一個維度 (channels_last)，
    但 CNN 的張量通常是 (B, C, D, H, W)，也就是 channels_first。
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]
            return x

class GRN3d(nn.Module):
    """ 
    🌟 ConvNeXt V2 的靈魂：Global Response Normalization 
    強迫不同的 Feature Channels 產生競爭，防止特徵坍塌，喚醒死去的特徵圖。
    運算維度：(B, D, H, W, C)
    """
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, 1, dim))

    def forward(self, x):
        # 沿著空間維度 (D, H, W) 計算 L2 Norm
        Gx = torch.norm(x, p=2, dim=(1, 2, 3), keepdim=True)
        # 除以所有 Channel 的平均值進行校準
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x

# class AdaptiveDeformableDWConv3d(nn.Module):
#     """
#     🦠 專為 3D ABUS 設計的自適應形變深度卷積 (純 PyTorch 實作)
#     利用輕量級網路預測空間偏移，將星芒狀腫瘤邊界拉入剛性卷積核的感受野中。
#     """
#     def __init__(self, dim, kernel_size=7):
#         super().__init__()
#         # 1. 形變力場預測器：看一眼局部特徵，決定 (x, y, z) 三個維度要怎麼扭曲空間
#         self.offset_net = nn.Sequential(
#             nn.Conv3d(dim, dim // 4, kernel_size=3, padding=1, groups=dim//4),
#             nn.GELU(),
#             nn.Conv3d(dim // 4, 3, kernel_size=1) # 輸出 3 個通道 (z, y, x) 的偏移量
#         )
        
#         # 💡 [關鍵] 初始化偏移量為 0，確保訓練初期等同於標準剛性卷積，防止梯度爆炸
#         nn.init.constant_(self.offset_net[-1].weight, 0)
#         nn.init.constant_(self.offset_net[-1].bias, 0)

#         # 2. 原本的大核深度卷積
#         self.dwconv = nn.Conv3d(dim, dim, kernel_size=kernel_size, padding=kernel_size//2, groups=dim)

#     def forward(self, x):
#         B, C, D, H, W = x.shape

#         # 1. 計算空間偏移量 [B, 3, D, H, W]
#         offsets = self.offset_net(x)

#         # 2. 生成標準 3D 空間網格 [-1, 1]
#         z_grid, y_grid, x_grid = torch.meshgrid(
#             torch.linspace(-1, 1, D, device=x.device),
#             torch.linspace(-1, 1, H, device=x.device),
#             torch.linspace(-1, 1, W, device=x.device),
#             indexing='ij'
#         )
#         # 組合網格 [D, H, W, 3] -> 擴展至 Batch Size [B, D, H, W, 3]
#         base_grid = torch.stack([x_grid, y_grid, z_grid], dim=-1).unsqueeze(0).expand(B, -1, -1, -1, -1)

#         # 3. 將偏移量加到標準網格上，產生「扭曲的空間」
#         offsets = offsets.permute(0, 2, 3, 4, 1) # [B, 3, D, H, W] -> [B, D, H, W, 3]
        
#         # 使用 tanh 限制最大偏移量 (例如最多偏移相鄰的 2 個像素)，確保訓練穩定性
#         deformed_grid = base_grid + torch.tanh(offsets) * (4.0 / max(H, W, D))

#         # 4. 根據變形後的網格重採樣特徵圖 (Grid Sample)
#         # 模型會自動將腫瘤不規則的邊緣「拉扯」進正確的位置
#         deformed_x = F.grid_sample(x, deformed_grid, mode='bilinear', padding_mode='border', align_corners=True)

#         # 5. 用標準的 7x7x7 剛性卷積核去處理已經變形的特徵圖
#         return self.dwconv(deformed_x)

class ModulatedDeformableDWConv3d(nn.Module):
    """
    🛡️ 戰略 B：調變自適應形變卷積 (Modulated Adaptive Deformable Conv / DCNv2 Style)
    預測空間偏移 (Offsets) 的同時，額外預測一個注意力權重 (Modulation Mask)，
    用來過濾掉抓錯的雜訊特徵。
    """
    def __init__(self, dim, kernel_size=7):
        super().__init__()
        # 1. 形變力場 + 雜訊過濾預測器：
        # 💡 [修改點] 輸出通道從 3 變成 4 (z, y, x 偏移量 + 1 個 Mask 權重)
        self.offset_mask_net = nn.Sequential(
            nn.Conv3d(dim, dim // 4, kernel_size=3, padding=1, groups=dim//4),
            nn.GELU(),
            nn.Conv3d(dim // 4, 4, kernel_size=1) 
        )
        
        # 💡 初始化安全鎖
        # 權重初始化為 0
        nn.init.constant_(self.offset_mask_net[-1].weight, 0)
        # 前 3 個通道 (Offsets) 的 Bias 設為 0
        nn.init.constant_(self.offset_mask_net[-1].bias[:3], 0)
        # 第 4 個通道 (Mask) 的 Bias 設為 0 (經過 Sigmoid 後會變成 0.5，讓模型一開始不偏不倚)
        nn.init.constant_(self.offset_mask_net[-1].bias[3], 0)

        # 2. 原本的大核深度卷積
        self.dwconv = nn.Conv3d(dim, dim, kernel_size=kernel_size, padding=kernel_size//2, groups=dim)

    def forward(self, x):
        B, C, D, H, W = x.shape

        # 1. 計算空間偏移量與 Mask 權重 [B, 4, D, H, W]
        out = self.offset_mask_net(x)
        offsets = out[:, :3, ...]
        
        # 💡 [關鍵新增] 使用 Sigmoid 將第 4 個通道的數值壓到 0 ~ 1 之間
        mask = torch.sigmoid(out[:, 3:, ...])

        # 2. 生成標準 3D 空間網格 [-1, 1]
        z_grid, y_grid, x_grid = torch.meshgrid(
            torch.linspace(-1, 1, D, device=x.device),
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing='ij'
        )
        base_grid = torch.stack([x_grid, y_grid, z_grid], dim=-1).unsqueeze(0).expand(B, -1, -1, -1, -1)

        # 3. 空間扭曲
        offsets = offsets.permute(0, 2, 3, 4, 1) 
        deformed_grid = base_grid + torch.tanh(offsets) * (4.0 / max(H, W, D))

        # 4. 根據變形後的網格重採樣特徵圖 (Grid Sample)
        deformed_x = F.grid_sample(x, deformed_grid, mode='bilinear', padding_mode='border', align_corners=True)

        # 5. 🛡️ 雜訊過濾：將抓回來的特徵乘上 Mask 信心權重
        deformed_x = deformed_x * mask

        # 6. 用標準的剛性卷積核處理過濾後的特徵圖
        return self.dwconv(deformed_x)

# ==========================================
# 🧱 核心積木：3D ConvNeXt V2 Block
# ==========================================

class ConvNeXtV2Block_3D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # 🦠 [核心升級] 將原本的 nn.Conv3d 替換為我們的手刻自適應形變卷積
        self.dwconv = ModulatedDeformableDWConv3d(dim=dim, kernel_size=7)
        self.norm = LayerNorm3d(dim, eps=1e-6, data_format="channels_last")
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN3d(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        input = x
        x = self.dwconv(x) # 現在這個會自動扭曲空間來抓取腫瘤邊界！
        
        x = x.permute(0, 2, 3, 4, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 4, 1, 2, 3)
        x = input + x
        return x

# ==========================================
# 🧠 CNN 上帝之腦：Encoder
# ==========================================

class ConvNeXtV2_3D_Encoder(nn.Module):
    def __init__(self, in_chans=1, depths=[3, 3, 9, 3], dims=[96, 192, 384, 768]):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        
        # [Stem] 負責 Patchify：將 64x64x64 降維到 16x16x16
        stem = nn.Sequential(
            nn.Conv3d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm3d(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)
        
        # [Downsampling] 其餘的下採樣層 (縮小 2 倍)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm3d(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv3d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        # [Stages] 堆疊 ConvNeXt V2 Block
        self.stages = nn.ModuleList()
        for i in range(4):
            stage = nn.Sequential(
                *[ConvNeXtV2Block_3D(dim=dims[i]) for _ in range(depths[i])]
            )
            self.stages.append(stage)

        self.norm = LayerNorm3d(dims[-1], eps=1e-6, data_format="channels_first")
        
        # 💡 [關鍵] SimMIM 專用的可學習 Mask Token
        # 初始化一個形狀為 [1, 96, 1, 1, 1] 的 Token
        self.mask_token = nn.Parameter(torch.zeros(1, dims[0], 1, 1, 1))

    def forward(self, x, mask=None, extract_features=True):
        """
        mask: 形狀為 [B, 16, 16, 16] 的布林矩陣 (1 代表該區域被挖空)
        """
        # 1. 通過 Stem 變成 Patch
        x = self.downsample_layers[0](x) # 輸出形狀: [B, 96, 16, 16, 16]
        
        # 💡 2. 啟動 Mask Token 替換機制 (僅在預訓練時觸發)
        if mask is not None:
            B, C, D, H, W = x.shape
            # 將 3D mask 擴展維度以匹配特徵圖 [B, 1, D, H, W]
            mask_bool = mask.unsqueeze(1).bool() 
            # 將 mask_token 擴展成與 x 同樣大小
            mask_tokens = self.mask_token.expand(B, -1, D, H, W)
            # 替換：如果 mask_bool 為 True，塞入 mask_token，否則保留真實特徵
            x = torch.where(mask_bool, mask_tokens, x)
        
        out_features = []
        # 3. 逐層萃取特徵
        for i in range(4):
            if i > 0:
                x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            out_features.append(x)
            
        x = self.norm(x)
        out_features[-1] = x
        
        # 分割任務需要所有階層的特徵，分類/預訓練只需要最深層
        return out_features if extract_features else x

# ==========================================
# 🎯 預訓練任務包裝：SimMIM + DAE
# ==========================================

class ConvNeXtV2_SimMIM_DAE(nn.Module):
    def __init__(self, img_size=(64, 64, 64), in_chans=1, embed_dim=96):
        super().__init__()
        # 1. 裝載大腦
        self.encoder = ConvNeXtV2_3D_Encoder(in_chans=in_chans, dims=[embed_dim, embed_dim*2, embed_dim*4, embed_dim*8])
        
        # 2. 輕量級 DAE 解碼器 (從最深層 768 維，一路放大回原始影像)
        final_dim = embed_dim * 8
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(final_dim, embed_dim * 4, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(embed_dim * 4, embed_dim * 2, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(embed_dim * 2, embed_dim, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(embed_dim, in_chans, kernel_size=4, stride=4)
        )

    def forward(self, x, mask):
        # 1. 帶有 Mask 的特徵萃取
        features = self.encoder(x, mask=mask, extract_features=True)
        # 2. 取出最深層特徵
        latent = features[-1]
        # 3. 重建 3D 影像
        x_rec = self.decoder(latent)
        return x_rec


# ==========================================
# 📊 分類任務包裝：CNN Classifier
# ==========================================
class ConvNeXtV2_Classifier(nn.Module):
    def __init__(self, in_chans=1, embed_dim=96, num_classes=1):
        super().__init__()
        # 1. 裝載大腦
        self.encoder = ConvNeXtV2_3D_Encoder(in_chans=in_chans, dims=[embed_dim, embed_dim*2, embed_dim*4, embed_dim*8])
        
        # 2. 全局池化層 (將 3D 空間特徵壓縮成單一向量)
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        
        # 3. 分類頭 (768 維 -> 1 維機率)
        self.head = nn.Linear(embed_dim * 8, num_classes)

    def forward(self, x):
        # 取得最深層特徵 [B, 768, D', H', W']
        feat = self.encoder(x, extract_features=False) 
        # 池化並壓平 [B, 768]
        pooled_out = self.avgpool(feat).flatten(1)
        # 輸出惡性機率 (Logits)
        logits = self.head(pooled_out)
        return logits

# ==========================================
# 🎯 [進化版] 雙目標預訓練：SimMIM + 特徵對齊 (EMA Teacher)
# ==========================================

class ConvNeXtV2_DualObjective_Pretrainer(nn.Module):
    def __init__(self, img_size=(64, 64, 64), in_chans=1, embed_dim=96):
        super().__init__()
        
        # 1. 👦 Student 大腦 (負責學習，看被挖洞的髒圖)
        self.student_encoder = ConvNeXtV2_3D_Encoder(in_chans=in_chans, dims=[embed_dim, embed_dim*2, embed_dim*4, embed_dim*8])
        
        # 2. 🧑‍🏫 Teacher 大腦 (負責提供標準答案，看完整的乾淨圖)
        self.teacher_encoder = ConvNeXtV2_3D_Encoder(in_chans=in_chans, dims=[embed_dim, embed_dim*2, embed_dim*4, embed_dim*8])
        
        # 💡 [系統安全鎖]：凍結 Teacher 的梯度，並確保初始權重與 Student 完全一致
        for param in self.teacher_encoder.parameters():
            param.requires_grad = False
        self.teacher_encoder.load_state_dict(self.student_encoder.state_dict())

        # 3. 像素畫家：輕量級 DAE 解碼器 (接在 Student 後面，負責畫圖)
        final_dim = embed_dim * 8
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(final_dim, embed_dim * 4, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(embed_dim * 4, embed_dim * 2, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(embed_dim * 2, embed_dim, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose3d(embed_dim, in_chans, kernel_size=4, stride=4)
        )

        # 4. 特徵預測頭 (Predictor)：將 Student 的特徵進行空間投影，去對齊 Teacher
        self.predictor = nn.Sequential(
            nn.Conv3d(final_dim, final_dim, kernel_size=3, padding=1),
            LayerNorm3d(final_dim, data_format="channels_first"),
            nn.GELU(),
            nn.Conv3d(final_dim, final_dim, kernel_size=1)
        )

    @torch.no_grad()
    def update_teacher(self, momentum=0.996):
        """
         EMA 更新邏輯：將 Student 的權重平滑轉移給 Teacher。
         這個函數會在主程式 (main_pretrain.py) 每做完一次 optimizer.step() 後被呼叫。
        """
        for param_student, param_teacher in zip(self.student_encoder.parameters(), self.teacher_encoder.parameters()):
            param_teacher.data = param_teacher.data * momentum + param_student.data * (1. - momentum)

    def forward(self, x_noisy, x_clean, mask):
        # ==========================================
        # 🎓 1. Student 視角 (解題)
        # ==========================================
        # Student 看到的是「被挖洞的髒圖」，抽出 768 維最深層特徵
        student_features = self.student_encoder(x_noisy, mask=mask, extract_features=True)
        student_latent = student_features[-1] 

        # 任務 A: 像素重建 (SimMIM + DAE)
        x_rec = self.decoder(student_latent)

        # 任務 B: 特徵預測 (將自己萃取出的殘缺特徵，推理成完整的特徵)
        student_pred_feat = self.predictor(student_latent)

        # ==========================================
        # 🧑‍🏫 2. Teacher 視角 (給標準答案)
        # ==========================================
        with torch.no_grad():
            # Teacher 看到的是「無挖洞的乾淨原圖」
            # 不傳入 mask，讓 Teacher 萃取最完美的全局解剖結構
            teacher_features = self.teacher_encoder(x_clean, mask=None, extract_features=True)
            # 使用 detach() 徹底阻斷反向傳播的可能
            teacher_latent = teacher_features[-1].detach() 

        # 回傳這三個元件，讓主程式的 Loss 函數去計算懲罰
        return x_rec, student_pred_feat, teacher_latent