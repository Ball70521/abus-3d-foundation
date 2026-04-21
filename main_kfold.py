import os
import json
import numpy as np
import subprocess
import argparse # 💡 新增：用來接收終端機指令

# 你的資料夾路徑
IMG_DIR = "../ABUSdata/datasets/finetune_fix/train_images"
K_FOLDS = 5

if __name__ == "__main__":
    # ==========================================
    # 💡 [新增] 讓總指揮官接收 YAML 設定檔
    # ==========================================
    parser = argparse.ArgumentParser(description="ABUS 3D K-Fold 自動化產線")
    parser.add_argument("--config", type=str, required=True, help="YAML 設定檔路徑 (例如: configs/finetune/swin_mae_edge.yaml)")
    args = parser.parse_args()

    print(f"🌟 啟動 K-Fold 總指揮官 | 當前掛載設定檔: {args.config}")
    
    print("🔍 正在掃描資料集並建立 K-Fold 分配名單...")
    # 抓取所有圖檔名 (過濾掉隱藏檔)
    all_files = sorted([f for f in os.listdir(IMG_DIR) if not f.startswith('.')])
    
    np.random.seed(42) # 鎖定隨機種子，確保每次實驗切分一致
    np.random.shuffle(all_files)

    # 切成 K 份
    folds_data = np.array_split(all_files, K_FOLDS)
    splits = []

    for i in range(K_FOLDS):
        test_idx = i
        val_idx = (i + 1) % K_FOLDS
        train_indices = [j for j in range(K_FOLDS) if j != test_idx and j != val_idx]

        splits.append({
            "fold": i + 1,
            "train": [f for idx in train_indices for f in folds_data[idx].tolist()],
            "val": folds_data[val_idx].tolist(),
            "test": folds_data[test_idx].tolist()
        })

    # 把切分名單存成 JSON，讓 train 和 evaluate 程式去讀取
    with open("kfold_plan.json", "w") as f:
        json.dump(splits, f, indent=4)
    print("✅ kfold_plan.json 已建立完成！\n")

    total_global_dice = 0.0

    for plan in splits:
        fold_num = plan['fold']
        print(f"🚀 ===================================================")
        print(f"🚀 ====== 啟動 Fold {fold_num}/{K_FOLDS} (Train: {len(plan['train'])}, Val: {len(plan['val'])}, Test: {len(plan['test'])}) ======")
        print(f"🚀 ===================================================")

        # 1. 呼叫訓練程式 (💡 新增傳遞 --config 參數)
        print(f"\n⏳ [Fold {fold_num}] 正在進行模型訓練...")
        subprocess.run(["python", "train_segmentation.py", "--fold", str(fold_num), "--config", args.config], check=True)

        # 2. 呼叫測試程式 (💡 新增傳遞 --config 參數)
        print(f"\n⏳ [Fold {fold_num}] 訓練完成，正在進行 Test Set 期末考...")
        result = subprocess.check_output(["python", "evaluate_model.py", "--fold", str(fold_num), "--config", args.config], text=True)
        
        # 直接把測試程式的輸出印在畫面上
        print(result)

        # 從測試程式的輸出中擷取這一個 Fold 的分數
        for line in result.split('\n'):
            if "FOLD_TEST_DICE:" in line:
                score = float(line.split(":")[1].strip())
                total_global_dice += score

    # 3. 最終結算
    final_score = total_global_dice / K_FOLDS
    print(f"\n🏆 ===================================================")
    print(f"🏆 5-Fold 實驗完全結束！ Global Mean Dice: {final_score:.4f}")
    print(f"🏆 ===================================================")