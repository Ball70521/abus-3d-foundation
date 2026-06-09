import os
import json
import numpy as np
import subprocess
import argparse
import re

IMG_DIR = "../ABUSdata/datasets/finetune_fix/train_images"
K_FOLDS = 5

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ABUS 3D K-Fold 自動化產線")
    parser.add_argument("--config", type=str, required=True, help="YAML 設定檔路徑")
    # 💡 增加 skip-train 參數，這樣我們測舊模型時就不用重新訓練！
    parser.add_argument("--skip-train", action="store_true", help="跳過訓練，直接執行 Test 評估")
    args = parser.parse_args()

    print(f"🌟 啟動 K-Fold 總指揮官 | 當前掛載設定檔: {args.config}")
    
    if not os.path.exists("kfold_plan.json"):
        print("🔍 正在建立 K-Fold 分配名單...")
        all_files = sorted([f for f in os.listdir(IMG_DIR) if not f.startswith('.')])
        np.random.seed(42)
        np.random.shuffle(all_files)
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
        with open("kfold_plan.json", "w") as f:
            json.dump(splits, f, indent=4)

    with open("kfold_plan.json", "r") as f: splits = json.load(f)

    # 紀錄各 Fold 指標
    metrics_history = {"raw": [], "cascade": []}

    for plan in splits:
        fold_num = plan['fold']
        print(f"\n🚀 ====== 啟動 Fold {fold_num}/{K_FOLDS} ======")

        if not args.skip_train:
            print(f"⏳ [Fold {fold_num}] 正在進行模型訓練...")
            subprocess.run(["python", "train_segmentation.py", "--fold", str(fold_num), "--config", args.config], check=True)

        print(f"⏳ [Fold {fold_num}] 正在進行 Test Set 期末考...")
        result = subprocess.check_output(["python", "evaluate_model.py", "--fold", str(fold_num), "--config", args.config], text=True)
        print(result)

        # 擷取指標字串
        for line in result.split('\n'):
            if line.startswith("FOLD_METRICS_RAW:"):
                # 解析 Dice=0.3016, Sens=0.4011, ...
                vals = [float(x.split('=')[1]) for x in line.split(':')[1].split(',')]
                metrics_history["raw"].append(vals)
            elif line.startswith("FOLD_METRICS_CASCADE:"):
                vals = [float(x.split('=')[1]) for x in line.split(':')[1].split(',')]
                metrics_history["cascade"].append(vals)

    # 計算 Global 平均
    avg_raw = np.mean(metrics_history["raw"], axis=0)
    avg_cas = np.mean(metrics_history["cascade"], axis=0)

    print(f"\n🏆 ============================================")
    print(f"🏆 {args.config} 最終五折結算報表：")
    print(f"🏆 ============================================")
    print(f"【 基礎分割大腦 (Raw) 】")
    print(f"   Dice Score  : {avg_raw[0]:.4f}")
    print(f"   Sensitivity : {avg_raw[1]:.4f} (抓出腫瘤的能力)")
    print(f"   Precision   : {avg_raw[2]:.4f} (拒絕雜訊的能力)")
    print(f"   HD95 邊界距 : {avg_raw[3]:.4f} (越低越好)")
    print(f"----------------------------------------------")
    print(f"【 經過分類海關 (Cascade) 】")
    print(f"   Dice Score  : {avg_cas[0]:.4f}")
    print(f"   Sensitivity : {avg_cas[1]:.4f}")
    print(f"   Precision   : {avg_cas[2]:.4f}")
    print(f"   HD95 邊界距 : {avg_cas[3]:.4f}")
    print(f"🏆 ============================================")