import json
import subprocess
import argparse
import yaml

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ABUS 3D 終極級聯推論 (純測試)")
    parser.add_argument("--config", type=str, required=True, help="YAML 設定檔路徑")
    args = parser.parse_args()

    # 動態讀取 YAML 確保設定一致
    with open(args.config, "r") as f:
        yaml_config = yaml.safe_load(f)

    PLAN_NAME = yaml_config.get("k_fold_plan", "kfold_plan.json")
    
    print(f"🌟 啟動終極審查產線 | 當前掛載設定檔: {args.config}")
    
    # 讀取原本就切好的名單，確保測試集與訓練時一模一樣
    try:
        with open(PLAN_NAME, "r") as f:
            splits = json.load(f)
    except FileNotFoundError:
        print(f"❌ 找不到切分名單 {PLAN_NAME}，請先確認之前訓練是否有產生！")
        exit(1)

    K_FOLDS = len(splits)
    total_raw_dice = 0.0
    total_cascade_dice = 0.0

    for plan in splits:
        fold_num = plan['fold']
        print(f"🚀 ===================================================")
        print(f"🚀 ====== 啟動 Fold {fold_num}/{K_FOLDS} 推論與海關審查 ======")
        print(f"🚀 ===================================================")

        # 💡 [關鍵]：拔除 train_segmentation.py，直接呼叫 evaluate_model.py
        result = subprocess.check_output(["python", "evaluate_model.py", "--fold", str(fold_num), "--config", args.config], text=True)
        print(result)

        for line in result.split('\n'):
            if "FOLD_TEST_DICE:" in line:
                total_raw_dice += float(line.split(":")[1].strip())
            if "FOLD_CASCADE_DICE:" in line:
                total_cascade_dice += float(line.split(":")[1].strip())

    final_raw = total_raw_dice / K_FOLDS
    final_cascade = total_cascade_dice / K_FOLDS
    
    print(f"\n🏆 最終級聯結算 (Cascade Final Report)：")
    print(f"🏆 Global Mean Dice (Raw - 醫生原始刀法): {final_raw:.4f}")
    print(f"🏆 Global Mean Dice (Cascade - 海關過濾後): {final_cascade:.4f}")