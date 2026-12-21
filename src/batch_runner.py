import subprocess
import os
import time

# ================= 專案路徑設定 =================
# 自動取得當前腳本的絕對路徑，確保在哪台電腦跑都不會報錯
current_dir = os.path.dirname(os.path.abspath(__file__))
worker_script_path = os.path.join(current_dir, "main_pipeline.py")

print(f"Worker 執行路徑: {worker_script_path}")

# 指向 GitHub 專案內的示範用假資料 (相對路徑)
demo_data_path = os.path.join(current_dir, "../data/sample_data.csv")
demo_files = [demo_data_path]

# ================= 任務清單生成 =================
TASKS = []

# 針對示範檔案，連續跑 20, 30, 50 次 Optuna 迭代來比較效果
for f in demo_files: 
    for trials in [20, 30, 50]:
        TASKS.append(("LGBM", f, trials))  # 以 LightGBM 為例
        TASKS.append(("XGB", f, trials))   # 以 XGBoost 為例

# ================= 執行設定 =================
N_CORES = 4    # 展示用，設定 4 核心即可
MODE = "full"  # 'full' 包含 XAI 分析

def main():
    total = len(TASKS)
    print(f"=== 自動化實驗排程開始 ===")
    print(f"總共 {total} 個任務待執行...\n")

    # 產生一個專屬的 RUN_ID (時間戳記)，讓連貫任務共用 Optuna DB
    RUN_ID = str(int(time.time()))
    print(f"🌟 本次批次任務共用 RUN_ID: {RUN_ID}\n")

    for i, (model_code, csv_path, trials) in enumerate(TASKS):
        print(f"-"*50)
        print(f"正在執行第 {i+1}/{total} 個任務")
        print(f"模型代號: {model_code} | Optuna 迭代: {trials}次 | 檔案: {os.path.basename(csv_path)}")
        print(f"-"*50)

        # 組合 CMD 指令
        cmd = [
            "python", worker_script_path,
            "--model", model_code,
            "--csv", csv_path,
            "--cores", str(N_CORES),
            "--mode", MODE,
            "--trials", str(trials),
            "--run_id", RUN_ID
        ]

        start_time = time.time()
        try:
            result = subprocess.run(cmd, capture_output=False, text=True)
            if result.returncode == 0:
                print(f"✅ 任務成功")
            else:
                print(f"❌ 任務失敗 (Code: {result.returncode})")
        except Exception as e:
            print(f"❌ 呼叫錯誤: {e}")

        print(f"耗時: {time.time() - start_time:.1f} 秒\n")
        time.sleep(3) 

    print("=== 所有排程執行完畢 ===")

if __name__ == "__main__":
    main()


