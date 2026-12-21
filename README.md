# 🧠 急性中風精簡機器學習預後模型 (Parsimonious ML Prognostic Model for Acute Stroke)

## 📖 專案簡介 (Overview)
本專案基於真實醫療數據，旨在開發一套「兼具高預測效能與臨床實務可行性」的急性中風預後評估模型。針對病患出院時的**改良式雷氏量表 (mRS)** 進行二元分類預測 (mRS 0-2 良好 vs. 3-6 不良)。

透過多階段特徵精簡流程與解釋性 AI (XAI) 技術，本專案成功打破「特徵越多越好」的迷思，僅需 **11~17 項常規臨床特徵**，即可達成 AUC 0.83~0.85 的高準確度，協助醫療團隊於住院早期即時掌握病患預後風險，並規劃最佳化的照護資源。

🔗 **資料來源延伸**：本模型的訓練數據，萃取自本人開發之臨床資料庫系統。請參考：[🏥 急性中風臨床資料庫與品質監測系統](https://github.com/muentsai/Clinical-Stroke-Database-System)

---

## ✨ 核心亮點 (Key Highlights)

* **極端特徵精簡 (Parsimonious Modeling):** 克服臨床數據的「資訊飽和」，從 295 項變數中，透過幾何手肘法與前向逐步選取策略，精粹出最小充分預測特徵集。
* **進階演算法優化 (Advanced GBDT & Optuna):** 系統性比較 XGBoost、LightGBM 與 CatBoost，並結合 Optuna 進行自動化超參數尋優 (Hyperparameter Tuning)。
* **可解釋性 AI (Explainable AI, XAI):** 運用排列重要度 (Permutation Importance) 與 Leave-One-Group-Out (LOGO) 消融分析，量化各臨床面向對預測的貢獻。
* **反事實模擬 (Counterfactual Simulation):** 將模型轉化為決策輔助工具，模擬「單一特徵擾動」與「多重內科照護組合」對高風險病患預後翻轉的潛在效益 (What-if Analysis)。

---

## 📊 模型效能與技術展示 (Technical Showcase)

### 1. 最小充分預測特徵集界定 (Feature Selection)
<img width="895" height="395" alt="image" src="https://github.com/user-attachments/assets/1d7f163c-16ae-45ba-98f2-13ea91344094" />

> **學習曲線與特徵截斷點**
> 導入前向逐步選取 (Forward Stepwise Selection) 策略。結果顯示，模型在納入 11 個 (早期) 與 17 個 (全期) 特徵後，AUC 已達效能高原期，後續加入變數邊際效益遞減。

### 2. 特徵精簡後的效能維持 (Model Performance)
<img width="903" height="467" alt="image" src="https://github.com/user-attachments/assets/00edd933-402a-4a6e-9386-2e25648e0f22" />

> **精簡模型 vs 完整模型**
> 大幅刪減近 90% 的特徵維度後，精簡模型 (Parsimonious Model) 在獨立測試集上的 AUC (0.83~0.85) 依然維持極佳水準，甚至略優於完整特徵模型，成功排除冗餘與雜訊。

### 3. 反事實模擬與臨床決策支援 (Counterfactual Simulation)
<img width="915" height="615" alt="image" src="https://github.com/user-attachments/assets/862d980c-e6b7-4ae2-aa80-4206af39ce10" />

> **最佳化內科照護組合效益分析**
> 透過反事實模擬發現，低風險個案對單一不利擾動極為敏感；而高風險個案則需仰賴「多面向照護組合」(如同步控制血糖、體溫與發炎指標) 方能產生顯著的預後翻轉效果，具象化了早期介入的重要性。

---

## 📂 專案架構 (Project Structure)
本專案程式碼具備高度模組化與可擴充性，支援中斷接續訓練與批次派送。

* `docs/Core_Data_Dictionary.csv`：**核心資料字典** (含 17 項精選特徵之臨床定義與型態編碼)。
* `data/sample_data.csv`：**合成測試資料** (依據字典定義生成之去識別化模擬數據)。
* `src/main_pipeline.py`：**主訓練管線** (包含 Sklearn / Optuna 智能接續訓練、Cross-validation 與 XAI 視覺化產出)。
* `src/batch_runner.py`：**自動化批次執行器** (使用 `subprocess` 自動派發多重模型的 Optuna 尋優任務)。

## 🛠️ 技術堆疊 (Tech Stack)
* **Machine Learning:** `scikit-learn`, `xgboost`, `lightgbm`, `catboost`
* **Hyperparameter Optimization:** `optuna`
* **Data Processing & Visualization:** `pandas`, `numpy`, `matplotlib`
* **MLOps / Scripting:** `subprocess`, `joblib`
