# -*- coding: utf-8 -*-
from __future__ import annotations

"""
【Sklearn / Optuna 智能接續訓練版 (Smart Checkpointing)】
1. 支援接收 --run_id 共用 Optuna DB 進行接續尋優。
2. Optuna 自動計算已完成次數，僅執行「剩餘所需次數」。
3. 輸出結果與模型資料夾自動帶有 _T{次數} 後綴，保留所有版本的最佳結果。
4. mode="full_no_xai" 跳過 Permutation Importance 節省時間。
"""

import os
import os.path as _op
import json
import time
import glob
import gc
import re
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import optuna
from optuna.samplers import TPESampler
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

from scipy.stats import randint, uniform
from joblib import Parallel, delayed
import joblib

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix,average_precision_score, precision_recall_curve
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier    
from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, KFold


# ======== 顯示與字型設定 ========
pd.set_option('display.max_colwidth', None)
pd.set_option('display.max_columns', None)
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'Noto Sans CJK TC']
plt.rcParams['axes.unicode_minus'] = False

# ================== 全域參數 ==================
TARGET_RAW_MRS_COL = 'Target_mRS'
TARGET_BIN_COL = 'mRS_binary'
YEAR_COL = 'case_year'
ID_COL = 'Patient_ID'
DROP_ID_FEATURE = True

START_YEAR = 2010
END_YEAR = 2022
RANDOM_STATE = 42
ESTIMATOR_CLS = None  

# ========第一區：全域參數與超參數抽樣工廠 ========
def set_global_model_class(model_code: str):
    global ESTIMATOR_CLS
    prefix = model_code.split("_")[0].upper() if "_" in model_code else model_code.upper()

    mapping = {
        "DT": DecisionTreeClassifier, "RF": RandomForestClassifier, "SVM": SVC,
        "LR": LogisticRegression, "KNN": KNeighborsClassifier, "GBT": GradientBoostingClassifier,
        "ADA": AdaBoostClassifier, "XGB": XGBClassifier, "LGBM": LGBMClassifier, "CB": CatBoostClassifier
    }
    ESTIMATOR_CLS = mapping.get(prefix, DecisionTreeClassifier)

def suggest_params(trial: optuna.Trial, model_code: str) -> Dict[str, Any]:
    prefix = model_code.split("_")[0].upper() if "_" in model_code else model_code.upper()
    p = {}  
    
    if prefix == "DT":
        p["criterion"] = trial.suggest_categorical("criterion", ["gini", "entropy"])
        p["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 10, 100)
        leaf = p["min_samples_leaf"]
        p["min_samples_split"] = trial.suggest_int("min_samples_split", leaf * 2, leaf * 3)
        p["max_depth"] = trial.suggest_int("max_depth", 3, 15)
        p["ccp_alpha"] = round(trial.suggest_float("ccp_alpha", 0.0, 0.02), 4)

    elif prefix == "RF":
        p["criterion"] = trial.suggest_categorical("criterion", ["gini", "entropy"])
        p["n_estimators"] = trial.suggest_int("n_estimators", 100, 500, step=50)
        p["max_depth"] = trial.suggest_int("max_depth", 5, 30)
        leaf = trial.suggest_int("min_samples_leaf", 1, 15)        
        p["min_samples_leaf"] = leaf
        p["min_samples_split"] = trial.suggest_int("min_samples_split", max(2, leaf * 2), leaf * 3 + 5)
        p["max_features"] = trial.suggest_float("max_features", 0.1, 0.4)
        p["ccp_alpha"] = trial.suggest_float("ccp_alpha", 1e-5, 1e-2, log=True)
        p["max_samples"] = trial.suggest_float("max_samples", 0.6, 0.9)
        p["bootstrap"] = True  
        p["n_jobs"] = 1 
        p["random_state"] = 42

    elif prefix == "GBT":
        p["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        p["n_estimators"] = trial.suggest_int("n_estimators", 100, 800, step=50)
        p["max_depth"] = trial.suggest_int("max_depth", 3, 7)
        leaf = trial.suggest_int("min_samples_leaf", 5, 30)
        p["min_samples_leaf"] = leaf
        p["min_samples_split"] = trial.suggest_int("min_samples_split", max(2, leaf * 2), leaf * 3 + 5)
        p["subsample"] = trial.suggest_float("subsample", 0.6, 0.9)
        p["max_features"] = trial.suggest_float("max_features", 0.2, 0.6)
        p["random_state"] = 42

    elif prefix == "ADA":
        base_max_depth = trial.suggest_int("base_max_depth", 1, 4)
        base_min_samples_leaf = trial.suggest_int("base_min_samples_leaf", 10, 50)
        base_min_samples_split = trial.suggest_int("base_min_samples_split", max(2, base_min_samples_leaf * 2), base_min_samples_leaf * 3 + 5)
        base_estimator = DecisionTreeClassifier(
            max_depth=base_max_depth, min_samples_leaf=base_min_samples_leaf,
            min_samples_split=base_min_samples_split, criterion=trial.suggest_categorical("base_criterion", ["gini", "entropy"]),
            random_state=42
        )
        p["estimator"] = base_estimator
        p["n_estimators"] = trial.suggest_int("n_estimators", 50, 400, step=50)
        p["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 1.0, log=True)
        p["random_state"] = 42

    elif prefix == "LR":    
        p["penalty"] = trial.suggest_categorical("penalty", ["l1", "l2", "elasticnet"])
        p["C"] = trial.suggest_float("C", 1e-4, 100, log=True)
        p["solver"] = "saga"
        p["l1_ratio"] = trial.suggest_float("l1_ratio", 0.0, 1.0) if p["penalty"] == "elasticnet" else None
        p["max_iter"] = trial.suggest_categorical("max_iter", [1000, 3000, 5000])
        p["random_state"] = 42

    elif prefix == "SVM":
        p["C"] = trial.suggest_float("C", 1e-3, 100, log=True)
        p["kernel"] = trial.suggest_categorical("kernel", ["linear", "rbf", "poly"])
        if p["kernel"] in ["rbf", "poly"]: p["gamma"] = trial.suggest_float("gamma", 1e-4, 1.0, log=True)
        if p["kernel"] == "poly": p["degree"] = trial.suggest_int("degree", 2, 5)
        p["probability"] = True
        p["random_state"] = 42

    elif prefix == "KNN":
        p["n_neighbors"] = trial.suggest_int("n_neighbors", 1, 100)
        p["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])
        p["p"] = trial.suggest_int("p", 1, 2)
        p["algorithm"] = "auto"
        p["leaf_size"] = trial.suggest_int("leaf_size", 20, 50)

    elif prefix == "XGB":
        p["max_depth"]= trial.suggest_int("max_depth", 3, 7)
        p["min_child_weight"]= trial.suggest_int("min_child_weight", 5, 20)
        p["colsample_bytree"]= trial.suggest_float("colsample_bytree", 0.3, 0.8)
        p["subsample"]= trial.suggest_float("subsample", 0.6, 0.9)
        p["learning_rate"]= trial.suggest_float("learning_rate", 0.01, 0.1, log=True)
        p["n_estimators"]= 1000 
        p["gamma"]= trial.suggest_float("gamma", 1e-8, 1.0, log=True) 
        p["reg_alpha"]= trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True) 
        p["reg_lambda"]= trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True) 
        p["n_jobs"] = 1
        p["random_state"] = 42
        p["eval_metric"] = "logloss"

    elif prefix == "LGBM":
        p["num_leaves"]= trial.suggest_int("num_leaves", 15, 45)
        p["max_depth"]= trial.suggest_int("max_depth", 3, 8)
        p["min_child_samples"]= trial.suggest_int("min_child_samples", 30, 100)
        p["colsample_bytree"]= trial.suggest_float("colsample_bytree", 0.4, 0.8)
        p["subsample"]= trial.suggest_float("subsample", 0.6, 0.9)
        p["min_split_gain"]= trial.suggest_float("min_split_gain", 1e-8, 1.0, log=True) 
        p["reg_alpha"]= trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True)
        p["reg_lambda"]= trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True)
        p["learning_rate"]= trial.suggest_float("learning_rate", 0.01, 0.05, log=True)
        p["n_estimators"]= 1000
        p["random_state"]= 42
        p["verbose"] = -1

    elif prefix == "CB":
        p["iterations"] = 1000 
        p["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.1, log=True)
        p["depth"] = trial.suggest_int("depth", 4, 10)
        p["l2_leaf_reg"] = trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True)
        p["random_strength"] = trial.suggest_float("random_strength", 1.0, 10.0, log=True)
        p["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 1.0)
        p["border_count"] = trial.suggest_int("border_count", 32, 255)
        p["random_state"] = 42
        p["verbose"] = False
        p["allow_writing_files"] = False 
        p["thread_count"] = -1
        #以下這個是0522試加的
        p["auto_class_weights"]='Balanced'
        # 👇 加上這行，讓模型訓練時以 AUC 為最高指導原則
        p["eval_metric"] = 'AUC'
    return p

# ======== 第二區：數據處理與單一切片工具 ========
def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path

def _sanitize_stem(stem: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._- " else "_" for ch in stem)[:120]

def get_available_years_in_range(df: pd.DataFrame, year_col: str, start_year: int, end_year: int) -> List[int]:
    years = pd.to_numeric(df[year_col], errors='coerce').dropna().astype(int)
    years = years[(years >= start_year) & (years <= end_year)]
    return sorted(years.unique().tolist())

def get_target_slice(years: List[int], mode: str) -> Tuple[Tuple[int, int], int, str]:
    if len(years) < 3:
        raise ValueError(f"資料年份不足三年，無法切分。目前年份: {years}")
    
    if mode == "test":
        train_start, train_end = years[0], years[1]
        test_year = years[2]
        label = f"{train_start}-{train_end}_Test{test_year}"
        return ((train_start, train_end), test_year, label)
    elif mode in ["full", "full_no_xai"]:  
        train_start = years[0]
        test_year = END_YEAR
        train_end = test_year - 1
        if test_year not in years:
            test_year = years[-1]
            train_end = years[-2]
        label = f"{train_start}-{train_end}_Test{test_year}"
        return ((train_start, train_end), test_year, label)
    else:
        raise ValueError(f"未知的 mode: {mode}")

def to_binary_mrs(x) -> int: return 0 if x in [0, 1, 2] else 1

def make_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    drop_cols = [c for c in [TARGET_RAW_MRS_COL, TARGET_BIN_COL, YEAR_COL, ID_COL] if c in df.columns]
    return df.drop(columns=drop_cols), df[TARGET_BIN_COL]

def _add_suffix_to_path(path: str, suffix: Optional[str] = None) -> str:
    if not suffix: return path
    base, ext = os.path.splitext(path)
    return f"{base}{suffix}{ext}"

def _get_model_abbr() -> str:
    cls_name = getattr(ESTIMATOR_CLS, "__name__", str(ESTIMATOR_CLS))
    mapping = {
        "RandomForestClassifier": "RF", "DecisionTreeClassifier": "DT",
        "GradientBoostingClassifier": "GBT", "AdaBoostClassifier": "ADA",
        "SVC": "SVM", "KNeighborsClassifier": "KNN", "LogisticRegression": "LR",
        "XGBClassifier": "XGB", "LGBMClassifier": "LGBM", "CatBoostClassifier":"CB"
    }
    return mapping.get(cls_name, cls_name.upper()[:6])

def _needs_scaler(cls): return cls in (SVC, LogisticRegression, KNeighborsClassifier)

# ========第三區：模型構建與評估核心 ========
def _build_estimator(params: dict): 
    cls = ESTIMATOR_CLS; name = getattr(cls, "__name__", str(cls))
    p = dict(params) if params else {}
    if name == "RandomForestClassifier": p['n_jobs'] = 1
    elif name == "GradientBoostingClassifier": p.pop('n_jobs', None)

    if cls is SVC and "probability" not in p:
        p["probability"] = True
        p.setdefault("random_state", RANDOM_STATE)

    elif name == "AdaBoostClassifier":
        est_params = {k.split("__", 1)[1]: v for k, v in list(p.items()) if k.startswith("estimator__")}
        for k in list(p.keys()):
            if k.startswith("estimator__"): p.pop(k)
        base = DecisionTreeClassifier(random_state=RANDOM_STATE, **est_params) if est_params else DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
        if "estimator" not in p and "base_estimator" not in p:
            try: return AdaBoostClassifier(estimator=base, **p)
            except TypeError: return AdaBoostClassifier(base_estimator=base, **p)
        return AdaBoostClassifier(**p)

    if _needs_scaler(cls):
        prefixed = {}
        for k, v in p.items():
            if k.startswith("clf__") or k.startswith("scaler__"): prefixed[k] = v
            else: prefixed["clf__" + k] = v
        pipe = Pipeline([("scaler", StandardScaler(with_mean=False)), ("clf", cls())])
        pipe.set_params(**prefixed)
        return pipe

    return cls(**p)

def _get_score_vector(model, X):
    if hasattr(model, "predict_proba"):
        s = model.predict_proba(X)
        if isinstance(s, np.ndarray) and s.ndim == 2 and s.shape[1] >= 2: return s[:, 1]
    if hasattr(model, "decision_function"): return np.asarray(model.decision_function(X)).ravel()
    return model.predict(X)

def _classify_from_scores(model, score):
    if hasattr(model, "predict_proba"): return (np.asarray(score).ravel() >= 0.5).astype(int)
    if hasattr(model, "decision_function"): return (np.asarray(score).ravel() >= 0.0).astype(int)
    return np.asarray(score).ravel().astype(int)
# 🌟 包含 TP/TN/FP/FN/Specificity 的終極打包版
def compute_metrics(y_true, y_pred, y_proba):
    y_true, y_pred, y_proba = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel(), np.asarray(y_proba).ravel()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)
    }
    try: metrics["auc"] = float(roc_auc_score(y_true, y_proba))
    except: metrics["auc"] = float('nan')
    try: metrics["pr_auc"] = float(average_precision_score(y_true, y_proba))
    except: metrics["pr_auc"] = float('nan')
    return metrics


def evaluate_param_on_slice(df: pd.DataFrame, train_years: tuple[int,int], test_year: int, params: dict, n_splits: int = 5):
    train_mask = (df[YEAR_COL] >= train_years[0]) & (df[YEAR_COL] <= train_years[1])
    test_mask = (df[YEAR_COL] == test_year)
    train_df = df.loc[train_mask].copy(); test_df = df.loc[test_mask].copy()

    if train_df.empty or test_df.empty:
        return {'fold_metrics': [], 'fold_avg': {'accuracy': np.nan,'precision': np.nan,'recall': np.nan,'f1': np.nan,'auc': np.nan}}

    X_tr, y_tr = make_xy(train_df); X_te, y_te = make_xy(test_df)
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics = []
    
    for train_idx, val_idx in kf.split(X_tr, y_tr):
        X_fold_tr, X_fold_val = X_tr.iloc[train_idx], X_tr.iloc[val_idx]
        y_fold_tr, y_fold_val = y_tr.iloc[train_idx], y_tr.iloc[val_idx]
        model = _build_estimator(params)
        model.fit(X_fold_tr.values, y_fold_tr.values)
        raw_score = _get_score_vector(model, X_fold_val.values)
        pred = _classify_from_scores(model, raw_score)
        fold_metrics.append(compute_metrics(y_fold_val.values, pred, raw_score))
        del model, X_fold_tr, X_fold_val, y_fold_tr, y_fold_val; gc.collect()

    avg_metrics = {}
    for key in ['accuracy','precision','recall','f1','auc','pr-auc']:
        vals = [f.get(key) for f in fold_metrics if f.get(key) is not None and not pd.isna(f.get(key))]
        cleaned = [float(np.asarray(v).mean()) if np.asarray(v).ndim > 0 else float(v) for v in vals if np.asarray(v).size > 0]
        avg_metrics[key] = float(np.mean(cleaned)) if cleaned else np.nan

    model_final = _build_estimator(params)
    model_final.fit(X_tr.values, y_tr.values)
    test_score = _get_score_vector(model_final, X_te.values)
    y_pred_test = _classify_from_scores(model_final, test_score)
    test_metrics = compute_metrics(y_te.values, y_pred_test, test_score)
    del model_final, X_tr, X_te; gc.collect()

    return {
        'fold_metrics': fold_metrics, 'fold_avg': avg_metrics, 'test_metrics': test_metrics,
        'y_te': y_te.values.tolist(), 'y_pred': y_pred_test.tolist(), 'y_proba': test_score.tolist()
    }

# ======== 第四區：Optuna 評估核心 (支援接續訓練) ========
def objective(trial: optuna.Trial, df: pd.DataFrame, target_slice: tuple, n_splits: int, model_code: str) -> float:
    p = suggest_params(trial, model_code)
    train_years, test_year, lab = target_slice
    try:
        res = evaluate_param_on_slice(df, train_years, test_year, p, n_splits=n_splits)
        auc = res.get('fold_avg', {}).get('auc', 0.5) 
    except Exception as e:
        auc = 0.5 
        res = {'fold_metrics': [], 'fold_avg': {'auc': 0.5}}

    trial.set_user_attr("metrics", {lab: res})
    trial.set_user_attr("auc", auc)

    safe_p = p.copy()
    if "estimator" in safe_p: safe_p["estimator"] = str(safe_p["estimator"]) 
    trial.set_user_attr("params_dict", safe_p) 
    if np.isnan(auc): raise optuna.TrialPruned()
    return auc

def run_optuna_tuning(df, target_slice, model_code, n_splits, n_jobs, outdir, target_trials):
    db_path = os.path.join(outdir, f"optuna_study_{model_code}.db")
    storage_url = f"sqlite:///{db_path}"
    sampler = TPESampler(seed=RANDOM_STATE)
    study_name = f"study_{model_code}"
    
    # 載入現有 Study (若存在)
    study = optuna.create_study(
        study_name=study_name, storage=storage_url, direction="maximize",
        load_if_exists=True, sampler=sampler, pruner=optuna.pruners.NopPruner()
    )
    
    # 計算還差幾次
    completed_trials = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    trials_to_run = max(0, target_trials - completed_trials)
    
    print(f"--- Optuna DB 狀態檢查 ---")
    print(f"目標次數: {target_trials} | 已完成: {completed_trials} | 本次需執行: {trials_to_run}")
    
    if trials_to_run > 0:
        study.optimize(
            lambda trial: objective(trial, df, target_slice, n_splits, model_code),
            n_trials=trials_to_run, n_jobs=n_jobs, gc_after_trial=True
        )
    else:
        print("💡 已達到或超過目標次數，跳過優化階段，直接抓取最佳參數！")

    all_completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(all_completed) > 0:
        best_trial = study.best_trial
        best_params = best_trial.user_attrs.get("params_dict", best_trial.params)
        print(f"--- [OK] 目前最佳 AUC: {best_trial.value:.4f} ---")
    else:
        best_params = {}
    
    metrics_list = [t.user_attrs.get("metrics", {}) for t in all_completed]
    params_list = [t.user_attrs.get("params_dict", t.params) for t in all_completed]
    aucs = [t.user_attrs.get("auc", np.nan) for t in all_completed]
        
    return aucs, metrics_list, params_list, best_params

# ======== 第五、六區：視覺化繪圖與 XAI (省略重複工具內容以保持精簡) ========
def plot_roc_auc(y_true, y_score, out_path, title="ROC Curve"):  
    try:        
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(y_true, y_score)
        plt.figure(figsize=(6,6))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {auc(fpr, tpr):.3f})')
        plt.plot([0,1], [0,1], color='gray', lw=1, linestyle='--')
        plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05]); plt.title(title); plt.legend(loc="lower right")
        plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()
    except: plt.close()

def plot_pr_curve(y_true, y_proba, save_path: str, title: str = "PR Curve"):
    try:
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {average_precision_score(y_true, y_proba):.4f})')
        plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05]); plt.title(title); plt.legend(loc="upper right")
        plt.savefig(save_path, bbox_inches='tight', dpi=300); plt.close()
    except: plt.close()


# ======= 第六區：模型解釋性 (XAI) =======
def calculate_sklearn_permutation_importance(model, X_test_np, y_test_np, feature_names, n_repeats=10, random_state=42, scoring="roc_auc"):
    from sklearn.inspection import permutation_importance
    result = permutation_importance(model, X_test_np, y_test_np, n_repeats=n_repeats, random_state=random_state, scoring=scoring)
    df = pd.DataFrame({
        "feature": feature_names, 
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
        "importance_raw": [list(row) for row in result.importances]
    })
    df["mean_abs_importance"] = df["importance_mean"].abs()
    df["adjusted_importance"] = df["importance_mean"].clip(lower=0)
    total_safe = df["adjusted_importance"].sum() if df["adjusted_importance"].sum() > 0 else 1e-12
    df["normalized_importance"] = df["adjusted_importance"] / total_safe
    df = df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["importance_cumsum_pct"] = df["normalized_importance"].cumsum()
    return df

def smart_feature_selection(df, min_cov=0.50, target_cov=0.90):
    if df.empty or "normalized_importance" not in df.columns: return 0, "Error"
    y = df["normalized_importance"].values
    if len(y) <= 2: return len(y), "All"
    x = np.arange(len(y))
    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())
    elbow_idx = np.argmax(np.abs(np.cross(np.vstack((x_norm, y_norm)).T[-1] - np.vstack((x_norm, y_norm)).T[0], 
                                          np.vstack((x_norm, y_norm)).T - np.vstack((x_norm, y_norm)).T[0]))) + 1
    current_coverage = df.iloc[:elbow_idx]["normalized_importance"].sum()
    if current_coverage >= min_cov: return elbow_idx, f"Elbow (Cov={current_coverage:.1%})"
    else: return np.searchsorted(df["normalized_importance"].cumsum().values, target_cov) + 1, f"Cumulative (Target={target_cov:.0%})"


def plot_selected_features(df_selected, out_path, base_name, method_name):
    import matplotlib.pyplot as plt
    import os
    if df_selected is None or len(df_selected) == 0: return

    try:
        df_plot = df_selected.iloc[::-1].copy()
        num_features = len(df_plot)
        dynamic_height = min(20, max(5, num_features * 0.35))

        plt.clf()
        fig, ax = plt.subplots(figsize=(10, dynamic_height))
        x_err = df_plot["importance_std"] if "importance_std" in df_plot.columns else None
        
        ax.barh(df_plot["feature"], df_plot["importance_mean"],
                xerr=x_err,
                color='skyblue', edgecolor='navy', alpha=0.7, capsize=4)

        ax.set_xlabel("Permutation Importance (Mean)")
        clean_method = method_name.split('(')[0] if '(' in method_name else method_name
        ax.set_title(f"Selected Features: {base_name}\nMethod: {clean_method} (Top {num_features})", fontsize=12, pad=15)
        ax.grid(axis='x', linestyle='--', alpha=0.5)

        plt.tight_layout()
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
        plt.close(fig) 
    except Exception as e:
        try:
            plt.savefig(out_path, dpi=100)
            plt.close()
        except: pass

class FeatureImportanceVisualizer:
    def __init__(self, df: pd.DataFrame, method_name: str, outdir: str, filename_suffix: str = ""):
        self.df = df
        self.method_name = method_name
        self.outdir = outdir
        self.suffix = f"_{filename_suffix}" if filename_suffix else ""
        os.makedirs(outdir, exist_ok=True)
        
        plt.style.use('seaborn-v0_8-muted') 
        plt.rcParams.update({
            'font.family': 'sans-serif',
            'font.size': 10,
            'axes.titlesize': 12,
            'axes.labelsize': 11,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'figure.dpi': 300
        })

    def _get_path(self, name):
        return os.path.join(self.outdir, f"{self.method_name.lower().replace(' ', '_')}_{name}{self.suffix}.png")

    def plot_top_n_bar(self, top_n=20, figsize=(8, 6)):
        tmp = self.df.head(top_n).copy().iloc[::-1] 
        plt.figure(figsize=figsize)
        if 'coef_signed' in tmp.columns:
            colors = ['#d7191c' if x < 0 else '#2b83ba' for x in tmp['coef_signed']]
            plt.barh(tmp['feature'], tmp['coef_signed'], color=colors, alpha=0.8)
            plt.xlabel("Coefficient Value (Impact Direction)")
        else:
            plt.barh(tmp['feature'], tmp['importance_mean'], 
                     xerr=tmp['importance_std'], 
                     color='#4575b4', alpha=0.8, ecolor='black', capsize=3)
            plt.xlabel("Mean Importance Score")
        plt.title(f"Top {top_n} Features: {self.method_name}")
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(self._get_path("top_bar"), bbox_inches='tight')
        plt.close()

    def plot_cumulative_impact(self, figsize=(8, 5)):
        plt.figure(figsize=figsize)
        x = np.arange(len(self.df))
        plt.plot(x, self.df['importance_cumsum_pct'], marker='o', markersize=4, 
                 color='#d73027', linestyle='-', linewidth=1.5, label='Cumulative %')
        plt.fill_between(x, self.df['importance_cumsum_pct'], color='#d73027', alpha=0.1)
        plt.xlabel("Feature Rank (Most to Least Important)")
        plt.ylabel("Cumulative Relative Impact")
        plt.title(f"Cumulative Impact Curve: {self.method_name}")
        plt.ylim(0, 1.05)
        step = max(1, len(x) // 10)
        plt.xticks(np.arange(0, len(x), step))
        plt.grid(True, which='both', linestyle=':', alpha=0.5)
        plt.tight_layout()
        plt.savefig(self._get_path("cumulative_line"), bbox_inches='tight')
        plt.close()

    def plot_combined_view(self, figsize=(10, 6)):
        fig, ax1 = plt.subplots(figsize=figsize)
        x = np.arange(len(self.df))
        ax1.plot(x, self.df['importance_cumsum_pct'], color='#4575b4', 
                 marker='s', markersize=3, label="Cumulative Impact", linewidth=1)
        ax1.set_ylabel("Cumulative Impact (%)", color='#4575b4')
        ax1.tick_params(axis='y', labelcolor='#4575b4')
        ax1.set_ylim(0, 1.05)
        ax2 = ax1.twinx()
        ax2.scatter(x, self.df['importance_mean'], color='#d73027', 
                    alpha=0.6, s=20, label="Mean Importance")
        ax2.set_ylabel("Mean Importance", color='#d73027')
        ax2.tick_params(axis='y', labelcolor='#d73027')
        step = max(1, len(x) // 10)
        ax1.set_xticks(np.arange(0, len(x), step))
        ax1.set_xlabel("Feature Rank")
        plt.title(f"Feature Impact Distribution: {self.method_name}")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
        plt.tight_layout()
        plt.savefig(self._get_path("combined_analysis"), bbox_inches='tight')
        plt.close()

    def plot_distribution_bar(self, top_n=20, figsize=(8, 8)):
        tmp = self.df.head(top_n).copy().iloc[::-1]
        y_pos = np.arange(len(tmp))
        plt.figure(figsize=figsize)
        plt.barh(y_pos, tmp['importance_mean'], color='skyblue', alpha=0.3, label='Mean Importance')
        for i, raw_values in enumerate(tmp['importance_raw']):
            dots = raw_values[:100] 
            plt.scatter(dots, np.full(len(dots), i), 
                        color='#313695', alpha=0.4, s=5, edgecolor='none')
        plt.yticks(y_pos, tmp['feature'])
        plt.xlabel("Importance Value Distribution")
        plt.title(f"{self.method_name}: Top {top_n} Distribution")
        plt.tight_layout()
        plt.savefig(self._get_path("distribution_bar"), bbox_inches='tight')
        plt.close()

    def plot_all(self, top_n=20):
        self.plot_top_n_bar(top_n=top_n)
        self.plot_cumulative_impact()
        self.plot_combined_view()
        self.plot_distribution_bar(top_n=top_n)

# =======第七區：最終模型訓練與解釋 (萬用矩陣版) ========
def train_and_evaluate_final_model(
    df: pd.DataFrame,
    target_slice: tuple[tuple[int, int], int, str],
    best_params: dict[str, Any],
    outdir: str,
    n_trials: int,  # 🌟 傳入次數用來命名資料夾，避免不同迭代次數互相覆蓋
    stem: str | None = None,
    model_abbr: str | None = None,
    drop_id_feature: bool = True,
    n_splits: int = 5,
    debug: bool = True,
    run_xai: bool = True  # 控制是否跑 XAI 的開關
):
    os.makedirs(outdir, exist_ok=True)
    debug_log_path = os.path.join(outdir, "debug_retrain_log.txt")
    def _log(msg: str):
        with open(debug_log_path, "a", encoding="utf-8") as f: f.write(f"[{datetime.now()}] {msg}\n")
        if debug: print(msg)

    stem = (stem or "input").replace(" ", "_")
    model_abbr = (model_abbr or _get_model_abbr()).replace(" ", "_")
    
    train_years, test_year, label = target_slice
    _log(f"START Final Training: {label}; model={model_abbr}; n_splits={n_splits}; run_T{n_trials}")

    if "estimator" in best_params and isinstance(best_params["estimator"], str):
        if "DecisionTreeClassifier" in best_params["estimator"]:
            best_params["estimator"] = DecisionTreeClassifier(
                max_depth=best_params.get("base_max_depth", 1), min_samples_leaf=best_params.get("base_min_samples_leaf", 10),
                min_samples_split=best_params.get("base_min_samples_split", 20), criterion=best_params.get("base_criterion", "gini"), random_state=42
            )

    split_tag = label.replace('-', '_')
    # 🌟 修改資料夾名稱，加入 _T{n_trials} 
    fold_dir = _ensure_dir(os.path.join(outdir, f"final_model_{split_tag}_T{n_trials}"))
    test_suffix = f"_{test_year}_{model_abbr}_{stem}"

    try:
        train_mask = (pd.to_numeric(df[YEAR_COL], errors="coerce") >= train_years[0]) & (pd.to_numeric(df[YEAR_COL], errors="coerce") <= train_years[1])
        test_mask = (pd.to_numeric(df[YEAR_COL], errors="coerce") == test_year)
        train_df = df.loc[train_mask].copy().reset_index(drop=True)
        test_df = df.loc[test_mask].copy().reset_index(drop=True)

        _log(f"Data counts: train={len(train_df)}, test={len(test_df)}")

        train_proc = train_df.copy(); test_proc = test_df.copy()
        if drop_id_feature and ID_COL and ID_COL in train_proc.columns:
            train_proc = train_proc.drop(columns=[ID_COL]); test_proc = test_proc.drop(columns=[ID_COL])

        X_tr, y_tr = make_xy(train_proc)
        X_te, y_te = make_xy(test_proc)

        feature_names = X_tr.columns.tolist()

        X_tr_np, y_tr_np = X_tr.values, y_tr.values
        X_te_np, y_te_np = X_te.values, y_te.values

        # 執行內部 K-fold 並保留所有模型
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        fold_metrics, ensemble_models = [], []

        for tr_idx, val_idx in kf.split(X_tr_np): 
            model_fold = _build_estimator(best_params)
            
            model_fold.fit(X_tr_np[tr_idx], y_tr_np[tr_idx])
            ensemble_models.append(model_fold)
            
            score_v = _get_score_vector(model_fold, X_tr_np[val_idx])
            pred_v = _classify_from_scores(model_fold, score_v)
            fold_metrics.append(compute_metrics(y_tr_np[val_idx], pred_v, score_v))

        fold_avg = {k: np.nanmean([fm[k] for fm in fold_metrics]) for k in fold_metrics[0]}
        with open(_add_suffix_to_path(os.path.join(fold_dir, "fold_metrics.json"), test_suffix), 'w', encoding='utf-8') as f:
            json.dump({'fold_metrics': fold_metrics, 'fold_avg': fold_avg}, f, ensure_ascii=False, indent=2)

        # Ensemble 委員會預測
        ensemble_te_scores = [_get_score_vector(emodel, X_te_np) for emodel in ensemble_models]
        score_te = np.mean(ensemble_te_scores, axis=0)
        pred_te = _classify_from_scores(ensemble_models[0], score_te) 
        
        metrics_te = compute_metrics(y_te_np, pred_te, score_te)
        with open(_add_suffix_to_path(os.path.join(fold_dir, 'metrics.json'), test_suffix), 'w', encoding='utf-8') as f:
            json.dump(metrics_te, f, ensure_ascii=False, indent=2)
        
        cm = confusion_matrix(y_te_np, pred_te, labels=[0, 1])
        pd.DataFrame(cm, index=["Actual_0", "Actual_1"], columns=["Predicted_0", "Predicted_1"]).to_csv(_add_suffix_to_path(os.path.join(fold_dir, 'confusion_matrix.csv'), test_suffix), encoding='utf-8-sig')

        joblib.dump(ensemble_models, _add_suffix_to_path(os.path.join(fold_dir, 'ensemble_models.joblib'), test_suffix))
        
        ids = test_df[ID_COL] if (ID_COL and ID_COL in test_df.columns) else pd.Series(range(len(test_df)), index=test_df.index)
        pd.DataFrame({(ID_COL or 'row_id'): ids.values, 'y_true': y_te_np, 'y_pred': pred_te, 'y_proba': score_te}).to_csv(_add_suffix_to_path(os.path.join(fold_dir, 'predictions.csv'), test_suffix), index=False, encoding='utf-8-sig')

        plot_roc_auc(y_te_np, score_te, _add_suffix_to_path(os.path.join(fold_dir, 'roc_auc_curve.png'), test_suffix), title=f"ROC (Ensemble) - T{n_trials} {label}")
        plot_pr_curve(y_te_np, score_te, _add_suffix_to_path(os.path.join(fold_dir, 'pr_auc_curve.png'), test_suffix), title=f"PR (Ensemble) - T{n_trials} {label}")

        # 🌟 依據 run_xai 決定是否執行特徵重要性分析
        if run_xai:
            _log("Starting Permutation Importance...")
            explainer_model = _build_estimator(best_params)
            explainer_model.fit(X_tr_np, y_tr_np)
            suffix = f"_{label}_{model_abbr}"
            
            try:
                df_perm = calculate_sklearn_permutation_importance(
                    explainer_model, 
                    X_te_np, 
                    y_te_np, 
                    feature_names=feature_names,
                    n_repeats=10
                )
                df_perm.to_csv(os.path.join(fold_dir, f"permutation_importance{suffix}.csv"), index=False, encoding='utf-8-sig')
                FeatureImportanceVisualizer(df_perm, "Permutation", fold_dir, filename_suffix=suffix).plot_all(top_n=30)

                cutoff, method = smart_feature_selection(df_perm)
                df_selected = df_perm.iloc[:cutoff].copy()
                df_selected["selection_method"] = method; df_selected["selection_rank"] = range(1, len(df_selected) + 1)
                df_selected.to_csv(os.path.join(fold_dir, f"selected_features{suffix}.csv"), index=False, encoding='utf-8-sig')
                plot_selected_features(df_selected, os.path.join(fold_dir, f"selected_features_bar{suffix}.png"), f"{label}_{model_abbr}", method)
            except Exception as e: _log(f"Permutation suite failed: {e}")
        else:
            _log("Skipping Permutation Importance (XAI) due to mode setting.")

        _log("SUCCESS: Final Training Completed.")
    except Exception as e:
        _log(f"CRITICAL ERROR in final training: {repr(e)}")


# ================== 主流程 ==================
def main_sklearn(model_code: str, csv_path: str, n_splits: int, n_jobs: int, mode: str, n_trials: int, run_id: str):
    set_global_model_class(model_code)   
    model_abbr = _get_model_abbr()

    # 🌟 資料夾統一使用 run_id 命名，這樣多次迴圈都會指向這裡
    current_work_dir = os.path.dirname(os.path.abspath(__file__))
    folder_name = f"dt_timescan_SKLEARN_{model_abbr}_{run_id}"
    out_root = _ensure_dir(os.path.join(current_work_dir, folder_name))
    stem = _sanitize_stem(Path(csv_path).stem)
    outdir = _ensure_dir(os.path.join(out_root, stem))

    print(f"\n[{os.getpid()}] 處理檔案: {stem} | 模式: {mode} | 目標輪數: {n_trials} | 目錄: {folder_name}")
    df_in = pd.read_csv(csv_path).copy()
    if TARGET_BIN_COL not in df_in.columns: df_in[TARGET_BIN_COL] = df_in[TARGET_RAW_MRS_COL].apply(to_binary_mrs)
    
    years = get_available_years_in_range(df_in, YEAR_COL, START_YEAR, END_YEAR)
    target_slice = get_target_slice(years, mode)

    aucs, metrics_list, params_list, best_params = run_optuna_tuning(
        df_in, target_slice, model_code, n_splits, n_jobs, outdir, n_trials
    )
    
    # 🌟 輸出 Json 時加上 _T{n_trials}
    common_suffix = f"_T{n_trials}_{stem}_{model_abbr}"
    
    def _clean_obj(obj):
        if isinstance(obj, dict): return {k: _clean_obj(v) for k, v in obj.items()}
        if isinstance(obj, (np.integer, int)): return int(obj)
        if isinstance(obj, (np.floating, float)): return float(obj)
        if isinstance(obj, (np.ndarray, list)): return [_clean_obj(x) for x in obj]
        return obj

    with open(_add_suffix_to_path(os.path.join(outdir, 'per_run_metrics_raw.json'), common_suffix), 'w', encoding='utf-8') as f:
        json.dump([_clean_obj(m) for m in metrics_list], f, ensure_ascii=False, indent=2)
        
    with open(_add_suffix_to_path(os.path.join(outdir, 'best_params.json'), common_suffix), 'w', encoding='utf-8') as f:
        json.dump({'params': best_params}, f, indent=2)

    run_xai_flag = (mode != "full_no_xai")

    train_and_evaluate_final_model(
        df=df_in, 
        target_slice=target_slice, 
        best_params=best_params, 
        outdir=outdir, 
        n_trials=n_trials, # 🌟 將次數傳入
        stem=stem, 
        model_abbr=model_abbr, 
        n_splits=n_splits,
        run_xai=run_xai_flag  
    )


# ================== CLI 接收端 ==================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--mode", type=str, default="full", choices=["test", "full", "full_no_xai"])
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--run_id", type=str, required=True, help="共同的批次 ID") # 🌟 新增參數
    parser.add_argument("--nsplits", type=int, default=5)
    parser.add_argument("--heap", type=str, default="")
    args = parser.parse_args()

    main_sklearn(
        model_code=args.model,
        csv_path=args.csv,
        n_splits=args.nsplits,
        n_jobs=args.cores,
        mode=args.mode,
        n_trials=args.trials,
        run_id=args.run_id # 🌟 傳遞給主函數
    )


