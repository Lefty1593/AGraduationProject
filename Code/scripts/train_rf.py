import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

"""
随机森林分类器训练脚本。

● 已实现训练脚本 Code/scripts/train_rf.py，包含中文注释，主要特性：
  - 读取 train/val/test.parquet，若缺少标签列则尝试由 fault_cnt>0 派生。
  - 仅保留数值特征，SimpleImputer(median) 填充缺失。
  - 随机森林基模（class_weight=balanced）；支持 --search {none, grid,
  random}，网格/随机搜索含常用超参范围，CV=StratifiedKFold，可配置 --n-iter。
  - 指标：accuracy/precision/recall/F1；可打印混淆矩阵。
  - 持久化：模型 models/rf_model.joblib，元数据 rf_metadata.json（含最佳参数、指标、耗时、特征名）。
  - 可选输出特征重要性 CSV/PNG（需 matplotlib 绘图时提示缺失）。
  - 可选 --refit-train-val 用最佳参数在 train+val 重训。
  - CLI 示例：
    - 基线：python Code/scripts/train_rf.py --data-dir data/processed --search none
    - 网格：python Code/scripts/train_rf.py --data-dir data/processed --search grid --cv-folds 5
    - 随机：python Code/scripts/train_rf.py --data-dir data/processed --search random --n-iter 20
"""

"""
● 使用步骤（命令行）：
  1. 安装依赖（如未装）：pip install pandas numpy scikit-learn joblib matplotlib（matplotlib 仅在需要绘图时）。
  2. 生成原始数据（若已有 raw 可跳过）：
  python Code/data_generator.py --mode raw --output data
  3. 清洗并生成特征与分片：
  python Code/scripts/clean_and_features.py --raw data/raw --out data/processed
  4. 训练随机森林模型：
    - 基线（无搜索）：
  python Code/scripts/train_rf.py --data-dir data/processed --search none
    - 网格搜索：
  python Code/scripts/train_rf.py --data-dir data/processed --search grid --cv-folds 5
    - 随机搜索：
  python Code/scripts/train_rf.py --data-dir data/processed --search random --n-iter 20 --cv-folds 5
  可选：--save-importances models/feature_importances.csv，--plot-importances
  models/feature_importances.png，--refit-train-val 用最佳参数在 train+val 重训。

  5. 查看输出：models/rf_model.joblib（模型），models/rf_metadata.json（元数据与指标），特征重要性 CSV/PNG（如指定）。

  如需自定义标签列：--label-col your_label，若该列不存在会尝试用 fault_cnt>0 派生。
"""


# -------------------- 数据加载与预处理 --------------------

def load_split(split_path: Path, label_col: str) -> pd.DataFrame:
    """读取单个 parquet 分片；若缺少标签列，尝试由 fault_cnt>0 衍生。"""
    df = pd.read_parquet(split_path)
    if label_col not in df.columns:
        if "fault_cnt" in df.columns:
            df[label_col] = (df["fault_cnt"] > 0).astype(int)
        else:
            raise ValueError(f"未找到标签列 {label_col}，且无法由 fault_cnt 派生")
    return df


def prepare_features(df: pd.DataFrame, label_col: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """拆分特征与标签，过滤非数值列并保留特征名。"""
    y = df[label_col].astype(int)
    drop_cols = {label_col, "vehicle_id"}
    # 仅保留数值特征，避免字符串列干扰
    X = df.drop(columns=[c for c in df.columns if c in drop_cols], errors="ignore")
    X = X.select_dtypes(include=[np.number])
    feature_names = list(X.columns)
    return X, y, feature_names


# -------------------- 模型与搜索 --------------------

def make_base_rf(random_state: int, n_estimators: int = 200, max_depth=None, max_features="sqrt"):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=max_features,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=random_state,
        class_weight="balanced",
    )


def build_search(
    estimator,
    search_mode: str,
    cv,
    random_state: int,
    n_iter: int,
):
    # 网格与随机搜索空间；保持计算可控
    grid = {
        "rf__n_estimators": [200, 400],
        "rf__max_depth": [None, 10, 20],
        "rf__min_samples_split": [2, 5],
        "rf__min_samples_leaf": [1, 2],
        "rf__max_features": ["sqrt", "log2"],
    }
    rand = {
        "rf__n_estimators": [200, 300, 400, 600, 800],
        "rf__max_depth": [None, 10, 15, 20, 30],
        "rf__min_samples_split": [2, 3, 5, 8],
        "rf__min_samples_leaf": [1, 2, 3],
        "rf__max_features": ["sqrt", "log2", 0.5],
    }
    scoring = {"f1": "f1", "accuracy": "accuracy", "precision": "precision", "recall": "recall"}
    if search_mode == "grid":
        return GridSearchCV(
            estimator,
            grid,
            cv=cv,
            scoring=scoring,
            refit="f1",
            n_jobs=-1,
            return_train_score=False,
        )
    if search_mode == "random":
        return RandomizedSearchCV(
            estimator,
            rand,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            refit="f1",
            n_jobs=-1,
            random_state=random_state,
            return_train_score=False,
        )
    return estimator


# -------------------- 评估与输出 --------------------

def evaluate(model, X, y) -> Dict[str, float]:
    preds = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
    }


def save_importances(model, feature_names: List[str], path: Path):
    """保存特征重要性 CSV；若无法获取则跳过。"""
    rf = getattr(model, "best_estimator_", model)
    rf = rf.named_steps.get("rf") if hasattr(rf, "named_steps") else rf
    if not hasattr(rf, "feature_importances_"):
        return
    importances = rf.feature_importances_
    rows = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    out = pd.DataFrame(rows, columns=["feature", "importance"])
    out.to_csv(path, index=False)


def plot_importances(model, feature_names: List[str], path: Path, top_k: int = 20):
    """可选绘制特征重要性；若缺少 matplotlib 则提示。"""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过绘图。")
        return
    rf = getattr(model, "best_estimator_", model)
    rf = rf.named_steps.get("rf") if hasattr(rf, "named_steps") else rf
    if not hasattr(rf, "feature_importances_"):
        return
    importances = rf.feature_importances_
    idx = np.argsort(importances)[::-1][:top_k]
    feats = [feature_names[i] for i in idx]
    vals = importances[idx]
    plt.figure(figsize=(8, 6))
    plt.barh(range(len(feats))[::-1], vals)
    plt.yticks(range(len(feats))[::-1], feats)
    plt.xlabel("importance")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200)
    plt.close()


# -------------------- 主流程 --------------------

def main():
    parser = argparse.ArgumentParser(description="基于随机森林的故障预测训练脚本")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"), help="train/val/test 所在目录")
    parser.add_argument("--label-col", default="label", help="标签列名，缺省则尝试由 fault_cnt 派生")
    parser.add_argument("--search", choices=["none", "grid", "random"], default="none", help="超参搜索模式")
    parser.add_argument("--cv-folds", type=int, default=5, help="交叉验证折数")
    parser.add_argument("--n-iter", type=int, default=20, help="随机搜索迭代次数")
    parser.add_argument("--random-state", type=int, default=42, help="随机种子")
    parser.add_argument("--n-estimators", type=int, default=200, help="无搜索模式下的树数")
    parser.add_argument("--max-depth", type=int, default=None, help="无搜索模式下的最大深度")
    parser.add_argument("--out-dir", type=Path, default=Path("models"), help="模型与输出目录")
    parser.add_argument("--save-importances", type=Path, default=None, help="保存特征重要性 CSV 的路径")
    parser.add_argument("--plot-importances", type=Path, default=None, help="保存特征重要性图 PNG 的路径")
    parser.add_argument("--refit-train-val", action="store_true", help="使用最佳参数在 train+val 上重训")
    args = parser.parse_args()

    start_ts = time.time()

    # 读取数据
    train_df = load_split(args.data_dir / "train.parquet", args.label_col)
    val_df = load_split(args.data_dir / "val.parquet", args.label_col)
    test_df = load_split(args.data_dir / "test.parquet", args.label_col)

    X_train, y_train, feat_names = prepare_features(train_df, args.label_col)
    X_val, y_val, _ = prepare_features(val_df, args.label_col)
    X_test, y_test, _ = prepare_features(test_df, args.label_col)

    # 管道：缺失值填充 + 随机森林
    rf = make_base_rf(
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", rf),
    ])

    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_state)
    model = build_search(pipe, args.search, cv, args.random_state, args.n_iter)

    # 训练
    model.fit(X_train, y_train)

    # 评估
    val_metrics = evaluate(model, X_val, y_val)
    test_metrics = evaluate(model, X_test, y_test)

    print("=== 验证集 ===", val_metrics)
    print("=== 测试集 ===", test_metrics)

    # 可选在 train+val 上重训
    if args.refit_train_val:
        full_X = pd.concat([X_train, X_val], axis=0)
        full_y = pd.concat([y_train, y_val], axis=0)
        best_est = getattr(model, "best_estimator_", model)
        best_est.fit(full_X, full_y)
        model = best_est

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 保存模型
    model_path = args.out_dir / "rf_model.joblib"
    joblib.dump(model, model_path)

    # 保存元数据
    meta = {
        "timestamp": datetime.utcnow().isoformat(),
        "search_mode": args.search,
        "random_state": args.random_state,
        "cv_folds": args.cv_folds,
        "train_rows": len(X_train),
        "val_rows": len(X_val),
        "test_rows": len(X_test),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "feature_names": feat_names,
        "best_params": getattr(model, "best_params_", None),
        "elapsed_sec": round(time.time() - start_ts, 2),
    }
    with (args.out_dir / "rf_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 特征重要性输出
    if args.save_importances:
        save_importances(model, feat_names, args.save_importances)
    if args.plot_importances:
        plot_importances(model, feat_names, args.plot_importances)

    # 混淆矩阵打印（测试集）
    cm = confusion_matrix(y_test, model.predict(X_test))
    print("测试集混淆矩阵:\n", cm)
    print(f"模型已保存到 {model_path}")


if __name__ == "__main__":
    main()
