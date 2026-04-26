# ==================== 导入依赖库 ====================
import argparse          # 命令行参数工具
import json              # 保存模型配置、结果
import time              # 计算训练耗时
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib            # 保存/加载训练好的模型
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier       # 随机森林分类器
from sklearn.impute import SimpleImputer                  # 缺失值填充
from sklearn.metrics import (                             # 模型评估指标
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (                     # 交叉验证 & 超参搜索
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline                     # 流水线：把数据处理+模型打包


"""
脚本功能说明：
这是一个 随机森林分类器 训练脚本，用于共享单车故障预测。

主要功能：
1. 读取之前生成的 train/val/test.parquet 数据
2. 自动生成标签（fault_cnt>0 表示有故障=1，否则=0）
3. 数据预处理：自动填充缺失值
4. 训练随机森林模型，支持三种模式：
   - 普通训练（--search none）
   - 网格搜索最优参数（--search grid）
   - 随机搜索最优参数（--search random）
5. 输出模型评估指标：准确率、精确率、召回率、F1、混淆矩阵
6. 保存模型、训练记录、特征重要性
"""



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




# -------------------- 1. 数据加载函数 --------------------
def load_split(split_path: Path, label_col: str) -> pd.DataFrame:
    """
    读取 训练/验证/测试 数据集（parquet格式）
    如果数据里没有标签列，自动用 fault_cnt>0 生成标签
    """
    df = pd.read_parquet(split_path)

    # 如果没有指定标签列，用故障次数 > 0 当作“正样本”（1=故障，0=正常）
    if label_col not in df.columns:
        if "fault_cnt" in df.columns:
            df[label_col] = (df["fault_cnt"] > 0).astype(int)
        else:
            raise ValueError(f"找不到标签列 {label_col}，也没有 fault_cnt 可以生成标签")
    return df


# -------------------- 2. 特征与标签拆分 --------------------
def prepare_features(df: pd.DataFrame, label_col: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    把数据拆成：
    X：特征（所有数值列）
    y：标签（0/1）
    同时返回特征名称列表
    """
    y = df[label_col].astype(int)  # 确保标签是整数

    # 要删掉的列：标签列、车辆ID（不是特征）
    drop_cols = {label_col, "vehicle_id"}
    X = df.drop(columns=[c for c in df.columns if c in drop_cols], errors="ignore")

    # 只保留数值型特征（排除文字、日期等）
    X = X.select_dtypes(include=[np.number])
    feature_names = list(X.columns)
    return X, y, feature_names


# -------------------- 3. 创建随机森林模型 --------------------
def make_base_rf(random_state: int, n_estimators: int = 200, max_depth=None, max_features="sqrt"):
    """
    构建基础随机森林模型
    class_weight='balanced'：解决故障样本少的不平衡问题
    """
    return RandomForestClassifier(
        n_estimators=n_estimators,    # 树的数量
        max_depth=max_depth,          # 树最大深度
        max_features=max_features,    # 每棵树使用的特征比例
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,                    # 用满CPU加速
        random_state=random_state,    # 固定随机种子，结果可复现
        class_weight="balanced",      # 处理故障数据类别不平衡
    )


# -------------------- 4. 超参搜索（网格/随机） --------------------
def build_search(
    estimator,
    search_mode: str,
    cv,
    random_state: int,
    n_iter: int,
):
    """
    根据 --search 参数构建：
    - 普通模型
    - 网格搜索 GridSearchCV
    - 随机搜索 RandomizedSearchCV
    优化目标：F1分数（适合不平衡数据）
    """
    # 超参搜索范围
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

    # 要计算的评估指标
    scoring = {"f1": "f1", "accuracy": "accuracy", "precision": "precision", "recall": "recall"}

    if search_mode == "grid":
        return GridSearchCV(
            estimator, grid, cv=cv, scoring=scoring, refit="f1", n_jobs=-1
        )
    if search_mode == "random":
        return RandomizedSearchCV(
            estimator, rand, n_iter=n_iter, cv=cv, scoring=scoring, refit="f1", n_jobs=-1, random_state=random_state
        )

    # 不搜索，直接用默认参数训练
    return estimator


# -------------------- 5. 模型评估 --------------------
def evaluate(model, X, y) -> Dict[str, float]:
    """
    输入模型和数据，输出 4个核心指标：
    accuracy  准确率
    precision 精确率
    recall    召回率
    f1        F1分数（最核心）
    """
    preds = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
    }


# -------------------- 6. 特征重要性保存 --------------------
def save_importances(model, feature_names: List[str], path: Path):
    """把模型算出的特征重要性存成 CSV"""
    rf = getattr(model, "best_estimator_", model)
    rf = rf.named_steps.get("rf") if hasattr(rf, "named_steps") else rf

    if not hasattr(rf, "feature_importances_"):
        return

    importances = rf.feature_importances_
    rows = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    out = pd.DataFrame(rows, columns=["feature", "importance"])
    out.to_csv(path, index=False)


# -------------------- 7. 特征重要性绘图 --------------------
def plot_importances(model, feature_names: List[str], path: Path, top_k: int = 20):
    """绘制 TOP-K 最重要特征的条形图（可选）"""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过绘图")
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
    plt.savefig(path, dpi=200)
    plt.close()


# -------------------- 主流程：训练 + 评估 + 保存 --------------------
def main():
    # 命令行参数
    parser = argparse.ArgumentParser(description="随机森林故障预测模型训练")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"), help="数据集目录")
    parser.add_argument("--label-col", default="label", help="标签列名")
    parser.add_argument("--search", choices=["none", "grid", "random"], default="none", help="超参搜索模式")
    parser.add_argument("--cv-folds", type=int, default=5, help="交叉验证折数")
    parser.add_argument("--n-iter", type=int, default=20, help="随机搜索迭代次数")
    parser.add_argument("--random-state", type=int, default=42, help="随机种子")
    parser.add_argument("--out-dir", type=Path, default=Path("models"), help="模型保存目录")
    parser.add_argument("--save-importances", type=Path, default=None, help="保存特征重要性CSV")
    parser.add_argument("--plot-importances", type=Path, default=None, help="保存特征重要性图片")
    parser.add_argument("--refit-train-val", action="store_true", help="用训练+验证集重新训练最优模型")
    args = parser.parse_args()

    start_ts = time.time()  # 记录开始时间

    # 1. 加载训练集、验证集、测试集
    train_df = load_split(args.data_dir / "train.parquet", args.label_col)
    val_df   = load_split(args.data_dir / "val.parquet",   args.label_col)
    test_df  = load_split(args.data_dir / "test.parquet",  args.label_col)

    # 2. 拆分特征 X 和标签 y
    X_train, y_train, feat_names = prepare_features(train_df, args.label_col)
    X_val,   y_val,   _          = prepare_features(val_df,   args.label_col)
    X_test,  y_test,  _          = prepare_features(test_df,  args.label_col)

    # 3. 构建流水线：缺失值填充 + 随机森林
    rf = make_base_rf(
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),  # 用中位数填充缺失值
        ("rf", rf),                                     # 随机森林模型
    ])

    # 4. 交叉验证 + 超参搜索
    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_state)
    model = build_search(pipe, args.search, cv, args.random_state, args.n_iter)

    # 5. 训练模型
    print("开始训练模型...")
    model.fit(X_train, y_train)

    # 6. 在验证集、测试集上评估
    val_metrics  = evaluate(model, X_val,  y_val)
    test_metrics = evaluate(model, X_test, y_test)

    print("\n=== 验证集结果 ===")
    print(val_metrics)
    print("\n=== 测试集结果 ===")
    print(test_metrics)

    # 7. 可选：用训练集+验证集重新训练最终模型（效果更好）
    if args.refit_train_val:
        print("\n使用训练集+验证集重新训练最优模型...")
        full_X = pd.concat([X_train, X_val], axis=0)
        full_y = pd.concat([y_train, y_val], axis=0)
        best_est = getattr(model, "best_estimator_", model)
        best_est.fit(full_X, full_y)
        model = best_est

    # 8. 创建输出目录
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 9. 保存模型（可直接用于后续预测）
    model_path = args.out_dir / "rf_model.joblib"
    joblib.dump(model, model_path)

    # 10. 保存训练记录（论文写结果用）
    meta = {
        "训练时间":       datetime.utcnow().isoformat(),
        "搜索模式":       args.search,
        "随机种子":       args.random_state,
        "交叉验证折数":   args.cv_folds,
        "训练集样本数":   len(X_train),
        "验证集样本数":   len(X_val),
        "测试集样本数":   len(X_test),
        "验证集指标":     val_metrics,
        "测试集指标":     test_metrics,
        "特征列表":       feat_names,
        "最优参数":       getattr(model, "best_params_", None),
        "训练耗时(秒)":   round(time.time() - start_ts, 2),
    }
    with (args.out_dir / "rf_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 11. 保存/绘制特征重要性
    if args.save_importances:
        save_importances(model, feat_names, args.save_importances)
    if args.plot_importances:
        plot_importances(model, feat_names, args.plot_importances)

    # 12. 打印混淆矩阵
    cm = confusion_matrix(y_test, model.predict(X_test))
    print("\n测试集混淆矩阵:\n", cm)
    print(f"\n模型已保存至：{model_path}")


if __name__ == "__main__":
    main()