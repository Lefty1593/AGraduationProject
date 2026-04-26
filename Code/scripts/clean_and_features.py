# ===================== 导入依赖库 =====================
import argparse          # 命令行参数解析工具
from pathlib import Path  # 处理文件/文件夹路径（比os.path更简洁）
import pandas as pd       # 数据处理核心库
import numpy as np        # 数值计算
from scipy import signal  # 信号处理（用于IMU频域特征）

# ===================== 脚本说明 =====================
# 说明：示例清洗 + 特征工程脚本，演示思路而非完备生产逻辑。
# 输入：data/raw/ 下的所有原始csv数据
# 输出：data/processed/ 下的特征表 + 划分好的训练/验证/测试集（parquet格式）

# ===================== 1. 加载原始数据 =====================
def load_raw(raw_dir: Path):
    """
    从指定目录加载所有原始CSV文件，统一转为字典格式
    :param raw_dir: 原始数据文件夹路径
    :return: 包含所有数据表的字典（key=表名，value=DataFrame）
    """
    # 定义要加载的所有数据表，一一对应读取CSV
    dfs = {
        "battery": pd.read_csv(raw_dir / "raw_battery.csv"),        # 电池数据
        "gps": pd.read_csv(raw_dir / "raw_gps.csv"),                # GPS定位数据
        "unlock": pd.read_csv(raw_dir / "raw_unlock_logs.csv"),     # 开锁日志
        "imu": pd.read_csv(raw_dir / "raw_imu.csv"),                # 惯性传感器（加速度等）
        "user_reports": pd.read_csv(raw_dir / "raw_user_reports.csv"),  # 用户上报记录
        "faults": pd.read_csv(raw_dir / "raw_fault_history.csv"),      # 历史故障记录
        "maint": pd.read_csv(raw_dir / "raw_maintenance_records.csv"), # 维修记录
    }

    # 遍历所有表，把 timestamp 列统一转为标准时间格式
    for k, df in dfs.items():
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return dfs

# ===================== 2. 电池数据清洗 =====================
def clean_battery(df: pd.DataFrame) -> pd.DataFrame:
    """
    电池数据清洗：去空值、修正异常值、填充缺失、排序
    """
    # 必须字段：timestamp（时间）、vehicle_id（车辆ID）为空直接删除行
    df = df.dropna(subset=["timestamp", "vehicle_id"])

    # 异常值处理：电压>100明显异常，标记为缺失值
    df.loc[df["voltage"] > 100, "voltage"] = np.nan
    # SOC电量>120%明显不合理，标记为缺失值
    df.loc[df["soc_pct"] > 120, "soc_pct"] = np.nan

    # 按车辆ID + 时间排序，保证时序正确
    df = df.sort_values(["vehicle_id", "timestamp"])

    # 按每辆车分组，对电量/电压做：线性插值 → 前向填充 → 后向填充
    # 目的：用合理数值补全小范围缺失，保留数据连续性
    df[["soc_pct", "voltage"]] = df.groupby("vehicle_id")[["soc_pct", "voltage"]].transform(
        lambda s: s.interpolate(limit_direction="both").ffill().bfill()
    )

    # 仍然缺失的行（无法填充）直接删除
    return df.dropna(subset=["soc_pct", "voltage"])

# ===================== 3. GPS数据清洗 =====================
def clean_gps(df: pd.DataFrame) -> pd.DataFrame:
    """GPS数据清洗：去空值、去重、排序"""
    df = df.dropna(subset=["vehicle_id", "timestamp"])  # 去关键空值
    df = df.drop_duplicates()                           # 去重复行
    return df.sort_values(["vehicle_id", "timestamp"])  # 按时序排序

# ===================== 4. 开锁日志清洗 =====================
def clean_unlock(df: pd.DataFrame) -> pd.DataFrame:
    """开锁日志清洗：逻辑和GPS完全一致"""
    df = df.dropna(subset=["vehicle_id", "timestamp"])
    df = df.drop_duplicates()
    return df.sort_values(["vehicle_id", "timestamp"])

# ===================== 5. IMU传感器特征提取 =====================
def imu_stats(df: pd.DataFrame, window_s=10) -> pd.DataFrame:
    """
    把高频IMU传感器数据按10秒窗口聚合，提取时域+频域特征
    :param df: 原始IMU数据
    :param window_s: 聚合窗口大小（秒）
    :return: 聚合后的IMU特征表
    """
    # 空数据直接返回空结构
    if df.empty:
        return pd.DataFrame(columns=["vehicle_id", "timestamp", "ax_mean", "ax_std", "ax_rms", "ax_pxx_peak"])

    df = df.dropna(subset=["vehicle_id", "timestamp"])
    df = df.sort_values(["vehicle_id", "timestamp"])

    dfs = []
    # 按每辆车单独处理
    for vid, g in df.groupby("vehicle_id"):
        # 按10秒重采样，计算加速度ax的：均值、标准差、均方根(RMS)
        g = g.set_index("timestamp").resample(f"{window_s}S").agg({
            "ax": ["mean", "std", lambda x: np.sqrt(np.mean(np.square(x)))],
        })
        # 重命名列
        g.columns = ["ax_mean", "ax_std", "ax_rms"]
        g = g.reset_index()

        # 频域特征：计算加速度信号的功率谱峰值频率（判断振动/异常抖动）
        ax_series = df[df["vehicle_id"] == vid].dropna(subset=["ax"])
        if len(ax_series) > 16:  # 数据足够才计算
            fs = 30  # 采样率30Hz（示例设定）
            f, pxx = signal.periodogram(ax_series["ax"], fs=fs)  # 功率谱
            peak_f = f[np.argmax(pxx)] if len(pxx) else np.nan   # 峰值频率
            g["ax_pxx_peak"] = peak_f
        else:
            g["ax_pxx_peak"] = np.nan

        g["vehicle_id"] = vid
        dfs.append(g)

    return pd.concat(dfs, ignore_index=True)

# ===================== 6. 全量特征聚合（核心） =====================
def aggregate_features(dfs: dict) -> pd.DataFrame:
    """
    从所有清洗后的数据中，按【每辆车】聚合最终机器学习特征
    :param dfs: 所有清洗后的表
    :return: 最终特征表（一行=一辆车）
    """
    # -------------------- 电池特征 --------------------
    b = dfs["battery"].copy()
    b = b.sort_values(["vehicle_id", "timestamp"])
    b["low_soc"] = (b["soc_pct"] < 20).astype(int)  # 低电量标记（<20%=1）

    # 按车聚合：电量均值/标准差/最小/最大、低电次数
    b_features = b.groupby("vehicle_id").agg({
        "soc_pct": ["mean", "std", "min", "max"],
        "low_soc": "sum",
    })
    b_features.columns = ["soc_mean", "soc_std", "soc_min", "soc_max", "low_soc_cnt"]

    # -------------------- GPS特征 --------------------
    g = dfs["gps"].copy()
    g = g.sort_values(["vehicle_id", "timestamp"])
    # 经纬度几乎不变 → 判定为停留/卡顿
    g["stuck"] = ((g["lat"].diff().abs() < 1e-4) & (g["lon"].diff().abs() < 1e-4)).astype(int)
    g_features = g.groupby("vehicle_id").agg({"stuck": "mean"}).rename(columns={"stuck": "stuck_ratio"})

    # -------------------- 开锁特征 --------------------
    u = dfs["unlock"].copy()
    # 开锁成功率
    u_features = u.groupby("vehicle_id").agg({"success": "mean"}).rename(columns={"success": "unlock_success_rate"})

    # -------------------- 上报 & 故障计数 --------------------
    # 用户上报次数
    rep = dfs["user_reports"].groupby("vehicle_id").size().rename("user_reports_cnt") if not dfs["user_reports"].empty else pd.Series(dtype=int)
    # 历史故障次数
    faults = dfs["faults"].groupby("vehicle_id").size().rename("fault_cnt") if not dfs["faults"].empty else pd.Series(dtype=int)

    # -------------------- IMU传感器特征 --------------------
    imu_feat = imu_stats(dfs["imu"]) if not dfs["imu"].empty else pd.DataFrame()
    # 按车聚合IMU特征
    imu_agg = imu_feat.groupby("vehicle_id").agg({
        "ax_mean": "mean",
        "ax_std": "mean",
        "ax_rms": "mean",
        "ax_pxx_peak": "mean",
    }) if not imu_feat.empty else pd.DataFrame()

    # -------------------- 所有特征合并 --------------------
    feats = b_features.join([g_features, u_features, rep, faults, imu_agg], how="left")
    feats = feats.reset_index().rename(columns={"index": "vehicle_id"})
    return feats

# ===================== 7. 数据集划分（训练/验证/测试） =====================
def split_sets(df: pd.DataFrame, train_ratio=0.7, val_ratio=0.15):
    """
    随机打乱后按比例划分数据集
    训练集70%，验证集15%，测试集15%
    """
    # 随机打乱数据（固定随机种子保证可复现）
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    n = len(df)

    # 计算各集数量
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    # 切片划分
    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_train + n_val]
    test = df.iloc[n_train + n_val:]

    return train, val, test

# ===================== 8. 主函数（执行入口） =====================
def main():
    # 解析命令行参数（可自定义输入输出路径）
    parser = argparse.ArgumentParser(description="Clean raw data and extract features")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))    # 原始数据路径
    parser.add_argument("--out", type=Path, default=Path("data/processed")) # 输出路径
    args = parser.parse_args()

    # 1. 加载原始数据
    dfs = load_raw(args.raw)

    # 2. 数据清洗
    dfs["battery"] = clean_battery(dfs["battery"])
    dfs["gps"] = clean_gps(dfs["gps"])
    dfs["unlock"] = clean_unlock(dfs["unlock"])

    # 3. 聚合所有特征 → 生成最终特征表
    feats = aggregate_features(dfs)

    # 4. 创建输出文件夹
    args.out.mkdir(parents=True, exist_ok=True)

    # 5. 保存总特征表（parquet格式：体积小、读取快）
    feats.to_parquet(args.out / "feature_table.parquet", index=False)

    # 6. 划分数据集并保存
    train, val, test = split_sets(feats)
    train.to_parquet(args.out / "train.parquet", index=False)
    val.to_parquet(args.out / "val.parquet", index=False)
    test.to_parquet(args.out / "test.parquet", index=False)

    print(f"Saved features to {args.out}")

# 脚本入口
if __name__ == "__main__":
    main()