import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import signal

# 说明：示例清洗 + 特征工程脚本，演示思路而非完备生产逻辑。
# 输入：data/raw/*.csv
# 输出：data/processed/feature_table.parquet


def load_raw(raw_dir: Path):
    dfs = {
        "battery": pd.read_csv(raw_dir / "raw_battery.csv"),
        "gps": pd.read_csv(raw_dir / "raw_gps.csv"),
        "unlock": pd.read_csv(raw_dir / "raw_unlock_logs.csv"),
        "imu": pd.read_csv(raw_dir / "raw_imu.csv"),
        "user_reports": pd.read_csv(raw_dir / "raw_user_reports.csv"),
        "faults": pd.read_csv(raw_dir / "raw_fault_history.csv"),
        "maint": pd.read_csv(raw_dir / "raw_maintenance_records.csv"),
    }
    for k, df in dfs.items():
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return dfs


def clean_battery(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["timestamp", "vehicle_id"])
    # 去除明显单位异常（电压过高）
    df.loc[df["voltage"] > 100, "voltage"] = np.nan
    # 去除过高SOC
    df.loc[df["soc_pct"] > 120, "soc_pct"] = np.nan
    # 线性插值 + 向前填充
    df = df.sort_values(["vehicle_id", "timestamp"])
    df[["soc_pct", "voltage"]] = df.groupby("vehicle_id")[["soc_pct", "voltage"]].transform(lambda s: s.interpolate(limit_direction="both").ffill().bfill())
    # 仍有缺失则丢弃
    return df.dropna(subset=["soc_pct", "voltage"])


def clean_gps(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["vehicle_id", "timestamp"])
    df = df.drop_duplicates()
    return df.sort_values(["vehicle_id", "timestamp"])


def clean_unlock(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["vehicle_id", "timestamp"])
    df = df.drop_duplicates()
    return df.sort_values(["vehicle_id", "timestamp"])


def imu_stats(df: pd.DataFrame, window_s=10) -> pd.DataFrame:
    # 将高频IMU按窗口汇总时域+频域特征
    if df.empty:
        return pd.DataFrame(columns=["vehicle_id", "timestamp", "ax_mean", "ax_std", "ax_rms", "ax_pxx_peak"])
    df = df.dropna(subset=["vehicle_id", "timestamp"])
    df = df.sort_values(["vehicle_id", "timestamp"])
    dfs = []
    for vid, g in df.groupby("vehicle_id"):
        g = g.set_index("timestamp").resample(f"{window_s}S").agg({
            "ax": ["mean", "std", lambda x: np.sqrt(np.mean(np.square(x)))],
        })
        g.columns = ["ax_mean", "ax_std", "ax_rms"]
        g = g.reset_index()
        # 频域特征（简单示例：功率谱峰值频率）
        ax_series = df[df["vehicle_id"] == vid].dropna(subset=["ax"])
        if len(ax_series) > 16:
            fs = 30  # 约定采样率（示例）
            f, pxx = signal.periodogram(ax_series["ax"], fs=fs)
            peak_f = f[np.argmax(pxx)] if len(pxx) else np.nan
            g["ax_pxx_peak"] = peak_f
        else:
            g["ax_pxx_peak"] = np.nan
        g["vehicle_id"] = vid
        dfs.append(g)
    return pd.concat(dfs, ignore_index=True)


def aggregate_features(dfs: dict) -> pd.DataFrame:
    # 电池特征：均值、斜率、低电次数
    b = dfs["battery"].copy()
    b = b.sort_values(["vehicle_id", "timestamp"])
    b["low_soc"] = (b["soc_pct"] < 20).astype(int)
    b_features = b.groupby("vehicle_id").agg({
        "soc_pct": ["mean", "std", "min", "max"],
        "low_soc": "sum",
    })
    b_features.columns = ["soc_mean", "soc_std", "soc_min", "soc_max", "low_soc_cnt"]

    # GPS特征：停留占比（位置未变）
    g = dfs["gps"].copy()
    g = g.sort_values(["vehicle_id", "timestamp"])
    g["stuck"] = ((g["lat"].diff().abs() < 1e-4) & (g["lon"].diff().abs() < 1e-4)).astype(int)
    g_features = g.groupby("vehicle_id").agg({"stuck": "mean"}).rename(columns={"stuck": "stuck_ratio"})

    # 开锁失败率
    u = dfs["unlock"].copy()
    u_features = u.groupby("vehicle_id").agg({"success": "mean"}).rename(columns={"success": "unlock_success_rate"})

    # 用户上报 & 历史故障计数
    rep = dfs["user_reports"].groupby("vehicle_id").size().rename("user_reports_cnt") if not dfs["user_reports"].empty else pd.Series(dtype=int)
    faults = dfs["faults"].groupby("vehicle_id").size().rename("fault_cnt") if not dfs["faults"].empty else pd.Series(dtype=int)

    # IMU特征（时域+频域）
    imu_feat = imu_stats(dfs["imu"]) if not dfs["imu"].empty else pd.DataFrame()
    imu_agg = imu_feat.groupby("vehicle_id").agg({
        "ax_mean": "mean",
        "ax_std": "mean",
        "ax_rms": "mean",
        "ax_pxx_peak": "mean",
    }) if not imu_feat.empty else pd.DataFrame()

    # 合并
    feats = b_features.join([g_features, u_features, rep, faults, imu_agg], how="left")
    feats = feats.reset_index().rename(columns={"index": "vehicle_id"})
    return feats


def split_sets(df: pd.DataFrame, train_ratio=0.7, val_ratio=0.15):
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = df.iloc[:n_train]
    val = df.iloc[n_train:n_train + n_val]
    test = df.iloc[n_train + n_val:]
    return train, val, test


def main():
    parser = argparse.ArgumentParser(description="Clean raw data and extract features")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    dfs = load_raw(args.raw)
    dfs["battery"] = clean_battery(dfs["battery"])
    dfs["gps"] = clean_gps(dfs["gps"])
    dfs["unlock"] = clean_unlock(dfs["unlock"])

    feats = aggregate_features(dfs)
    args.out.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(args.out / "feature_table.parquet", index=False)

    train, val, test = split_sets(feats)
    train.to_parquet(args.out / "train.parquet", index=False)
    val.to_parquet(args.out / "val.parquet", index=False)
    test.to_parquet(args.out / "test.parquet", index=False)

    print(f"Saved features to {args.out}")


if __name__ == "__main__":
    main()
