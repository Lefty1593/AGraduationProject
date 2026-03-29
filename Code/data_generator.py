import argparse
import csv
import math
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any

# Deterministic-ish randomness with jitter
RNG = random.Random()

VEHICLE_STATUSES = ["available", "in_use", "maintenance", "charging"]
UNLOCK_FAILURES = ["battery_low", "comm_timeout", "hardware_fault", "unknown"]
FAULT_TYPES = ["brake", "tire", "lock", "battery", "electronics", "frame", "other"]
TASK_STATUSES = ["open", "in_progress", "done"]


""" 
数据生成器，用于模拟车辆数据。
使用方法：
  - 生成原始+清洗对比：python data_generator.py --output data --vehicles 10 --days 7 --seed 123 --mode both
  - 仅原始（默认）：--mode raw
  - 仅干净：--mode clean
"""

def daterange(start: datetime, days: int):
    """从起始日期开始生成连续的天数迭代器。"""
    for i in range(days):
        yield start + timedelta(days=i)


def weighted_choice(choices):
    """基于权重从 (item, weight) 对中随机选取一个元素。"""
    items, weights = zip(*choices)
    return RNG.choices(items, weights=weights, k=1)[0]


def inject_missing(value, p=0.0):
    """以概率 p 将值替换为 None，用于模拟缺失值。"""
    return None if RNG.random() < p else value


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]):
    """写入 CSV 文件（自动创建父目录并包含表头）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------- Clean data generation (unchanged baseline) ----------------------

def gen_unlock_logs(vid, day, rows, failure_rate=0.05):
    """生成较为干净的开/关锁记录，少量失败概率。"""
    attempts = RNG.randint(8, 20)
    for _ in range(attempts):
        ts = day + timedelta(minutes=RNG.randint(0, 24 * 60 - 1))
        ok = RNG.random() > failure_rate
        fail_reason = None if ok else weighted_choice(
            [("battery_low", 0.4), ("comm_timeout", 0.3), ("hardware_fault", 0.2), ("unknown", 0.1)]
        )
        rows.append({
            "vehicle_id": vid,
            "timestamp": ts.isoformat(),
            "action": "unlock",
            "success": ok,
            "failure_reason": fail_reason,
        })
        if ok:
            lock_ts = ts + timedelta(minutes=RNG.randint(5, 40))
            rows.append({
                "vehicle_id": vid,
                "timestamp": lock_ts.isoformat(),
                "action": "lock",
                "success": True,
                "failure_reason": None,
            })


def gen_gps_traces(vid, day, rows, base_lat, base_lon):
    """生成较干净的 GPS 轨迹，围绕基准点小幅随机游走。"""
    points = RNG.randint(12, 36)
    lat, lon = base_lat, base_lon
    for _ in range(points):
        ts = day + timedelta(minutes=RNG.randint(0, 24 * 60 - 1))
        move = RNG.random() < 0.6
        if move:
            lat += RNG.uniform(-0.002, 0.002)
            lon += RNG.uniform(-0.002, 0.002)
        rows.append({
            "vehicle_id": vid,
            "timestamp": ts.isoformat(),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
        })


def gen_battery(vid, day, rows, start_soc):
    """生成电池 SOC/电压曲线，偶尔触发充电回升。"""
    soc = start_soc
    voltage_base = 48.0
    samples = RNG.randint(24, 48)
    for _ in range(samples):
        ts = day + timedelta(minutes=RNG.randint(0, 24 * 60 - 1))
        drain = RNG.uniform(0.1, 1.2)
        soc = max(0, soc - drain)
        if soc < 15 and RNG.random() < 0.3:
            soc = RNG.uniform(75, 100)
        voltage = voltage_base * (0.9 + soc / 120)
        rows.append({
            "vehicle_id": vid,
            "timestamp": ts.isoformat(),
            "soc_pct": round(soc, 2),
            "voltage": round(voltage, 2),
        })
    return soc


def gen_imu_events(vid, day, rows):
    """生成少量 IMU 事件（倾斜/振动）。"""
    events = RNG.randint(0, 4)
    for _ in range(events):
        ts = day + timedelta(minutes=RNG.randint(0, 24 * 60 - 1))
        event_type = weighted_choice([("tilt", 0.5), ("vibration", 0.5)])
        magnitude = RNG.uniform(0.3, 1.0)
        rows.append({
            "vehicle_id": vid,
            "timestamp": ts.isoformat(),
            "event": event_type,
            "magnitude": round(magnitude, 2),
        })


def gen_user_reports(vid, day, rows):
    """小概率生成用户上报的故障标签。"""
    if RNG.random() < 0.08:
        ts = day + timedelta(minutes=RNG.randint(0, 24 * 60 - 1))
        fault = weighted_choice([(f, 1) for f in FAULT_TYPES])
        rows.append({
            "vehicle_id": vid,
            "timestamp": ts.isoformat(),
            "fault_label": fault,
            "note": "用户上报故障",
        })


def gen_fault_history(vid, day, rows, maintenance_rows):
    """生成低概率的历史故障记录，并派生产生维修记录。"""
    if RNG.random() < 0.05:
        ts = day + timedelta(minutes=RNG.randint(0, 24 * 60 - 1))
        fault = weighted_choice([(f, 1) for f in FAULT_TYPES])
        rows.append({
            "vehicle_id": vid,
            "timestamp": ts.isoformat(),
            "fault_type": fault,
            "severity": RNG.choice(["low", "medium", "high"]),
        })
        m_ts = ts + timedelta(hours=RNG.randint(2, 24))
        maintenance_rows.append({
            "vehicle_id": vid,
            "timestamp": m_ts.isoformat(),
            "action": "repair",
            "fault_type": fault,
            "status": weighted_choice([(s, 1) for s in TASK_STATUSES]),
            "note": "历史维修记录",
        })


def generate_clean(output_dir: Path, vehicle_count: int, days: int, seed: int):
    RNG.seed(seed)
    start_day = datetime.now() - timedelta(days=days)
    unlock_rows: List[Dict[str, Any]] = []
    gps_rows: List[Dict[str, Any]] = []
    battery_rows: List[Dict[str, Any]] = []
    imu_rows: List[Dict[str, Any]] = []
    user_rows: List[Dict[str, Any]] = []
    fault_rows: List[Dict[str, Any]] = []
    maintenance_rows: List[Dict[str, Any]] = []

    for vid in range(1, vehicle_count + 1):
        base_lat = 31.23 + RNG.uniform(-0.02, 0.02)
        base_lon = 121.47 + RNG.uniform(-0.02, 0.02)
        soc = RNG.uniform(60, 100)
        for day in daterange(start_day, days):
            gen_unlock_logs(vid, day, unlock_rows)
            gen_gps_traces(vid, day, gps_rows, base_lat, base_lon)
            soc = gen_battery(vid, day, battery_rows, soc)
            gen_imu_events(vid, day, imu_rows)
            gen_user_reports(vid, day, user_rows)
            gen_fault_history(vid, day, fault_rows, maintenance_rows)

    write_csv(output_dir / "unlock_logs.csv", ["vehicle_id", "timestamp", "action", "success", "failure_reason"], unlock_rows)
    write_csv(output_dir / "gps_traces.csv", ["vehicle_id", "timestamp", "lat", "lon"], gps_rows)
    write_csv(output_dir / "battery.csv", ["vehicle_id", "timestamp", "soc_pct", "voltage"], battery_rows)
    write_csv(output_dir / "imu_events.csv", ["vehicle_id", "timestamp", "event", "magnitude"], imu_rows)
    write_csv(output_dir / "user_reports.csv", ["vehicle_id", "timestamp", "fault_label", "note"], user_rows)
    write_csv(output_dir / "fault_history.csv", ["vehicle_id", "timestamp", "fault_type", "severity"], fault_rows)
    write_csv(output_dir / "maintenance_records.csv", ["vehicle_id", "timestamp", "action", "fault_type", "status", "note"], maintenance_rows)


# ---------------------- Raw/noisy data generation for cleaning/feature work ----------------------

def gen_raw_unlock_logs(vid, day, rows, failure_rate=0.08):
    """生成含噪声的开/关锁日志：失败率更高，偶发跨车与重复记录。"""
    attempts = RNG.randint(10, 24)
    for _ in range(attempts):
        ts = day + timedelta(seconds=RNG.randint(0, 24 * 3600 - 1))
        ok = RNG.random() > failure_rate
        fail_reason = None if ok else weighted_choice([(r, 1) for r in UNLOCK_FAILURES])
        maybe_wrong_vid = vid if RNG.random() > 0.01 else RNG.randint(vid, vid + 3)  # 偶发跨车混入
        rows.append({
            "vehicle_id": maybe_wrong_vid,
            "timestamp": ts.isoformat(),
            "action": weighted_choice([("unlock", 0.8), ("lock", 0.2)]),
            "success": ok,
            "failure_reason": fail_reason,
        })
        # 偶发重复
        if RNG.random() < 0.03:
            rows.append(rows[-1].copy())


def gen_raw_gps(vid, day, rows, base_lat, base_lon):
    points = RNG.randint(20, 60)
    lat, lon = base_lat, base_lon
    for _ in range(points):
        ts = day + timedelta(seconds=RNG.randint(0, 24 * 3600 - 1))
        move = RNG.random() < 0.65
        if move:
            lat += RNG.uniform(-0.003, 0.003)
            lon += RNG.uniform(-0.003, 0.003)
        this_lat = inject_missing(round(lat, 6), 0.03)
        this_lon = inject_missing(round(lon, 6), 0.03)
        rows.append({
            "vehicle_id": vid,
            "timestamp": ts.isoformat(),
            "lat": this_lat,
            "lon": this_lon,
        })
        if RNG.random() < 0.02:
            rows.append(rows[-1].copy())  # duplicate
    RNG.shuffle(rows)


def gen_raw_battery(vid, day, rows, start_soc):
    soc = start_soc
    voltage_base = 48.0
    samples = RNG.randint(36, 72)
    for _ in range(samples):
        ts = day + timedelta(seconds=RNG.randint(0, 24 * 3600 - 1))
        drain = RNG.uniform(0.05, 1.5)
        soc = max(0, soc - drain)
        if soc < 12 and RNG.random() < 0.4:
            soc = RNG.uniform(70, 100)
        voltage = voltage_base * (0.9 + soc / 120)
        # anomalies
        if RNG.random() < 0.02:
            voltage *= 10  # 单位异常
        if RNG.random() < 0.02:
            soc = soc * 1.5  # 异常过高
        voltage = inject_missing(round(voltage, 2), 0.03)
        soc_val = inject_missing(round(soc, 2), 0.03)
        rows.append({
            "vehicle_id": vid,
            "timestamp": ts.isoformat(),
            "soc_pct": soc_val,
            "voltage": voltage,
        })
        # spike
        if RNG.random() < 0.01:
            rows.append({
                "vehicle_id": vid,
                "timestamp": (ts + timedelta(seconds=1)).isoformat(),
                "soc_pct": soc_val,
                "voltage": round(voltage_base * 2, 2),
            })
    return soc


def gen_raw_imu(vid, day, rows):
    # generate bursts of high-frequency IMU data with noise/spikes/drift
    bursts = RNG.randint(1, 3)
    for _ in range(bursts):
        rate = RNG.randint(20, 50)  # Hz
        duration_s = RNG.randint(5, 12)
        samples = rate * duration_s
        start_ts = day + timedelta(seconds=RNG.randint(0, 24 * 3600 - duration_s - 1))
        drift = RNG.uniform(-0.02, 0.02)
        for i in range(samples):
            t = start_ts + timedelta(seconds=i / rate)
            base = 0.3 + 0.4 * math.sin(2 * math.pi * 0.5 * i / rate)  # low-freq sway
            high = 0.05 * math.sin(2 * math.pi * 6 * i / rate)  # higher freq vibration
            spike = 0
            if RNG.random() < 0.002:
                spike = RNG.uniform(2.5, 5.0)
            ax = base + high + spike + drift + RNG.uniform(-0.05, 0.05)
            ay = base * 0.6 + high * 0.5 + RNG.uniform(-0.05, 0.05)
            az = 1.0 + drift + RNG.uniform(-0.02, 0.02)
            gx = RNG.uniform(-0.2, 0.2)
            gy = RNG.uniform(-0.2, 0.2)
            gz = RNG.uniform(-0.2, 0.2)
            # missing or saturation
            if RNG.random() < 0.01:
                ax = None
            if RNG.random() < 0.01:
                ay = None
            if RNG.random() < 0.01:
                az = min(max(az, -4), 4)
            rows.append({
                "vehicle_id": vid,
                "timestamp": t.isoformat(),
                "ax": round(ax, 4) if ax is not None else None,
                "ay": round(ay, 4) if ay is not None else None,
                "az": round(az, 4) if az is not None else None,
                "gx": round(gx, 4),
                "gy": round(gy, 4),
                "gz": round(gz, 4),
            })
    RNG.shuffle(rows)


def gen_raw_user_reports(vid, day, rows):
    if RNG.random() < 0.1:
        ts = day + timedelta(seconds=RNG.randint(0, 24 * 3600 - 1))
        fault = weighted_choice([(f, 1) for f in FAULT_TYPES])
        rows.append({
            "vehicle_id": vid,
            "timestamp": ts.isoformat(),
            "fault_label": fault,
            "note": "用户上报故障",
        })
        if RNG.random() < 0.05:
            rows.append(rows[-1].copy())  # duplicate


def gen_raw_fault_history(vid, day, rows, maintenance_rows):
    if RNG.random() < 0.07:
        ts = day + timedelta(seconds=RNG.randint(0, 24 * 3600 - 1))
        fault = weighted_choice([(f, 1) for f in FAULT_TYPES])
        rows.append({
            "vehicle_id": vid,
            "timestamp": ts.isoformat(),
            "fault_type": fault,
            "severity": RNG.choice(["low", "medium", "high"]),
        })
        m_ts = ts + timedelta(hours=RNG.randint(1, 24))
        maintenance_rows.append({
            "vehicle_id": vid,
            "timestamp": m_ts.isoformat(),
            "action": "repair",
            "fault_type": fault,
            "status": weighted_choice([(s, 1) for s in TASK_STATUSES]),
            "note": "历史维修记录",
        })


def generate_raw(output_dir: Path, vehicle_count: int, days: int, seed: int):
    RNG.seed(seed)
    start_day = datetime.now() - timedelta(days=days)
    unlock_rows: List[Dict[str, Any]] = []
    gps_rows: List[Dict[str, Any]] = []
    battery_rows: List[Dict[str, Any]] = []
    imu_rows: List[Dict[str, Any]] = []
    user_rows: List[Dict[str, Any]] = []
    fault_rows: List[Dict[str, Any]] = []
    maintenance_rows: List[Dict[str, Any]] = []

    for vid in range(1, vehicle_count + 1):
        base_lat = 31.23 + RNG.uniform(-0.02, 0.02)
        base_lon = 121.47 + RNG.uniform(-0.02, 0.02)
        soc = RNG.uniform(60, 100)
        for day in daterange(start_day, days):
            gen_raw_unlock_logs(vid, day, unlock_rows)
            gen_raw_gps(vid, day, gps_rows, base_lat, base_lon)
            soc = gen_raw_battery(vid, day, battery_rows, soc)
            gen_raw_imu(vid, day, imu_rows)
            gen_raw_user_reports(vid, day, user_rows)
            gen_raw_fault_history(vid, day, fault_rows, maintenance_rows)

    RNG.shuffle(unlock_rows)
    RNG.shuffle(gps_rows)
    RNG.shuffle(battery_rows)
    RNG.shuffle(imu_rows)

    write_csv(output_dir / "raw_unlock_logs.csv", ["vehicle_id", "timestamp", "action", "success", "failure_reason"], unlock_rows)
    write_csv(output_dir / "raw_gps.csv", ["vehicle_id", "timestamp", "lat", "lon"], gps_rows)
    write_csv(output_dir / "raw_battery.csv", ["vehicle_id", "timestamp", "soc_pct", "voltage"], battery_rows)
    write_csv(output_dir / "raw_imu.csv", ["vehicle_id", "timestamp", "ax", "ay", "az", "gx", "gy", "gz"], imu_rows)
    write_csv(output_dir / "raw_user_reports.csv", ["vehicle_id", "timestamp", "fault_label", "note"], user_rows)
    write_csv(output_dir / "raw_fault_history.csv", ["vehicle_id", "timestamp", "fault_type", "severity"], fault_rows)
    write_csv(output_dir / "raw_maintenance_records.csv", ["vehicle_id", "timestamp", "action", "fault_type", "status", "note"], maintenance_rows)


# ---------------------- CLI ----------------------

def main():
    parser = argparse.ArgumentParser(description="Generate simulated shared-bike telemetry and maintenance data")
    parser.add_argument("--output", type=Path, default=Path("data"), help="Output directory for CSVs")
    parser.add_argument("--vehicles", type=int, default=20, help="Number of vehicles")
    parser.add_argument("--days", type=int, default=14, help="Number of past days to simulate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--mode", choices=["clean", "raw", "both"], default="raw", help="Generate clean, raw noisy data, or both")
    args = parser.parse_args()

    if args.mode in ("clean", "both"):
        generate_clean(args.output if args.mode == "clean" else args.output / "clean", args.vehicles, args.days, args.seed)
    if args.mode in ("raw", "both"):
        generate_raw(args.output if args.mode == "raw" else args.output / "raw", args.vehicles, args.days, args.seed)

    print(f"Generated data in {args.output.resolve()} (mode={args.mode})")


if __name__ == "__main__":
    main()
