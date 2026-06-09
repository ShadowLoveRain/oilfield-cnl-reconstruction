# -*- coding: utf-8 -*-
"""
测井曲线重构 —— 数据预处理模块（第2人）
文件名: src/data_preprocess.py

功能:
  - 读取单口井 CSV 并清洗（去单位行、-9999、超范围值、NaN）
  - log10 变换（GR / RT / RXO）
  - 滑动窗口构造 LSTM 序列
  - 训练集 / 测试集统一入口，返回标准化 dict
  - 导出数据统计表

对接约定：
  第3人(Baseline) → get_train_data() 返回 X_2d / y_2d
  第4人(LSTM)     → get_train_data() 返回 X_3d / y_3d
  第5人(评价)     → get_test_data() + scaler
  第6人(界面)     → get_test_data() + joblib.load("models/scaler_X.pkl")

作者: 樊俊杰 (2026-06-09)
版本: v2.1
"""

import pandas as pd
import numpy as np
import glob
import os
import joblib
from sklearn.preprocessing import MinMaxScaler

# ============================================================
# 全局配置（与接口规范文档一致）
# ============================================================
FEATURE_COLS = ["AC", "DEN", "GR", "RT", "RXO"]  # 5 个输入特征（不含 CAL）
LABEL_COL    = "CNL"                                # 预测目标
TIME_STEPS   = 30                                   # LSTM 滑动窗口大小
SEED         = 2020                                  # 随机种子

VALID_RANGES = {
    "AC":  (33, 180),
    "CNL": (-5, 50),
    "DEN": (1.5, 3.01),
    "GR":  (3, None),
    "RT":  (1, None),
    "RXO": (1, None),
}


# ============================================================
# 函数 1: 单井清洗
# ============================================================
def load_and_clean(csv_path: str) -> pd.DataFrame:
    """
    读取单个井 CSV，完成清洗，返回干净 DataFrame。

    清洗步骤:
      1. 跳过第 1 行（单位行 iloc[0]）
      2. 删除所有含 -9999 的行
      3. 按 VALID_RANGES 过滤超范围值
      4. 删除含 NaN 的行
      5. 重置索引

    参数:
      csv_path: CSV 文件路径（一口井）

    返回:
      DataFrame，保留原始全部列
    """
    data = pd.read_csv(csv_path)
    data = data.iloc[1:].copy()                # 跳过单位行
    data = data.reset_index(drop=True)

    all_cols = ["AC", "CAL", "CNL", "DEN", "GR", "RT", "RXO"]
    for col in all_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=all_cols)

    for col in all_cols:
        data = data[data[col] != -9999]

    data = data[(data["AC"]  >= 33)  & (data["AC"]  <= 180)]
    data = data[(data["CNL"] >= -5)  & (data["CNL"] <= 50)]
    data = data[(data["DEN"] >= 1.5) & (data["DEN"] <= 3.01)]
    data = data[data["GR"]  > 3]
    data = data[data["RT"]  > 1]
    data = data[data["RXO"] > 1]

    data = data.reset_index(drop=True)
    return data


# ============================================================
# 函数 2: log10 变换
# ============================================================
def log_transform(data: np.ndarray) -> np.ndarray:
    """
    对 GR(idx=2), RT(idx=3), RXO(idx=4) 做 log10 变换。

    参数:
      data: shape [N, 5]，列序 = AC, DEN, GR, RT, RXO

    返回:
      shape [N, 5]，GR/RT/RXO 三列已 log10 变换
    """
    data = data.copy()
    for col_idx in [2, 3, 4]:  # GR, RT, RXO
        data[:, col_idx] = np.where(
            data[:, col_idx] <= 0, 1e-9, data[:, col_idx]
        )
        data[:, col_idx] = np.log10(data[:, col_idx])
    return data


# ============================================================
# 函数 3: 滑动窗口
# ============================================================
def create_sequences(X: np.ndarray, y: np.ndarray,
                     time_steps: int = TIME_STEPS) -> tuple:
    """
    滑动窗口生成 LSTM 三维输入序列。

    参数:
      X: shape [N, 5]（已归一化）
      y: shape [N, 1]（已归一化）
      time_steps: 窗口大小，默认 30

    返回:
      X_seq: shape [N - time_steps, time_steps, 5]
      y_seq: shape [N - time_steps, 1]
    """
    X_seq, y_seq = [], []
    for i in range(0, len(X) - time_steps, 1):
        X_seq.append(X[i : i + time_steps])
        y_seq.append(y[i + time_steps])
    return np.array(X_seq), np.array(y_seq)


# ============================================================
# 函数 4: 训练数据主入口
# ============================================================
def get_train_data(train_dir: str) -> dict:
    """
    加载全部训练集 CSV -> 清洗 -> log -> 归一化 -> 构造 2D/3D 数据。

    参数:
      train_dir: 训练集文件夹路径

    返回:
      {
        "X_2d":     np.ndarray [N, 5],
        "y_2d":     np.ndarray [N, 1],
        "X_3d":     np.ndarray [N-30, 30, 5],
        "y_3d":     np.ndarray [N-30, 1],
        "scaler_X": MinMaxScaler (已fit),
        "scaler_y": MinMaxScaler (已fit),
        "n_wells":  int,
        "well_info": list[dict],
      }
    """
    csv_files = sorted(glob.glob(os.path.join(train_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"未找到 CSV 文件: {train_dir}")

    all_features = []
    all_labels   = []
    well_info    = []

    for f in csv_files:
        try:
            data = load_and_clean(f)
        except Exception as e:
            well_info.append({"name": os.path.basename(f), "rows": 0, "status": f"读取失败: {e}"})
            continue

        if len(data) < TIME_STEPS + 10:
            well_info.append({"name": os.path.basename(f), "rows": len(data), "status": "跳过(数据量不足)"})
            continue

        feature_vals = data[FEATURE_COLS].values.astype(float)
        label_vals   = data[[LABEL_COL]].values.astype(float)
        feature_vals = log_transform(feature_vals)

        all_features.append(feature_vals)
        all_labels.append(label_vals)
        well_info.append({"name": os.path.basename(f), "rows": len(data), "status": "OK"})

    features_all = np.concatenate(all_features, axis=0)
    labels_all   = np.concatenate(all_labels,   axis=0)

    scaler_X = MinMaxScaler()
    scaler_X.fit(features_all)

    scaler_y = MinMaxScaler()
    scaler_y.fit(labels_all)

    X_norm = scaler_X.transform(features_all)
    y_norm = scaler_y.transform(labels_all)

    X_2d = X_norm
    y_2d = y_norm

    X_3d, y_3d = create_sequences(X_norm, y_norm, TIME_STEPS)

    model_dir = _get_models_dir()
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(scaler_X, os.path.join(model_dir, "scaler_X.pkl"))
    joblib.dump(scaler_y, os.path.join(model_dir, "scaler_y.pkl"))

    print(f"训练集: {len(csv_files)} 个文件, 有效井 {sum(1 for w in well_info if w['status'] == 'OK')} 口")
    print(f"X_2d: {X_2d.shape}  (-> Baseline)")
    print(f"X_3d: {X_3d.shape}  (-> LSTM, 窗口={TIME_STEPS})")
    print(f"Scaler -> {model_dir}/")

    return {
        "X_2d":      X_2d,
        "y_2d":      y_2d,
        "X_3d":      X_3d,
        "y_3d":      y_3d,
        "scaler_X":  scaler_X,
        "scaler_y":  scaler_y,
        "n_wells":   len(csv_files),
        "well_info": well_info,
    }


# ============================================================
# 函数 5: 测试数据主入口
# ============================================================
def get_test_data(csv_path: str, scaler_X, scaler_y) -> dict:
    """
    加载单口测试井，使用训练好的 scaler 做归一化。
    !! 只调 transform()，不调 fit() !!

    参数:
      csv_path: 单口测试井 CSV 路径
      scaler_X: 训练阶段 fit 好的 feature scaler
      scaler_y: 训练阶段 fit 好的 label scaler

    返回:
      {
        "X_2d":      np.ndarray [n, 5],
        "y_2d":      np.ndarray [n, 1],
        "X_3d":      np.ndarray [n-30, 30, 5],
        "y_3d":      np.ndarray [n-30, 1],
        "well_name": str,
        "raw_y_2d":  np.ndarray [n, 1],     # 原始标签，对齐 Baseline
        "raw_y_3d":  np.ndarray [n-30, 1],  # 原始标签，对齐 LSTM
        "depth_2d":  np.ndarray [n,],
        "depth_3d":  np.ndarray [n-30,],
      }
    """
    well_name = os.path.basename(csv_path) \
        .replace("_wire-cg.csv", "").replace(".csv", "")

    data = load_and_clean(csv_path)
    if len(data) < TIME_STEPS + 10:
        raise ValueError(f"井 {well_name}: 数据量不足 ({len(data)} 行 < {TIME_STEPS+10})")

    feature_vals = data[FEATURE_COLS].values.astype(float)
    label_vals   = data[[LABEL_COL]].values.astype(float)
    depth_vals   = data["Depth"].values.astype(float) if "Depth" in data.columns \
                   else np.arange(len(data))

    feature_vals = log_transform(feature_vals)

    X_norm = scaler_X.transform(feature_vals)
    y_norm = scaler_y.transform(label_vals)

    X_2d = X_norm
    y_2d = y_norm

    X_3d, y_3d = create_sequences(X_norm, y_norm, TIME_STEPS)

    raw_y_2d = label_vals.copy()
    depth_2d = depth_vals.copy()

    raw_y_3d = label_vals[TIME_STEPS:].copy()
    depth_3d = depth_vals[TIME_STEPS:].copy()

    print(f"井 {well_name}: 2D={X_2d.shape}, 3D={X_3d.shape}")

    return {
        "X_2d":      X_2d,
        "y_2d":      y_2d,
        "X_3d":      X_3d,
        "y_3d":      y_3d,
        "well_name": well_name,
        "raw_y_2d":  raw_y_2d,
        "raw_y_3d":  raw_y_3d,
        "depth_2d":  depth_2d,
        "depth_3d":  depth_3d,
    }


# ============================================================
# 辅助函数: 导出数据统计表
# ============================================================
def export_stats(train_dir: str, output_path: str = "results/data_stats.csv"):
    """遍历训练集+测试集，输出每口井的数据统计表。"""
    rows = []
    data_base = os.path.dirname(train_dir)
    test_dir  = os.path.join(data_base, "测试集文件夹")

    for split, folder in [("训练集", train_dir), ("测试集", test_dir)]:
        if not os.path.isdir(folder):
            continue
        for f in sorted(glob.glob(os.path.join(folder, "*.csv"))):
            well_name = os.path.basename(f)
            try:
                raw = pd.read_csv(f)
                raw_n = len(raw) - 1
                clean = load_and_clean(f)
                clean_n = len(clean)
                rate = clean_n / max(raw_n, 1) * 100
                stats = {"井名": well_name.replace("_wire-cg.csv", ""),
                         "类型": split, "原始行数": raw_n, "清洗后行数": clean_n,
                         "有效率%": round(rate, 1)}
                for col in ["AC", "DEN", "GR", "RT", "RXO", "CNL"]:
                    if col in clean.columns:
                        vals = pd.to_numeric(clean[col], errors="coerce").dropna()
                        stats[f"{col}_mean"] = round(vals.mean(), 3)
                        stats[f"{col}_std"]  = round(vals.std(), 3)
                rows.append(stats)
            except Exception as e:
                rows.append({"井名": well_name, "类型": split, "备注": str(e)})

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path) or "results", exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"数据统计表已保存至 {output_path}")
    return df


# ============================================================
# 内部工具
# ============================================================
def _get_models_dir():
    """获取 models/ 目录的绝对路径"""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


# ============================================================
# 自测入口
# ============================================================
if __name__ == "__main__":
    BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR  = os.path.join(BASE_DIR, "1780836142179-数据", "数据")
    TRAIN_DIR = os.path.join(DATA_DIR, "训练集文件夹")
    TEST_DIR  = os.path.join(DATA_DIR, "测试集文件夹")

    print("=" * 60)
    print("自测 1: 单井清洗")
    print("=" * 60)
    df = load_and_clean(os.path.join(TRAIN_DIR, "Ags120_wire-cg.csv"))
    print(f"列: {list(df.columns)}, 形状: {df.shape}")
    print(f"前3行:\n{df[['Depth','AC','DEN','GR','RT','RXO','CNL']].head(3)}\n")

    print("=" * 60)
    print("自测 2: 训练数据加载 + 生成 scaler")
    print("=" * 60)
    train = get_train_data(TRAIN_DIR)
    for k, v in train.items():
        if k == "well_info":
            ok = [w for w in v if w["status"] == "OK"]
            skip = [w for w in v if w["status"] != "OK"]
            print(f"  well_info: {len(ok)} OK, {len(skip)} 跳过")
        elif hasattr(v, "shape"):
            print(f"  {k}: shape={v.shape}")
        elif k in ("scaler_X", "scaler_y"):
            print(f"  {k}: {type(v).__name__}")
        else:
            print(f"  {k}: {v}")

    print("\n" + "=" * 60)
    print("自测 3: 测试数据加载（对齐验证）")
    print("=" * 60)
    test = get_test_data(os.path.join(TEST_DIR, "Ags1_wire-cg.csv"),
                         train["scaler_X"], train["scaler_y"])
    for k, v in test.items():
        if hasattr(v, "shape"):
            print(f"  {k}: shape={v.shape}")

    assert test["X_2d"].shape[0] == test["raw_y_2d"].shape[0], \
        "FAIL: Baseline X_2d 和 raw_y_2d 行数不一致!"
    assert test["X_3d"].shape[0] == test["raw_y_3d"].shape[0], \
        "FAIL: LSTM X_3d 和 raw_y_3d 行数不一致!"
    assert test["X_2d"].shape[0] - TIME_STEPS == test["X_3d"].shape[0], \
        "FAIL: 2D 和 3D 样本数差不是 TIME_STEPS!"
    print("[PASS] 对齐验证通过")

    print("\n" + "=" * 60)
    print("自测 4: 数据统计表")
    print("=" * 60)
    stats = export_stats(TRAIN_DIR, os.path.join(BASE_DIR, "results", "data_stats.csv"))
    print(stats.to_string(index=False))

    print("\n" + "=" * 60)
    print("*** 全部自测通过! ***")
    print("=" * 60)
