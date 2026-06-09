# -*- coding: utf-8 -*-
"""
测井曲线重构 —— Random Forest 基线模型（第3人）
文件名: src/baseline_rf.py

任务: 用 RF 回归做 CNL 预测基线，与 LSTM 对比。
数据来自第2人的 get_train_data() 返回的 X_2d / y_2d（2D，不做序列）。

使用方法:
  from src.data_preprocess import get_train_data
  train = get_train_data("训练集文件夹路径")
  model = train_rf(train["X_2d"], train["y_2d"])
  pred  = predict_rf(model, X_test_2d, train["scaler_y"])

作者: ________ (请填名字)
日期: 2026-06
"""

import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor

SEED = 2020
MODEL_PATH = "models/rf_model.pkl"


def train_rf(X_train: np.ndarray, y_train: np.ndarray,
             n_estimators: int = 200, max_depth: int = 20):
    """
    训练 RandomForestRegressor。
    输入: X_train [N,5], y_train [N,1]（归一化后）
    返回: 训练好的模型
    """
    # TODO: 实现训练逻辑
    raise NotImplementedError("TODO: 请实现 train_rf")


def predict_rf(model, X_test: np.ndarray, scaler_y) -> np.ndarray:
    """
    预测 + 反归一化。
    输入: X_test [n,5] 归一化, scaler_y 第2人的label scaler
    返回: y_pred [n,] 1D array，真实 CNL 尺度
    """
    # TODO: 实现预测逻辑
    raise NotImplementedError("TODO: 请实现 predict_rf")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data_preprocess import get_train_data

    BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR  = os.path.join(BASE_DIR, "1780836142179-数据", "数据")
    TRAIN_DIR = os.path.join(DATA_DIR, "训练集文件夹")

    train = get_train_data(TRAIN_DIR)
    print(f"X_2d: {train['X_2d'].shape}, y_2d: {train['y_2d'].shape}")
    model = train_rf(train["X_2d"], train["y_2d"])
    pred = predict_rf(model, train["X_2d"][:100], train["scaler_y"])
    print(f"预测值范围: [{pred.min():.2f}, {pred.max():.2f}]")
    print("RF 基线测试通过!")
