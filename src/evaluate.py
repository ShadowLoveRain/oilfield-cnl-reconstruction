# -*- coding: utf-8 -*-
"""
测井曲线重构 —— 统一评价模块（第5人）
文件名: src/evaluate.py

任务: 统一评价 RF 和 LSTM 在 5 口测试井上的表现，输出图表和汇总表。

前置条件:
  - models/rf_model.pkl (第3人产出)
  - models/lstm_model.pth (第4人产出)
  - models/scaler_X.pkl, scaler_y.pkl (第2人产出)

作者: ________ (请填名字)
日期: 2026-06
"""

import numpy as np
import pandas as pd
import joblib
import os
import glob
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_preprocess import get_test_data
from baseline_rf import predict_rf
from train_lstm import LSTMModel, predict_lstm

plt.rcParams['font.sans-serif'] = ["SimHei"]
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "1780836142179-数据", "数据")
TEST_DIR    = os.path.join(DATA_DIR, "测试集文件夹")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
TIME_STEPS = 30


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算 R, R2, MAE, RMSE"""
    # TODO
    raise NotImplementedError("TODO: 实现 calc_metrics")


def evaluate_one_well(csv_path: str, rf_model, lstm_model,
                      scaler_X, scaler_y) -> dict:
    """对单口测试井分别用 RF 和 LSTM 预测，计算指标"""
    # TODO: step by step as interface doc says
    raise NotImplementedError("TODO: 实现 evaluate_one_well")


def plot_comparison(result: dict, save_path: str, n_show: int = 200):
    """画真实值 + RF预测 + LSTM预测三条线"""
    # TODO
    raise NotImplementedError("TODO: 实现 plot_comparison")


def generate_summary(all_results: list) -> pd.DataFrame:
    """汇总所有测试井结果，保存 CSV"""
    # TODO
    raise NotImplementedError("TODO: 实现 generate_summary")


def run_all_tests() -> pd.DataFrame:
    """主入口: 遍历测试集 -> 评价 -> 画图 -> 汇总"""
    # TODO
    raise NotImplementedError("TODO: 实现 run_all_tests")


if __name__ == "__main__":
    run_all_tests()
