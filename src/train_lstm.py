# -*- coding: utf-8 -*-
"""
测井曲线重构 —— LSTM 主模型（第4人）
文件名: src/train_lstm.py

任务: 训练 LSTM 预测 CNL 曲线，保存模型到 models/lstm_model.pth。
数据来自第2人的 get_train_data() 返回的 X_3d / y_3d（3D 序列数据）。

使用方法:
  from src.data_preprocess import get_train_data
  train = get_train_data("训练集文件夹路径")
  model, history = train_lstm(train["X_3d"], train["y_3d"])

作者: ________ (请填名字)
日期: 2026-06
"""

import numpy as np
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

SEED         = 2020
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE   = 5
HIDDEN_SIZE  = 128
NUM_LAYERS   = 3
DROPOUT_RATE = 0.3
OUTPUT_SIZE  = 1
NUM_EPOCHS   = 150
LR           = 0.001
BATCH_SIZE   = 256
PATIENCE     = 25
MODEL_PATH   = "models/lstm_model.pth"


class LSTMModel(nn.Module):
    """
    LSTM(input=5, hidden=128, layers=3, batch_first=True, dropout=0.3)
    -> Dropout(0.3)
    -> Linear(128, 64) -> ReLU -> Dropout(0.3)
    -> Linear(64, 1)
    """
    def __init__(self, input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE,
                 num_layers=NUM_LAYERS, output_size=OUTPUT_SIZE,
                 dropout_rate=DROPOUT_RATE):
        super(LSTMModel, self).__init__()
        # TODO: 定义网络层
        raise NotImplementedError("TODO: 实现 __init__")

    def forward(self, x):
        # TODO: 实现前向传播
        raise NotImplementedError("TODO: 实现 forward")


def train_lstm(X_3d: np.ndarray, y_3d: np.ndarray) -> tuple:
    """
    训练 LSTM 模型。
    输入: X_3d [N,30,5], y_3d [N,1]（归一化后）
    训练配置: Adam(lr=0.001), MSELoss, batch=256, epochs=150,
             EarlyStopping(patience=25), ReduceLROnPlateau, grad_clip(1.0),
             划分 0.85/0.10/0.05
    返回: (model, {"train_losses":[...], "val_losses":[...]})
    """
    # TODO: 实现完整训练流程
    raise NotImplementedError("TODO: 请实现 train_lstm")


def predict_lstm(model, X_3d: np.ndarray) -> np.ndarray:
    """
    预测（归一化尺度）。
    输入: X_3d [n,30,5]（归一化后）
    返回: y_pred [n,1]（归一化尺度）
    """
    # TODO: 实现预测逻辑
    raise NotImplementedError("TODO: 请实现 predict_lstm")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data_preprocess import get_train_data

    BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR  = os.path.join(BASE_DIR, "1780836142179-数据", "数据")
    TRAIN_DIR = os.path.join(DATA_DIR, "训练集文件夹")

    train = get_train_data(TRAIN_DIR)
    print(f"X_3d: {train['X_3d'].shape}, y_3d: {train['y_3d'].shape}")
    model, history = train_lstm(train["X_3d"], train["y_3d"])
    print(f"训练完成, final train loss: {history['train_losses'][-1]:.6f}")
    print("LSTM 模块测试通过!")
