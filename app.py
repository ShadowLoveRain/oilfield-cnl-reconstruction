# -*- coding: utf-8 -*-
"""
测井曲线重构 —— Streamlit 交互界面（第6人）
文件名: app.py

任务: 做可演示的 Web 界面，用户上传 CSV -> 预测 CNL -> 显示对比图。
启动: streamlit run app.py

依赖: models/scaler_X.pkl, scaler_y.pkl, models/lstm_model.pth, models/rf_model.pkl
      src/data_preprocess.py, src/train_lstm.py, src/baseline_rf.py

作者: ________ (请填名字)
日期: 2026-06
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import torch
import os
import sys
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from data_preprocess import get_test_data
from train_lstm import LSTMModel
from baseline_rf import predict_rf

plt.rcParams['font.sans-serif'] = ["SimHei"]
plt.rcParams['axes.unicode_minus'] = False

DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
TIME_STEPS = 30

st.set_page_config(page_title="测井曲线重构系统", layout="wide")
st.title("测井曲线重构系统")
st.markdown("—— 基于 LSTM 的 CNL 曲线预测")

# ============================================================
# 加载模型 (缓存)
# ============================================================
@st.cache_resource
def load_models():
    # TODO: 加载 scaler_X, scaler_y, lstm, rf (可选)
    raise NotImplementedError("TODO: 实现 load_models (参考接口规范模块5)")


# ============================================================
# 侧栏
# ============================================================
st.sidebar.header("操作面板")
uploaded_file = st.sidebar.file_uploader("上传测试井 CSV 文件", type=["csv"])
model_choice  = st.sidebar.selectbox("选择模型", ["LSTM", "Random Forest", "两者对比"])
run_button    = st.sidebar.button("开始重构", type="primary")

# ============================================================
# 主区域
# ============================================================
if uploaded_file is None:
    st.info("请先在左侧上传一个测试井 CSV 文件（如 Ags1_wire-cg.csv）")
    st.markdown("""
    ### 系统说明
    - **目标**: 用 AC, DEN, GR, RT, RXO 五条测井曲线预测 CNL（补偿中子）
    - **模型**: LSTM（序列建模）+ Random Forest（基线对比）
    - **指标**: 皮尔逊相关系数 R（主要）、R²、MAE、RMSE
    - **数据要求**: CSV 需包含 AC, DEN, GR, RT, RXO, CNL 列
    """)
else:
    st.subheader("数据预览")
    raw_df = pd.read_csv(uploaded_file)
    st.dataframe(raw_df.head(100))

    if run_button:
        # TODO: 实现预测流程
        # 1. 保存上传文件到临时路径
        # 2. 调用 load_models()
        # 3. 调用 get_test_data()
        # 4. 根据 model_choice 预测
        # 5. st.metric 显示指标
        # 6. st.pyplot 画对比图
        # 7. st.download_button 下载预测 CSV
        st.warning("TODO: 预测逻辑待实现 (参考接口规范模块5)")
