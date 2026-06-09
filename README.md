油井/
├── .gitignore
├── 接口规范.md                         ← 全员必读
├── 使用说明.md                         ← 快速使用指南
├── app.py                              ← 第6人　Streamlit界面 (骨架)
├── train_and_test.py                   ← 旧版　完整训练测试 (历史)
├── 1780836142169-测井曲线重构需求.docx   ← 需求文档
├── 第2人交付_樊俊杰.zip               ← 最终交付压缩包
├── src/
│   ├── data_preprocess.py              ← 第2人　数据预处理 (已完成 ✅)
│   ├── baseline_rf.py                  ← 第3人　Random Forest 基线 (骨架)
│   ├── train_lstm.py                   ← 第4人　LSTM 主模型 (骨架)
│   └── evaluate.py                     ← 第5人　统一评价 (骨架)
├── models/
│   ├── scaler_X.pkl                    ← 第2人　特征归一化器
│   └── scaler_y.pkl                    ← 第2人　标签归一化器
├── results/
│   ├── data_stats.csv                  ← 第2人　数据统计表
│   └── figures/                        ← 第5人　输出图表 (待填)
├── output/                             ← 旧版输出 (历史参考)
├── 1780836142179-数据/                  ← 原始数据
│   └── 数据/
│       ├── 训练集文件夹/ (16口井)
│       └── 测试集文件夹/ (5口井)
└── 1780836142173-代码实例/              ← 参考代码
