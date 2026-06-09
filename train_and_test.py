# -*- coding: utf-8 -*-
"""
测井曲线重构实验 —— LSTM模型完整训练与测试
任务：用 AC, CAL, GR, DEN, RT, RXO 预测 CNL 曲线
指标：R (皮尔逊相关系数)、R2、MAE、RMSE，其中 R 为最主要指标
"""

import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
from torch import nn, optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
import os, random, glob, warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ["SimHei"]
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 全局配置
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

SEED = 2020
np.random.seed(SEED)
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

# 路径配置
BASE_DIR = r"C:\Users\fjj\Desktop\禁忌力量\油田实验"
DATA_DIR = os.path.join(BASE_DIR, "1780836142179-数据", "数据")
TRAIN_DIR = os.path.join(DATA_DIR, "训练集文件夹")
TEST_DIR  = os.path.join(DATA_DIR, "测试集文件夹")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 特征配置 - 按需求文档可去掉CAL、DEN
USE_CAL_DEN = True  # True=用全部6个特征, False=去掉CAL,DEN只用4个
if USE_CAL_DEN:
    FEATURE_COLS = ["AC", "CAL", "GR", "DEN", "RT", "RXO"]
else:
    FEATURE_COLS = ["AC", "GR", "RT", "RXO"]

LABEL_COL = "CNL"
INPUT_SIZE = len(FEATURE_COLS)

# 超参数
TIME_STEPS = 30        # 滑动窗口大小
STEP = 1               # 滑动窗口步长
HIDDEN_SIZE = 128      # 隐藏层维度
NUM_LAYERS = 3         # LSTM层数
DROPOUT_RATE = 0.3     # Dropout率
OUTPUT_SIZE = 1        # 输出维度
NUM_EPOCHS = 150       # 训练轮数
LR = 0.001             # 学习率
BATCH_SIZE = 256       # 批次大小

# 数据正常范围（来自需求文档）
VALID_RANGES = {
    "AC": (33, 180),
    "CAL": (0, None),        # > 0
    "CNL": (-5, 50),
    "DEN": (1.5, 3.01),
    "GR": (3, None),         # > 3
    "RT": (1, None),         # > 1
    "RXO": (1, None),        # > 1
}

print(f"Features: {FEATURE_COLS} ({INPUT_SIZE} features)")
print(f"Use CAL/DEN: {USE_CAL_DEN}")

# ============================================================
# 数据预处理
# ============================================================
def pre_data(data_path):
    """读取CSV并做基本清洗：跳过单位行、去除-9999、按有效范围过滤"""
    data = pd.read_csv(data_path)
    # 跳过第1行（单位行）
    data = data.iloc[1:].copy()
    # 重置索引
    data = data.reset_index(drop=True)
    # 需要处理的数值列
    numeric_cols = ["AC", "CAL", "CNL", "DEN", "GR", "RT", "RXO"]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    # 删除包含NaN的行
    data = data.dropna(subset=numeric_cols)

    # 删除 -9999 无效值行
    for col in numeric_cols:
        data = data[data[col] != -9999]

    # 按有效范围过滤
    data = data[(data["AC"] >= 33) & (data["AC"] <= 180)]
    data = data[data["CAL"] > 0]
    data = data[(data["CNL"] >= -5) & (data["CNL"] <= 50)]
    data = data[(data["DEN"] >= 1.5) & (data["DEN"] <= 3.01)]
    data = data[data["GR"] > 3]
    data = data[data["RT"] > 1]
    data = data[data["RXO"] > 1]

    data = data.reset_index(drop=True)
    return data


def log_cols(data):
    """
    对电阻率类型特征做对数变换，使数据分布更接近正态。
    按需求文档中示例代码逻辑，对 GR、RT、RXO 取 log10。
    注意：cols索引对应 feature_vals 中 GR/RT/RXO 的列位置。
    当使用全部6个特征时，列序为 AC(0), CAL(1), GR(2), DEN(3), RT(4), RXO(5)
    当去掉CAL/DEN时，列序为 AC(0), GR(1), RT(2), RXO(3)
    """
    if USE_CAL_DEN:
        cols_to_log = [2, 4, 5]  # GR=2, RT=4, RXO=5
    else:
        cols_to_log = [1, 2, 3]  # GR=1, RT=2, RXO=3
    data[:, cols_to_log] = np.where(data[:, cols_to_log] <= 0, 1e-9, data[:, cols_to_log])
    data[:, cols_to_log] = np.log10(data[:, cols_to_log].astype(float))
    return data


def create_sequences(X, y, time_steps, step):
    """滑动窗口生成时间序列样本"""
    X_seq, y_seq = [], []
    for i in range(0, len(X) - time_steps, step):
        X_seq.append(X[i:i + time_steps])
        y_seq.append(y[i + time_steps])
    return np.array(X_seq), np.array(y_seq)


# ============================================================
# LSTM模型
# ============================================================
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout_rate):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout_rate)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]  # 取最后时间步
        out = self.dropout(out)
        out = self.fc(out)
        return out


# ============================================================
# 加载全部训练数据
# ============================================================
print("\n" + "="*60)
print("加载训练数据...")
print("="*60)

train_files = sorted(glob.glob(os.path.join(TRAIN_DIR, "*.csv")))
print(f"训练集文件数: {len(train_files)}")

x_all = np.empty((1, TIME_STEPS, INPUT_SIZE))
y_all = np.empty((1, 1))

# 保存scaler用于测试时反归一化
feature_scaler = None
label_scaler = None

total_samples = 0
for f in train_files:
    data = pre_data(f)
    if len(data) < TIME_STEPS + 10:
        print(f"  跳过 {os.path.basename(f)}: 数据量不足 (rows={len(data)})")
        continue
    feature_vals = data[FEATURE_COLS].values.astype(float)
    label_vals = data[[LABEL_COL]].values.astype(float)

    # 对数变换
    feature_vals = log_cols(feature_vals)

    x_, y_ = create_sequences(feature_vals, label_vals, TIME_STEPS, STEP)
    if len(x_) == 0:
        continue
    x_all = np.concatenate((x_all, x_), axis=0)
    y_all = np.concatenate((y_all, y_), axis=0)
    total_samples += len(x_)
    print(f"  {os.path.basename(f)}: {len(data)} rows -> {len(x_)} sequences")

x_all = x_all[1:]
y_all = y_all[1:]
print(f"\n总样本数: {x_all.shape}, 标签: {y_all.shape}")

# 划分训练集 / 验证集 / 留出集（用于最终评估）
X_train_val, X_holdout, y_train_val, y_holdout = train_test_split(
    x_all, y_all, test_size=0.05, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.10, random_state=SEED)

print(f"训练集: {X_train.shape[0]}, 验证集: {X_val.shape[0]}, 留出集: {X_holdout.shape[0]}")

# 归一化 —— 按训练集fit
# 对feature：需要特殊处理3D数据
NSamples, NSteps, NFeat = X_train.shape
X_train_2d = X_train.reshape(-1, NFeat)
feature_scaler = MinMaxScaler()
feature_scaler.fit(X_train_2d)

X_train = feature_scaler.transform(X_train_2d).reshape(NSamples, NSteps, NFeat)
X_val = feature_scaler.transform(X_val.reshape(-1, NFeat)).reshape(X_val.shape[0], NSteps, NFeat)
X_holdout = feature_scaler.transform(X_holdout.reshape(-1, NFeat)).reshape(X_holdout.shape[0], NSteps, NFeat)

# 对label
label_scaler = MinMaxScaler()
y_train = label_scaler.fit_transform(y_train)
y_val = label_scaler.transform(y_val)
y_holdout = label_scaler.transform(y_holdout)

print(f"归一化完成 — 特征范围: [{feature_scaler.data_min_[0]:.3f}, {feature_scaler.data_max_[0]:.3f}]")
print(f"标签范围: [{label_scaler.data_min_[0]:.3f}, {label_scaler.data_max_[0]:.3f}]")

# ============================================================
# 转换为PyTorch Tensor
# ============================================================
X_train_t = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
y_train_t = torch.tensor(y_train, dtype=torch.float32).to(DEVICE)
X_val_t = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
y_val_t = torch.tensor(y_val, dtype=torch.float32).to(DEVICE)
X_holdout_t = torch.tensor(X_holdout, dtype=torch.float32).to(DEVICE)
y_holdout_t = torch.tensor(y_holdout, dtype=torch.float32).to(DEVICE)

train_dataset = TensorDataset(X_train_t, y_train_t)
val_dataset = TensorDataset(X_val_t, y_val_t)
holdout_dataset = TensorDataset(X_holdout_t, y_holdout_t)

train_loader = DataLoader(train_dataset, BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, BATCH_SIZE)
holdout_loader = DataLoader(holdout_dataset, BATCH_SIZE)


# ============================================================
# 训练模型
# ============================================================
print("\n" + "="*60)
print("训练LSTM模型...")
print("="*60)

model = LSTMModel(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE, DROPOUT_RATE)
model = model.to(DEVICE)
print(model)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

best_val_loss = float('inf')
patience_counter = 0
PATIENCE = 25
best_model_state = None

train_losses = []
val_losses = []

for epoch in range(NUM_EPOCHS):
    # 训练阶段
    model.train()
    train_loss = 0
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)
    train_losses.append(train_loss)

    # 验证阶段
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            val_loss += criterion(outputs, targets).item()
    val_loss /= len(val_loader)
    val_losses.append(val_loss)

    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience_counter += 1

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

    if patience_counter >= PATIENCE:
        print(f"Early stopping at epoch {epoch+1}")
        break

# 恢复最佳模型
model.load_state_dict(best_model_state)
print(f"最佳验证Loss: {best_val_loss:.6f}")

# 保存模型
model_path = os.path.join(OUTPUT_DIR, "lstm_model.pth")
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'feature_scaler': feature_scaler,
    'label_scaler': label_scaler,
    'feature_cols': FEATURE_COLS,
    'time_steps': TIME_STEPS,
    'input_size': INPUT_SIZE,
    'hidden_size': HIDDEN_SIZE,
    'num_layers': NUM_LAYERS,
    'dropout_rate': DROPOUT_RATE,
}, model_path)
print(f"模型已保存至: {model_path}")

# 绘制训练曲线
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('训练曲线')
plt.legend()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curve.png"), dpi=150, bbox_inches='tight')
plt.close()


# ============================================================
# 留出集评估
# ============================================================
def evaluate_model(model, loader, scaler_y, device):
    """评估模型，返回预测值和真实值（反归一化后）"""
    model.eval()
    preds, truths = [], []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            preds.append(outputs.cpu().numpy())
            truths.append(targets.cpu().numpy())
    preds = np.concatenate(preds).flatten()
    truths = np.concatenate(truths).flatten()
    # 反归一化
    preds = scaler_y.inverse_transform(preds.reshape(-1, 1)).flatten()
    truths = scaler_y.inverse_transform(truths.reshape(-1, 1)).flatten()
    return truths, preds


def calc_metrics(y_true, y_pred):
    """计算R, R2, MAE, RMSE"""
    r, p = pearsonr(y_true, y_pred)
    ma = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2v = r2_score(y_true, y_pred)
    return {"R": r, "R2": r2v, "MAE": ma, "RMSE": np.sqrt(mse), "p-value": p}


print("\n" + "="*60)
print("留出集评估...")
print("="*60)
y_true_ho, y_pred_ho = evaluate_model(model, holdout_loader, label_scaler, DEVICE)
metrics_ho = calc_metrics(y_true_ho, y_pred_ho)
for k, v in metrics_ho.items():
    print(f"  {k}: {v:.6f}")


# ============================================================
# 测试集：逐井评估
# ============================================================
print("\n" + "="*60)
print("测试集逐井评估...")
print("="*60)

test_files = sorted(glob.glob(os.path.join(TEST_DIR, "*.csv")))
print(f"测试集井数: {len(test_files)}")

all_results = []

for f in test_files:
    well_name = os.path.basename(f).replace(".csv", "")

    data = pre_data(f)
    if len(data) < TIME_STEPS + 10:
        print(f"  {well_name}: 数据量不足 ({len(data)} rows), 跳过")
        continue

    feature_vals = data[FEATURE_COLS].values.astype(float)
    label_vals = data[[LABEL_COL]].values.astype(float)

    # 对数变换
    feature_vals = log_cols(feature_vals)

    x_seq, y_seq = create_sequences(feature_vals, label_vals, TIME_STEPS, STEP)

    if len(x_seq) == 0:
        print(f"  {well_name}: 无法生成序列, 跳过")
        continue

    # 归一化
    NS, NS_steps, NS_feat = x_seq.shape
    x_seq_2d = x_seq.reshape(-1, NS_feat)
    x_seq_norm = feature_scaler.transform(x_seq_2d).reshape(NS, NS_steps, NS_feat)
    y_seq_norm = label_scaler.transform(y_seq)

    x_tensor = torch.tensor(x_seq_norm, dtype=torch.float32).to(DEVICE)
    y_tensor = torch.tensor(y_seq_norm, dtype=torch.float32).to(DEVICE)

    test_dataset = TensorDataset(x_tensor, y_tensor)
    test_loader = DataLoader(test_dataset, batch_size=64)

    y_true, y_pred = evaluate_model(model, test_loader, label_scaler, DEVICE)
    metrics = calc_metrics(y_true, y_pred)
    metrics["井名"] = well_name
    metrics["样本数"] = len(y_true)
    all_results.append(metrics)

    print(f"  {well_name}: R={metrics['R']:.4f}, R2={metrics['R2']:.4f}, MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}")

    # 绘制对比图
    # 只取前200个点展示，避免图像过密
    n_show = min(200, len(y_true))
    plt.figure(figsize=(14, 6))
    plt.plot(range(n_show), y_true[:n_show], label='真实值', linewidth=1)
    plt.plot(range(n_show), y_pred[:n_show], label='预测值', linewidth=1, alpha=0.8)
    plt.xlabel('深度序列')
    plt.ylabel('CNL (%)')
    plt.title(f'{well_name}\nR={metrics["R"]:.4f} | R2={metrics["R2"]:.4f} | MAE={metrics["MAE"]:.4f} | RMSE={metrics["RMSE"]:.4f}')
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{well_name}_对比.png"), dpi=150, bbox_inches='tight')
    plt.close()

# ============================================================
# 汇总结果
# ============================================================
print("\n" + "="*60)
print("结果汇总")
print("="*60)

results_df = pd.DataFrame(all_results)
print(results_df.to_string(index=False))

print("\n--- 各指标统计 ---")
for metric in ["R", "R2", "MAE", "RMSE"]:
    vals = results_df[metric]
    print(f"{metric}: 最佳={vals.max():.6f} ({results_df.loc[vals.idxmax(), '井名']}) | 平均={vals.mean():.6f} | 最差={vals.min():.6f}")

# 找最佳井
best_idx = results_df["R"].idxmax()
best_well = results_df.loc[best_idx, "井名"]
print(f"\n最佳井: {best_well}, R={results_df.loc[best_idx, 'R']:.6f}")

# 保存结果
results_df.to_csv(os.path.join(OUTPUT_DIR, "results_summary.csv"), index=False, encoding='utf-8-sig')
print(f"\n结果已保存至: {OUTPUT_DIR}")

# 保存为markdown报告
with open(os.path.join(OUTPUT_DIR, "report.md"), "w", encoding="utf-8") as rpt:
    rpt.write("# 测井曲线重构实验报告\n\n")
    rpt.write(f"## 模型配置\n")
    rpt.write(f"- 模型：LSTM (3层, hidden_size={HIDDEN_SIZE})\n")
    rpt.write(f"- 特征：{FEATURE_COLS}\n")
    rpt.write(f"- 时间窗口：{TIME_STEPS}\n")
    rpt.write(f"- 训练轮数：{NUM_EPOCHS}\n")
    rpt.write(f"- 学习率：{LR}\n")
    rpt.write(f"\n## 测试结果汇总\n\n")
    rpt.write(f"| 井名 | R | R2 | MAE | RMSE | 样本数 |\n")
    rpt.write(f"|------|----|----|-----|------|--------|\n")
    for _, row in results_df.iterrows():
        rpt.write(f"| {row['井名']} | {row['R']:.4f} | {row['R2']:.4f} | {row['MAE']:.4f} | {row['RMSE']:.4f} | {int(row['样本数'])} |\n")
    rpt.write(f"\n## 统计\n\n")
    for metric in ["R", "R2", "MAE", "RMSE"]:
        vals = results_df[metric]
        rpt.write(f"- **{metric}**: 最佳 {vals.max():.4f}, 平均 {vals.mean():.4f}, 最差 {vals.min():.4f}\n")

print("报告已生成: report.md")
print("\n实验完成！")
