import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import joblib

# Đọc dữ liệu test mới
df = pd.read_csv('student_proficiency_testset.csv')
features = [
    'avg_recent_score',
    'hard_correct_ratio',
    'medium_correct_ratio',
    'easy_correct_ratio',
    'hard_questions_attempted',
    'exam_trend',
    'avg_time_per_question',
    'consistency',
    'recent_streak',
]
X = df[features].values.astype(np.float32)

# Load scaler và chuẩn hóa
global_scaler = joblib.load('scaler.joblib')
X_scaled = global_scaler.transform(X)

# Định nghĩa lại model giống lúc train (không bọc class)
import torch.nn as nn
input_dim = X.shape[1]
model = nn.Sequential(
    nn.Linear(input_dim, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.1),
    nn.Linear(128, 1)
)
model.load_state_dict(torch.load('student_mlp_regressor.pt', map_location='cpu'))
model.eval()

# Dự đoán
with torch.no_grad():
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    preds = model(X_tensor).numpy().flatten()

# Lưu kết quả ra file
out_df = df.copy()
out_df['proficiency_pred'] = np.round(preds, 2)
out_df[['student_id', 'proficiency_score', 'proficiency_pred']].to_csv('testset_predictions.csv', index=False, encoding='utf-8')
print('Đã lưu kết quả dự đoán vào testset_predictions.csv')
