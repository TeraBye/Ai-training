from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn
import joblib
import numpy as np

app = FastAPI()

# Định nghĩa các đặc trưng đầu vào
class StudentFeatures(BaseModel):
    avg_recent_score: float
    hard_correct_ratio: float
    medium_correct_ratio: float
    easy_correct_ratio: float
    hard_questions_attempted: int
    exam_trend: float
    avg_time_per_question: float
    consistency: float
    recent_streak: int

# Load scaler và model
scaler = joblib.load('scaler.joblib')
input_dim = 9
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

@app.post("/predict")
def predict_proficiency(features: StudentFeatures):
    # Chuyển input thành numpy array
    X = np.array([[features.avg_recent_score,
                   features.hard_correct_ratio,
                   features.medium_correct_ratio,
                   features.easy_correct_ratio,
                   features.hard_questions_attempted,
                   features.exam_trend,
                   features.avg_time_per_question,
                   features.consistency,
                   features.recent_streak]], dtype=np.float32)
    # Chuẩn hóa
    X_scaled = scaler.transform(X)
    # Dự đoán
    with torch.no_grad():
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        pred = model(X_tensor).numpy().flatten()[0]
        pred = float(np.clip(pred, 0, 10))  # Đảm bảo đầu ra nằm trong [0, 10]

    # Tính tỷ lệ câu dễ/trung bình/khó theo phân phối hợp lý hơn
    # Medium đạt cực đại ở điểm 6, độ rộng 2.5
    medium_ratio = 0.5 * np.exp(-((pred - 6) ** 2) / (2 * 2.5 ** 2))
    easy_ratio = max(0.2, 0.8 - 0.6 * (pred / 10))
    hard_ratio = min(0.5, 1.0 - easy_ratio - medium_ratio)
    total = easy_ratio + medium_ratio + hard_ratio
    if total > 1:
        medium_ratio -= (total - 1)
    easy_ratio = max(0, easy_ratio)
    medium_ratio = max(0, medium_ratio)
    hard_ratio = max(0, hard_ratio)

    return {
        "proficiency_pred": round(pred, 2),
        "easy_ratio": round(easy_ratio, 3),
        "medium_ratio": round(medium_ratio, 3),
        "hard_ratio": round(hard_ratio, 3)
    }
