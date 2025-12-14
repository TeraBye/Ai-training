import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Đọc dữ liệu
DATA_PATH = 'student_proficiency_dataset.csv'
df = pd.read_csv(DATA_PATH)

# 2. Chọn đặc trưng và nhãn
target = 'proficiency_score'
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
y = df[target].values.astype(np.float32)

# 3. Chia train/val/test
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.25, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# 4. Chuẩn hóa
global_scaler = StandardScaler()
X_train = global_scaler.fit_transform(X_train)
X_val = global_scaler.transform(X_val)
X_test = global_scaler.transform(X_test)

# 5. Dataset & DataLoader
class StudentDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_ds = StudentDataset(X_train, y_train)
val_ds = StudentDataset(X_val, y_val)
test_ds = StudentDataset(X_test, y_test)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=256)
test_loader = DataLoader(test_ds, batch_size=256)

# 6. Mô hình MLP
def get_model(input_dim):
    return nn.Sequential(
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

model = get_model(X_train.shape[1])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# 7. Huấn luyện
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.SmoothL1Loss()

best_val_loss = float('inf')
best_state = None
EPOCHS = 50
for epoch in range(EPOCHS):
    model.train()
    train_losses = []
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
        optimizer.zero_grad()
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
    model.eval()
    val_losses = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device).unsqueeze(1)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            val_losses.append(loss.item())
    val_loss = np.mean(val_losses)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = model.state_dict()
    if (epoch+1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} - Train loss: {np.mean(train_losses):.4f} - Val loss: {val_loss:.4f}")

# 8. Đánh giá trên test set
model.load_state_dict(best_state)
model.eval()
preds = []
trues = []
with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device)
        pred = model(xb).cpu().numpy().flatten()
        preds.append(pred)
        trues.append(yb.numpy().flatten())
preds = np.concatenate(preds)
trues = np.concatenate(trues)

mae = mean_absolute_error(trues, preds)
mse = mean_squared_error(trues, preds)
rmse = np.sqrt(mse)
r2 = r2_score(trues, preds)
print(f"Test MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.3f}")

# 9. Lưu mô hình
import joblib
joblib.dump(global_scaler, 'scaler.joblib')
torch.save(model.state_dict(), 'student_mlp_regressor2.pt')
