import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Đọc kết quả dự đoán
result = pd.read_csv('testset_predictions.csv')
y_true = result['proficiency_score'].values
y_pred = result['proficiency_pred'].values

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R2: {r2:.3f}")

# Thống kê sai số tuyệt đối
abs_err = np.abs(y_true - y_pred)
print(f"Sai số tuyệt đối lớn nhất: {abs_err.max():.2f}")
print(f"Sai số tuyệt đối trung vị: {np.median(abs_err):.2f}")
print(f"Tỉ lệ dự đoán lệch quá 1 điểm: {(abs_err>1).mean()*100:.1f}%")
