# 🚀 API DỰ ĐOÁN NĂNG LỰC HỌC SINH

## 📍 Endpoint
```
POST http://localhost:8000/predict
```

## 📋 Headers
```
Content-Type: application/json
```

## 📊 Request Body (JSON)

### Ví dụ 1: Học sinh giỏi
```json
{
  "avg_recent_score": 92.5,
  "hard_correct_ratio": 0.85,
  "medium_correct_ratio": 0.92,
  "easy_correct_ratio": 0.98,
  "hard_questions_attempted": 45,
  "exam_trend": 1.5,
  "avg_time_per_question": 2.2,
  "consistency": 0.9,
  "recent_streak": 10
}
```

### Ví dụ 2: Học sinh trung bình
```json
{
  "avg_recent_score": 70.0,
  "hard_correct_ratio": 0.45,
  "medium_correct_ratio": 0.75,
  "easy_correct_ratio": 0.88,
  "hard_questions_attempted": 15,
  "exam_trend": 0.8,
  "avg_time_per_question": 3.5,
  "consistency": 0.65,
  "recent_streak": 3
}
```

### Ví dụ 3: Học sinh yếu
```json
{
  "avg_recent_score": 45.0,
  "hard_correct_ratio": 0.15,
  "medium_correct_ratio": 0.45,
  "easy_correct_ratio": 0.65,
  "hard_questions_attempted": 5,
  "exam_trend": -0.5,
  "avg_time_per_question": 4.8,
  "consistency": 0.35,
  "recent_streak": 0
}
```

## 📤 Response Example
```json
{
  "proficiency_pred": 8.75,
  "easy_ratio": 0.275,
  "medium_ratio": 0.445,
  "hard_ratio": 0.28
}
```

## 📝 Giải thích các trường

### Input Fields:
- **avg_recent_score**: Điểm trung bình các bài kiểm tra gần đây (0-100)
- **hard_correct_ratio**: Tỷ lệ trả lời đúng câu khó (0-1)
- **medium_correct_ratio**: Tỷ lệ trả lời đúng câu trung bình (0-1)
- **easy_correct_ratio**: Tỷ lệ trả lời đúng câu dễ (0-1)
- **hard_questions_attempted**: Số câu khó đã làm thử
- **exam_trend**: Xu hướng điểm số (âm = giảm, dương = tăng)
- **avg_time_per_question**: Thời gian trung bình mỗi câu (phút)
- **consistency**: Độ ổn định trong kết quả (0-1)
- **recent_streak**: Chuỗi điểm liên tiếp gần đây

### Output Fields:
- **proficiency_pred**: Điểm năng lực dự đoán (0-10)
- **easy_ratio**: Tỷ lệ câu dễ nên ra (0-1)
- **medium_ratio**: Tỷ lệ câu trung bình nên ra (0-1)
- **hard_ratio**: Tỷ lệ câu khó nên ra (0-1)

## 🔧 Cách test trên Postman

1. Mở Postman
2. Tạo request mới, chọn **POST**
3. Nhập URL: `http://localhost:8000/predict`
4. Vào tab **Body** → chọn **raw** → chọn **JSON**
5. Copy một trong các ví dụ JSON ở trên vào body
6. Click **Send**
7. Xem kết quả ở phần Response

## 🌐 Test trực tiếp với cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "avg_recent_score": 85.5,
    "hard_correct_ratio": 0.7,
    "medium_correct_ratio": 0.85,
    "easy_correct_ratio": 0.95,
    "hard_questions_attempted": 25,
    "exam_trend": 1.2,
    "avg_time_per_question": 2.5,
    "consistency": 0.8,
    "recent_streak": 5
  }'
```

## 📚 Swagger UI (Tự động)
Truy cập: http://localhost:8000/docs
Để xem và test API trực tiếp trên giao diện web!
