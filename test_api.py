import requests
import json

# URL của API
url = "http://localhost:8000/predict"

# Dữ liệu mẫu để test
test_data = {
    "avg_recent_score": 85.5,
    "hard_correct_ratio": 0.7,
    "medium_correct_ratio": 0.85,
    "easy_correct_ratio": 0.95,
    "hard_questions_attempted": 25,
    "exam_trend": 1.2,
    "avg_time_per_question": 2.5,
    "consistency": 0.8,
    "recent_streak": 5
}

print("🔍 Đang gọi API dự đoán năng lực học sinh...")
print(f"📊 Dữ liệu đầu vào:\n{json.dumps(test_data, indent=2, ensure_ascii=False)}\n")

try:
    # Gọi API
    response = requests.post(url, json=test_data)
    
    # Kiểm tra kết quả
    if response.status_code == 200:
        result = response.json()
        print("✅ Kết quả dự đoán:")
        print(f"  📈 Điểm năng lực: {result['proficiency_pred']}/10")
        print(f"  🟢 Tỷ lệ câu dễ: {result['easy_ratio']*100:.1f}%")
        print(f"  🟡 Tỷ lệ câu trung bình: {result['medium_ratio']*100:.1f}%")
        print(f"  🔴 Tỷ lệ câu khó: {result['hard_ratio']*100:.1f}%")
    else:
        print(f"❌ Lỗi: {response.status_code}")
        print(response.text)
        
except Exception as e:
    print(f"❌ Lỗi khi gọi API: {e}")
    print("\n💡 Hãy đảm bảo server đang chạy tại http://localhost:8000")
