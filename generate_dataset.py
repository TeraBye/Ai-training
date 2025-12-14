import numpy as np
import pandas as pd

def generate_student_data(N=500, seed=42, out_csv=None):
    """
    Sinh dataset đánh giá năng lực học sinh.
    Trả về pandas.DataFrame, hoặc ghi CSV nếu out_csv != None.
    """
    np.random.seed(seed)

    # --- 1. Sinh feature chính ---
    # điểm trung bình gần đây (0–10)
    avg_recent_score = np.clip(np.random.normal(6.5, 2.0, N), 0, 10)

    # tỉ lệ đúng câu khó ~ phụ thuộc avg_recent_score
    hard_correct_ratio = np.clip(
        np.random.normal(avg_recent_score/10 - 0.05, 0.12, N), 0, 1
    )
    # medium cao hơn hard một chút
    medium_correct_ratio = np.clip(
        hard_correct_ratio + np.random.normal(0.10, 0.07, N), 0, 1
    )
    # easy cao hơn medium
    easy_correct_ratio = np.clip(
        medium_correct_ratio + np.random.normal(0.10, 0.05, N), 0, 1
    )

    # số câu khó đã thử: người giỏi có xu hướng làm nhiều câu khó
    hard_questions_attempted = np.clip(
        np.random.normal(20 + avg_recent_score*3, 15, N).astype(int), 0, 100
    )

    # trend: nếu điểm cao → có xu hướng tăng nhẹ
    exam_trend = np.round(
        np.random.normal((avg_recent_score-5)/10, 0.3, N), 2
    )

    # thời gian trung bình: người giỏi làm nhanh hơn
    avg_time_per_question = np.clip(
        np.random.normal(60 - avg_recent_score*3, 12, N).astype(int), 10, 120
    )

    # độ biến động điểm: người giỏi ổn định hơn
    consistency = np.round(
        np.clip(
            np.random.normal(1.5 - (avg_recent_score/10), 0.4, N), 0, 3
        ), 2
    )

    recent_streak = np.random.randint(0, 13, N)

    # --- 2. Chuẩn hóa các đặc trưng chính ---
    def zscore(x):
        return (x - np.mean(x)) / (np.std(x) + 1e-8)

    avg_recent_score_z = zscore(avg_recent_score)
    hard_correct_ratio_z = zscore(hard_correct_ratio)
    medium_correct_ratio_z = zscore(medium_correct_ratio)
    exam_trend_z = zscore(exam_trend)
    avg_time_per_question_z = zscore(avg_time_per_question)
    consistency_z = zscore(consistency)

    # --- 3. Tính nhãn proficiency_score mới ---
    # Đặc trưng tương tác và phi tuyến
    interaction1 = hard_correct_ratio_z * np.clip(hard_questions_attempted/80, 0, 1)
    interaction2 = medium_correct_ratio_z * (1 - avg_time_per_question_z)
    log_time = np.log1p(avg_time_per_question)
    log_time_z = zscore(log_time)

    # Nhiễu phụ thuộc consistency (học sinh không ổn định sẽ có nhãn nhiễu hơn)
    noise_sigma = 0.3 + 0.25 * (consistency_z - np.min(consistency_z)) / (np.max(consistency_z) - np.min(consistency_z) + 1e-8)
    noise = np.random.normal(0, noise_sigma)

    # Công thức nhãn mới (các hệ số đã cân đối để tránh lệch)
    score_raw = (
        0.25 * avg_recent_score_z +
        0.45 * hard_correct_ratio_z +
        0.25 * medium_correct_ratio_z +
        0.18 * exam_trend_z -
        0.18 * avg_time_per_question_z -
        0.12 * consistency_z +
        0.25 * interaction1 +
        0.18 * interaction2 -
        0.10 * log_time_z +
        noise
    )
    # Đưa về [0,10] bằng sigmoid rồi scale
    from scipy.special import expit
    proficiency_score = np.round(expit(score_raw) * 10, 2)

    # --- 4. Gộp thành DataFrame ---
    df = pd.DataFrame({
        "student_id": [f"S{i+1:04d}" for i in range(N)],
        "avg_recent_score": np.round(avg_recent_score, 2),
        "hard_correct_ratio": np.round(hard_correct_ratio, 2),
        "medium_correct_ratio": np.round(medium_correct_ratio, 2),
        "easy_correct_ratio": np.round(easy_correct_ratio, 2),
        "hard_questions_attempted": hard_questions_attempted,
        "exam_trend": exam_trend,
        "avg_time_per_question": avg_time_per_question,
        "consistency": consistency,
        "recent_streak": recent_streak,
        "proficiency_score": proficiency_score
    })

    if out_csv:
        df.to_csv(out_csv, index=False, encoding="utf-8")
        print(f"Đã ghi {out_csv} với {N} dòng.")
    return df


if __name__ == "__main__":
    # Ví dụ: tạo 10000 dòng và lưu ra CSV
    df = generate_student_data(N=10000, out_csv="student_proficiency_dataset.csv")
    print(df.head(10))
