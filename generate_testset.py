import generate_dataset

df = generate_dataset.generate_student_data(N=100, seed=2025, out_csv="student_proficiency_testset.csv")
print("Đã sinh file student_proficiency_testset.csv với 100 dòng.")
