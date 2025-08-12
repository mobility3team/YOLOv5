import os

# 라벨 폴더 경로
label_dir = r"C:\dinosaur\augmented_labels"

# 새로 바꿀 클래스 인덱스
new_cls = "3"

for filename in os.listdir(label_dir):
    if filename.endswith(".txt"):
        file_path = os.path.join(label_dir, filename)

        with open(file_path, "r") as f:
            lines = f.readlines()

        updated_lines = []
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue

            # YOLO 포맷: [class_id, x_center, y_center, width, height]
            # 클래스 인덱스가 0, 0.0, 0.000000 형태라도 전부 처리
            try:
                if float(parts[0]) == 0.0:
                    parts[0] = new_cls
            except:
                pass  # 숫자 변환 안 되면 건너뜀

            updated_lines.append(" ".join(parts))

        with open(file_path, "w") as f:
            f.write("\n".join(updated_lines) + "\n")

print("✅ 클래스 인덱스 0 또는 0.0 → 3 으로 전부 변경 완료!")
