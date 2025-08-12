# import os
# import shutil

# # ✅ 원본 데이터셋 경로
# original_base = "C:/Users/김한민/Desktop/traffic-light"
# # ✅ 복사본 경로 (멀리서 신호등 감지용으로 사용할 폴더)
# copied_base = "C:/Users/김한민/Desktop/traffic-light-far"

# # 1. 폴더 통째로 복사
# if not os.path.exists(copied_base):
#     shutil.copytree(original_base, copied_base)
#     print(f"📁 복사 완료: {copied_base}")
# else:
#     print(f"⚠️ 이미 존재하는 복사본 경로입니다: {copied_base}")

# # 2. 복사된 라벨들을 전부 class 인덱스 0으로 수정
# label_dirs = [
#     os.path.join(copied_base, "train", "labels"),
#     os.path.join(copied_base, "valid", "labels"),
#     os.path.join(copied_base, "test", "labels")
# ]

# for label_dir in label_dirs:
#     for file in os.listdir(label_dir):
#         if file.endswith(".txt"):
#             path = os.path.join(label_dir, file)
#             with open(path, "r") as f:
#                 lines = f.readlines()
#             new_lines = []
#             for line in lines:
#                 parts = line.strip().split()
#                 if len(parts) >= 5:
#                     parts[0] = '0'  # 클래스 인덱스를 0으로 통일
#                     new_lines.append(" ".join(parts) + "\n")
#             with open(path, "w") as f:
#                 f.writelines(new_lines)

# print("✅ 복사된 데이터셋의 모든 클래스 인덱스를 0으로 변경 완료.")
import torch
torch.cuda.empty_cache()
torch.cuda.ipc_collect()