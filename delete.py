import os

# 증강된 파일 저장 경로
dst_img_dir = r"C:\dinosaur\augmented_images"
dst_lbl_dir = r"C:\dinosaur\augmented_labels"

# 이미지 삭제
if os.path.exists(dst_img_dir):
    for f in os.listdir(dst_img_dir):
        if f.lower().endswith(".jpg"):
            os.remove(os.path.join(dst_img_dir, f))
    print(f"🗑️ 이미지 폴더 정리 완료: {dst_img_dir}")
else:
    print(f"⚠️ 폴더 없음: {dst_img_dir}")

# 라벨 삭제
if os.path.exists(dst_lbl_dir):
    for f in os.listdir(dst_lbl_dir):
        if f.lower().endswith(".txt"):
            os.remove(os.path.join(dst_lbl_dir, f))
    print(f"🗑️ 라벨 폴더 정리 완료: {dst_lbl_dir}")
else:
    print(f"⚠️ 폴더 없음: {dst_lbl_dir}")
