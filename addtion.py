import os
import random
import shutil

# 1. 증강된 이미지/라벨 경로
img_dir = r"C:\dinosaur\augmented_images"
lbl_dir = r"C:\dinosaur\augmented_labels"

# 2. 나눌 대상 디렉토리
target_root = r"C:\mobility3yolo\yolov5\dataset"
splits = ['train', 'val', 'test']

for split in splits:
    os.makedirs(os.path.join(target_root, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(target_root, 'labels', split), exist_ok=True)

# 3. 이미지-라벨 쌍 추출
image_files = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]
image_files.sort()
random.shuffle(image_files)

total = len(image_files)
train_split = int(total * 0.8)
val_split = int(total * 0.1)

split_data = {
    'train': image_files[:train_split],
    'val': image_files[train_split:train_split + val_split],
    'test': image_files[train_split + val_split:]
}

# 4. 복사
for split, files in split_data.items():
    for img_file in files:
        label_file = img_file.replace(".jpg", ".txt")

        src_img_path = os.path.join(img_dir, img_file)
        src_lbl_path = os.path.join(lbl_dir, label_file)

        dst_img_path = os.path.join(target_root, 'images', split, img_file)
        dst_lbl_path = os.path.join(target_root, 'labels', split, label_file)

        shutil.copy2(src_img_path, dst_img_path)

        if os.path.exists(src_lbl_path):
            shutil.copy2(src_lbl_path, dst_lbl_path)
        else:
            print(f"⚠️ 라벨 누락: {src_lbl_path}")

print("✅ 데이터셋 분할 완료! (train/val/test)")
