import sys
import torch
from pathlib import Path
import cv2
import numpy as np
import logging

# ---------------------
# YOLOv5 루트 경로 설정 및 경로 추가
# ---------------------
YOLO_ROOT = Path("C:/mobility3yolo/yolov5")
sys.path.append(str(YOLO_ROOT))

# ---------------------
# 로깅 설정 (이모지 제거 없이)
# ---------------------
LOGGING_NAME = 'ensemble_logger'
logging.basicConfig(format='%(message)s', level=logging.INFO)
LOGGER = logging.getLogger(LOGGING_NAME)

# ---------------------
# scale_coords 직접 정의
# ---------------------
def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = ((img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2)
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]
    coords[:, [1, 3]] -= pad[1]
    coords[:, :4] /= gain
    coords[:, :4] = coords[:, :4].clamp(min=0)
    return coords

# ---------------------
# YOLOv5 내부 모듈 import
# ---------------------
from models.common import DetectMultiBackend
from utils.dataloaders import LoadStreams
from utils.general import non_max_suppression
from utils.torch_utils import select_device
from utils.plots import Annotator

# ---------------------
# 설정
# ---------------------
weights = [
    str(YOLO_ROOT / "runs/train/final_yolo_gpu/weights/best.pt"),  # M1
    str(YOLO_ROOT / "runs/train/light_color_detector4_0728/weights/best.pt")  # M2
]
source = '0'  # 웹캠 사용
imgsz = 640
conf_thres = 0.25
iou_thres = 0.45

# ---------------------
# 장치 및 모델 로드
# ---------------------
device = select_device('0')  # CUDA 0번
models = []
for w in weights:
    model = DetectMultiBackend(w, device=device)
    model.eval()
    model.warmup(imgsz=(1, 3, imgsz, imgsz))
    models.append(model)

# ---------------------
# 웹캠 스트림 로드 및 추론
# ---------------------
dataset = LoadStreams(source, img_size=imgsz)
for path, img, im0s, vid_cap, s in dataset:
    img = torch.from_numpy(img).to(device)
    img = img.float() / 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    im0 = im0s[0].copy()  # 첫 번째 프레임만 사용
    annotator = Annotator(im0, line_width=2)

    # 모델별 예측 및 박스 표시
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    for idx, model in enumerate(models):
        pred = model(img, augment=False)
        pred = non_max_suppression(pred, conf_thres, iou_thres)[0]

        if pred is not None and len(pred):
            pred[:, :4] = scale_coords(img.shape[2:], pred[:, :4], im0.shape).round()
            for *xyxy, conf, cls in pred:
                cls_id = int(cls)

                # 🦖 디버깅 로그
                print(f"[M{idx+1}] Detected class: {cls_id}, confidence: {conf:.2f}")

                # 🦖 M1(dino = class 3) confidence boost
                if idx == 0 and cls_id == 3:
                    print(f"🦖 M1 - Boosting dinosaur conf from {conf:.2f} to {min(conf + 0.3, 1.0):.2f}")
                    conf = torch.tensor(min(conf + 0.3, 1.0))

                label = f'M{idx+1} {cls_id} {conf:.2f}'
                annotator.box_label(xyxy, label, color=colors[idx % len(colors)])

    # 결과 표시
    cv2.imshow('YOLOv5 Ensemble - Webcam', annotator.result())
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
