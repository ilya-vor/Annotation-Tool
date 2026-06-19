#!/usr/bin/env python3
import cv2
import yaml
from pathlib import Path
import torch
from ultralytics import YOLO

MODEL_PATH = "best_model_ppe_3class_blur_noise_alb.pt"

with open(Path("dataset") / "data.yaml") as _f:
    _cfg = yaml.safe_load(_f)
CLASS_NAMES = _cfg['names']
_PALETTE_BGR = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 165, 255)]
CLASS_COLORS = [_PALETTE_BGR[i % len(_PALETTE_BGR)] for i in range(len(CLASS_NAMES))]
DEVICE = 0 if torch.cuda.is_available() else 'cpu'

img_path = "photo_2026-06-03_19-17-08.jpg"
model = YOLO(MODEL_PATH)

img = cv2.imread(img_path)
results = model(img, conf=0.25, device=DEVICE, verbose=False)

for p in results[0].boxes:
    x1, y1, x2, y2 = map(int, p.xyxy[0].tolist())
    cls_id = int(p.cls[0].item())
    conf = p.conf[0].item()
    color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw + 4, y1), color, -1)
    cv2.putText(img, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

out = "photo_2026-06-03_19-17-08_predicted.jpg"
cv2.imwrite(out, img)
print(f"Saved: {out}")
