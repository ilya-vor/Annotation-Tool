#!/usr/bin/env python3
"""
Test: оценивает YOLO-модель на чистых (valid и test1) и ухудшенных изображениях (test1).
- Берёт изображения из dataset/valid/ и dataset/test1/.
- Прогоняет через модель (чистые) — считает метрики.
- Накладывает 5 ухудшений на test1: пересвет, перекрытие, смаз движения, блики, дымка.
- Прогоняет ухудшенные через модель — считает метрики.
- Выводит 2 таблицы со средними метриками (Precision, Recall, mAP).
"""

import time
import yaml
import numpy as np
import cv2
import random
from pathlib import Path
from collections import defaultdict
import torch
from ultralytics import YOLO
from multiprocessing import freeze_support

# ----------------------------- ПАРАМЕТРЫ ------------------------------------
TEST_DIR = Path("dataset/test1")      # тестовый набор (чистые и деградации)
VALID_DIR = Path("dataset/valid")     # валидационный набор (только чистые)
OUTPUT_DIR = Path("test_images")      # папка для сохранения визуализаций (не используется в метриках)
MODEL_PATH = "best_model_ppe_3class_blur_noise_alb.pt"

with open(Path("dataset") / "data.yaml") as _f:
    _cfg = yaml.safe_load(_f)
CLASS_NAMES = _cfg['names']
_PALETTE_BGR = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 165, 255)]
CLASS_COLORS = [_PALETTE_BGR[i % len(_PALETTE_BGR)] for i in range(len(CLASS_NAMES))]
CONF_THRESHOLD = 0.10
IOU_THRESHOLD = 0.5
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

# ----------------------------- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ -----------------------
def read_yolo_labels(path):
    boxes = []
    if path.exists():
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    boxes.append({
                        'cls': int(float(parts[0])),
                        'xc': float(parts[1]),
                        'yc': float(parts[2]),
                        'w': float(parts[3]),
                        'h': float(parts[4]),
                    })
    return boxes

def yolo_to_pixel(bbox, img_w, img_h):
    xc, yc, w, h = bbox['xc'], bbox['yc'], bbox['w'], bbox['h']
    x1 = int((xc - w / 2) * img_w)
    y1 = int((yc - h / 2) * img_h)
    x2 = int((xc + w / 2) * img_w)
    y2 = int((yc + h / 2) * img_h)
    return x1, y1, x2, y2

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter)

def load_dataset(data_dir):
    """Загружает пары изображение -> аннотации из data_dir/images и data_dir/labels."""
    img_dir = data_dir / "images"
    lbl_dir = data_dir / "labels"
    items = []
    for f in sorted(img_dir.iterdir()):
        if f.suffix.lower() in IMAGE_EXTENSIONS:
            label_f = lbl_dir / (f.stem + '.txt')
            if label_f.exists():
                items.append({
                    'image_path': f,
                    'boxes': read_yolo_labels(label_f),
                })
    return items

# ----------------------------- ДЕГРАДАЦИИ (те же, что в исходном коде) -------
def get_random_color_from_image(img):
    h, w = img.shape[:2]
    y = random.randint(0, h-1)
    x = random.randint(0, w-1)
    return img[y, x].tolist()

def degrade_overexposure(img, _boxes):
    result = img.astype(np.float32) * 1.5
    return np.clip(result, 0, 255).astype(np.uint8)

def degrade_occlusion(img, boxes):
    img_h, img_w = img.shape[:2]
    result = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = yolo_to_pixel(b, img_w, img_h)
        obj_w = x2 - x1
        obj_h = y2 - y1
        if obj_w < 5 or obj_h < 5:
            continue
        num_overlaps = random.randint(1, 2)
        for _ in range(num_overlaps):
            cx = random.uniform(x1, x2)
            cy = random.uniform(y1, y2)
            if random.random() < 0.5:
                overlap_w = random.uniform(1.0, 1.4) * obj_w
                overlap_h = random.uniform(0.1, 0.3) * obj_h
            else:
                overlap_w = random.uniform(0.1, 0.3) * obj_w
                overlap_h = random.uniform(1.0, 1.4) * obj_h
            angle = random.uniform(-30, 30)
            rect = ((cx, cy), (overlap_w, overlap_h), angle)
            box_pts = cv2.boxPoints(rect)
            box_pts = np.int32(box_pts)
            box_pts[:, 0] = np.clip(box_pts[:, 0], 0, img_w - 1)
            box_pts[:, 1] = np.clip(box_pts[:, 1], 0, img_h - 1)
            color = get_random_color_from_image(img)
            cv2.fillPoly(result, [box_pts], color)
    return result

def degrade_motion_blur(img, _boxes):
    size = np.random.randint(3, 9)
    angle = np.random.uniform(0, 360)
    kernel = np.zeros((size, size), dtype=np.float32)
    center = (size - 1) // 2
    rad = np.deg2rad(angle)
    for i in range(size):
        x = int(center + (i - center) * np.cos(rad))
        y = int(center + (i - center) * np.sin(rad))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    if np.sum(kernel) == 0:
        return cv2.GaussianBlur(img, (3, 3), 0)
    kernel = kernel / np.sum(kernel)
    return cv2.filter2D(img, -1, kernel)

def degrade_glare(img, boxes):
    img_h, img_w = img.shape[:2]
    mask = np.zeros_like(img, dtype=np.float32)
    for b in boxes:
        x1, y1, x2, y2 = yolo_to_pixel(b, img_w, img_h)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        r = max(2, max(x2 - x1, y2 - y1) // 2)
        cv2.circle(mask, (cx, cy), r, (255, 255, 255), -1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=8)
    mask = mask / 255.0
    img_f = img.astype(np.float32) / 255.0
    blended = img_f + mask * 0.5
    return np.clip(blended * 255, 0, 255).astype(np.uint8)

def degrade_smoke_haze(img, _boxes):
    alpha = 0.7
    haze_color = (255, 255, 255)
    img_f = img.astype(np.float32)
    haze = np.full_like(img_f, haze_color, dtype=np.float32)
    blended = img_f * (1 - alpha) + haze * alpha
    blurred = cv2.GaussianBlur(blended, (7, 7), 0)
    return np.clip(blurred, 0, 255).astype(np.uint8)

DEGRADATIONS = {
    'clean': None,
    'overexposure': degrade_overexposure,
    'occlusion': degrade_occlusion,
    'motion_blur': degrade_motion_blur,
    'glare': degrade_glare,
    'smoke_haze': degrade_smoke_haze,
}

# ----------------------------- МЕТРИКИ (precision, recall, AP) --------------
def evaluate_predictions(all_data, conf_thresh=CONF_THRESHOLD, iou_thresh=IOU_THRESHOLD):
    num_classes = len(CLASS_NAMES)
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for gt_boxes, pred_boxes, img_w, img_h in all_data:
        preds = [p for p in pred_boxes if p['conf'] >= conf_thresh]
        gt_pix = []
        for b in gt_boxes:
            x1, y1, x2, y2 = yolo_to_pixel(b, img_w, img_h)
            gt_pix.append((b['cls'], x1, y1, x2, y2))
        pred_pix = []
        for p in preds:
            pred_pix.append((p['cls'], p['conf'], p['x1'], p['y1'], p['x2'], p['y2']))
        pred_pix.sort(key=lambda x: x[1], reverse=True)

        pred_used = [False] * len(pred_pix)
        gt_used = [False] * len(gt_pix)

        for pi, (p_cls, _, px1, py1, px2, py2) in enumerate(pred_pix):
            best_iou = iou_thresh
            best_gi = -1
            for gi, (g_cls, gx1, gy1, gx2, gy2) in enumerate(gt_pix):
                if gt_used[gi]:
                    continue
                iou = compute_iou((px1, py1, px2, py2), (gx1, gy1, gx2, gy2))
                if iou >= best_iou and p_cls == g_cls:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0:
                tp[p_cls] += 1
                gt_used[best_gi] = True
                pred_used[pi] = True

        for pi, (p_cls, _, _, _, _, _) in enumerate(pred_pix):
            if not pred_used[pi]:
                fp[p_cls] += 1

        for gi, (g_cls, _, _, _, _) in enumerate(gt_pix):
            if not gt_used[gi]:
                fn[g_cls] += 1

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())

    op = total_tp / (total_tp + total_fp) if total_tp + total_fp > 0 else 0.0
    or_ = total_tp / (total_tp + total_fn) if total_tp + total_fn > 0 else 0.0
    return {'Precision': op, 'Recall': or_}

def compute_ap(all_data, num_classes=None):
    if num_classes is None:
        num_classes = len(CLASS_NAMES)
    all_detections = defaultdict(list)
    all_gt_counts = defaultdict(int)

    for gt_boxes, pred_boxes, img_w, img_h in all_data:
        gt_pix = []
        for b in gt_boxes:
            x1, y1, x2, y2 = yolo_to_pixel(b, img_w, img_h)
            gt_pix.append((b['cls'], x1, y1, x2, y2))
        for g_cls, _, _, _, _ in gt_pix:
            all_gt_counts[g_cls] += 1

        pred_pix = []
        for p in pred_boxes:
            pred_pix.append((p['cls'], p['conf'], p['x1'], p['y1'], p['x2'], p['y2']))
        pred_pix.sort(key=lambda x: x[1], reverse=True)

        gt_used = [False] * len(gt_pix)
        for p_cls, p_conf, px1, py1, px2, py2 in pred_pix:
            best_iou = IOU_THRESHOLD
            best_gi = -1
            for gi, (g_cls, gx1, gy1, gx2, gy2) in enumerate(gt_pix):
                if gt_used[gi]:
                    continue
                iou = compute_iou((px1, py1, px2, py2), (gx1, gy1, gx2, gy2))
                if iou >= best_iou and p_cls == g_cls:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0:
                gt_used[best_gi] = True
                all_detections[p_cls].append((p_conf, 1))
            else:
                all_detections[p_cls].append((p_conf, 0))

    aps = []
    for c in range(num_classes):
        n_gt = all_gt_counts.get(c, 0)
        dets = sorted(all_detections.get(c, []), key=lambda x: x[0], reverse=True)
        if n_gt == 0 or not dets:
            aps.append(0.0)
            continue
        tp_cum = np.cumsum([d[1] for d in dets])
        fp_cum = np.cumsum([1 - d[1] for d in dets])
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-10)
        rec = tp_cum / n_gt
        ap = 0.0
        for t in np.linspace(0, 1, 101):
            p = np.max(prec[rec >= t]) if np.any(rec >= t) else 0.0
            ap += p / 101
        aps.append(ap)

    return float(np.mean(aps)) if aps else 0.0

# ----------------------------- ИНФЕРЕНС ДЛЯ НАБОРА ДАННЫХ --------------------
def run_inference_on_dataset(model, items, degrade_fn=None, batch_size=100):
    """
    Запускает модель на наборе изображений.
    degrade_fn: функция деградации, принимает (img, boxes) и возвращает изменённое изображение.
    Возвращает список кортежей (gt_boxes, pred_boxes, img_w, img_h).
    """
    all_data = []
    img_buf, info_buf = [], []
    for idx, item in enumerate(items):
        img = cv2.imread(str(item['image_path']))
        if img is None:
            continue
        h, w = img.shape[:2]
        if degrade_fn is not None:
            img = degrade_fn(img, item['boxes'])
        img_buf.append(img)
        info_buf.append((item, h, w))
        if len(img_buf) == batch_size or idx == len(items) - 1:
            results = model(img_buf, conf=0.01, verbose=False, device=DEVICE)
            for result, (item_, h, w) in zip(results, info_buf):
                preds = []
                if result.boxes is not None:
                    boxes = result.boxes
                    for i in range(len(boxes)):
                        xyxy = boxes.xyxy[i].tolist()
                        preds.append({
                            'cls': int(boxes.cls[i].item()),
                            'conf': float(boxes.conf[i].item()),
                            'x1': xyxy[0], 'y1': xyxy[1],
                            'x2': xyxy[2], 'y2': xyxy[3],
                        })
                all_data.append((item_['boxes'], preds, w, h))
            img_buf, info_buf = [], []
    return all_data

# ----------------------------- ОСНОВНАЯ ФУНКЦИЯ -----------------------------
def main():
    print("=" * 72)
    print("  PPE Model Test: Clean (valid & test1) vs Degradations on test1")
    print("=" * 72)

    print(f"\nDevice: {'cuda' if DEVICE == 0 else 'cpu'}")
    print(f"Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # Загрузка валидационного набора (только чистые)
    print(f"\nLoading validation images from {VALID_DIR}...")
    if not VALID_DIR.exists():
        raise FileNotFoundError(f"Validation directory {VALID_DIR} not found. Please create dataset/valid/ with images/ and labels/ subfolders.")
    valid_items = load_dataset(VALID_DIR)
    print(f"  Found {len(valid_items)} images")

    # Загрузка тестового набора
    print(f"\nLoading test images from {TEST_DIR}...")
    test_items = load_dataset(TEST_DIR)
    print(f"  Found {len(test_items)} images")

    # ---- 1. Чистые метрики для valid ----
    print("\n--- Running inference on VALID (clean) ---")
    t0 = time.time()
    valid_data = run_inference_on_dataset(model, valid_items, degrade_fn=None)
    print(f"  Done in {time.time()-t0:.1f}s")
    valid_metrics = evaluate_predictions(valid_data)
    valid_map = compute_ap(valid_data)

    # ---- 2. Чистые метрики для test1 ----
    print("\n--- Running inference on TEST1 (clean) ---")
    t0 = time.time()
    test_clean_data = run_inference_on_dataset(model, test_items, degrade_fn=None)
    print(f"  Done in {time.time()-t0:.1f}s")
    test_clean_metrics = evaluate_predictions(test_clean_data)
    test_clean_map = compute_ap(test_clean_data)

    # ---- 3. Деградации на test1 ----
    deg_names = [d for d in DEGRADATIONS if d != 'clean']
    degraded_results = {}  # каждый элемент: {'metrics': {'Precision':..., 'Recall':...}, 'mAP': ...}
    for deg_name in deg_names:
        print(f"\n--- Applying degradation: {deg_name} on test1 ---")
        degrade_fn = DEGRADATIONS[deg_name]
        t0 = time.time()
        deg_data = run_inference_on_dataset(model, test_items, degrade_fn=degrade_fn)
        print(f"  Inference done in {time.time()-t0:.1f}s")
        metrics = evaluate_predictions(deg_data)
        mAP = compute_ap(deg_data)
        degraded_results[deg_name] = {'metrics': metrics, 'mAP': mAP}

    # ================= ВЫВОД ТАБЛИЦ =================
    print("\n" + "="*90)
    print("ТАБЛИЦА 1: Сравнение чистых изображений (средние метрики): VALID vs TEST1")
    print("="*90)
    # Заголовки: Metric, valid, test1, Delta
    print(f"{'Metric':<15} {'valid':>12} {'test1':>12} {'Delta (test1-valid)':>20}")
    print("-" * 60)

    # Precision
    p_valid = valid_metrics['Precision']
    p_test = test_clean_metrics['Precision']
    delta_p = p_test - p_valid
    print(f"{'Precision':<15} {p_valid:>12.4f} {p_test:>12.4f} {delta_p:>+20.4f}")

    # Recall
    r_valid = valid_metrics['Recall']
    r_test = test_clean_metrics['Recall']
    delta_r = r_test - r_valid
    print(f"{'Recall':<15} {r_valid:>12.4f} {r_test:>12.4f} {delta_r:>+20.4f}")

    # mAP
    map_valid = valid_map
    map_test = test_clean_map
    delta_map = map_test - map_valid
    print(f"{'mAP@0.5':<15} {map_valid:>12.4f} {map_test:>12.4f} {delta_map:>+20.4f}")

    print("\n" + "="*130)
    print("ТАБЛИЦА 2: Влияние деградаций на TEST1 (средние метрики)")
    print("="*130)
    # Заголовок: clean, затем для каждой деградации: Δ тип и значение
    header2 = f"{'Metric':<15} {'clean':>12}"
    for d in deg_names:
        header2 += f" {'Δ '+d:>14} {d:>14}"
    print(header2)
    print("-" * (15 + 12 + len(deg_names)*30))

    # Precision
    p_clean = test_clean_metrics['Precision']
    row = f"{'Precision':<15} {p_clean:>12.4f}"
    for d in deg_names:
        p_deg = degraded_results[d]['metrics']['Precision']
        delta = p_deg - p_clean
        row += f" {delta:>+14.4f} {p_deg:>14.4f}"
    print(row)

    # Recall
    r_clean = test_clean_metrics['Recall']
    row = f"{'Recall':<15} {r_clean:>12.4f}"
    for d in deg_names:
        r_deg = degraded_results[d]['metrics']['Recall']
        delta = r_deg - r_clean
        row += f" {delta:>+14.4f} {r_deg:>14.4f}"
    print(row)

    # mAP
    map_clean = test_clean_map
    row = f"{'mAP@0.5':<15} {map_clean:>12.4f}"
    for d in deg_names:
        map_deg = degraded_results[d]['mAP']
        delta = map_deg - map_clean
        row += f" {delta:>+14.4f} {map_deg:>14.4f}"
    print(row)

    print("\nDone.")

if __name__ == '__main__':
    freeze_support()
    main()