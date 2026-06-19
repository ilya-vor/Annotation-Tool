#!/usr/bin/env python3
import cv2
from pathlib import Path
from multiprocessing import freeze_support

TEST_IMG_DIR = Path("dataset/test/images")
TEST_LBL_DIR = Path("dataset/test/labels")
TARGET_SIZE = 640
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}


def read_yolo_labels(path):
    boxes = []
    if path.exists():
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    boxes.append([float(x) for x in parts])
    return boxes


def write_yolo_labels(path, boxes):
    with open(path, 'w') as f:
        for b in boxes:
            f.write(' '.join(f'{x:.6f}' for x in b) + '\n')


def letterbox(img, size):
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas = cv2.copyMakeBorder(resized, top, size - nh - top, left, size - nw - left,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return canvas, scale, top, left


def transform_labels(boxes, orig_w, orig_h, scale, top, left):
    new_boxes = []
    for b in boxes:
        cls_id = int(b[0])
        xc, yc, w, h = b[1], b[2], b[3], b[4]
        px = xc * orig_w * scale + left
        py = yc * orig_h * scale + top
        pw = w * orig_w * scale
        ph = h * orig_h * scale
        new_boxes.append([cls_id, px / TARGET_SIZE, py / TARGET_SIZE, pw / TARGET_SIZE, ph / TARGET_SIZE])
    return new_boxes


def main():
    # --- удаляем изображения без разметки ---
    removed = 0
    for p in sorted(TEST_IMG_DIR.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl = TEST_LBL_DIR / (p.stem + '.txt')
        boxes = read_yolo_labels(lbl)
        if not boxes:
            p.unlink(missing_ok=True)
            lbl.unlink(missing_ok=True)
            removed += 1
    if removed:
        print(f"  Removed {removed} images without labels")

    paths = sorted(f for f in TEST_IMG_DIR.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
    print(f"Processing {len(paths)} images in {TEST_IMG_DIR}...")

    for idx, p in enumerate(paths):
        img = cv2.imread(str(p))
        if img is None:
            print(f"  SKIP (unreadable): {p.name}")
            continue
        orig_h, orig_w = img.shape[:2]
        if orig_h == TARGET_SIZE and orig_w == TARGET_SIZE:
            continue
        canvas, scale, top, left = letterbox(img, TARGET_SIZE)
        cv2.imwrite(str(p), canvas)

        lbl_path = TEST_LBL_DIR / (p.stem + '.txt')
        boxes = read_yolo_labels(lbl_path)
        if boxes:
            new_boxes = transform_labels(boxes, orig_w, orig_h, scale, top, left)
            write_yolo_labels(lbl_path, new_boxes)

        if (idx + 1) % 200 == 0:
            print(f"  [{idx + 1}/{len(paths)}]")

    print("Done.")


if __name__ == '__main__':
    freeze_support()
    main()
