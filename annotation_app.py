#!/usr/bin/env python3
"""
PPE Dataset Annotation Tool.
Shows images where YOLO model made mistakes, allows ground truth correction.

Classes are loaded from dataset/data.yaml.
"""

import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import traceback
import queue
import threading
import yaml
import torch
import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO

DATASET_DIR = Path("dataset")
MODEL_PATH = "best_model_ppe_3class_blur_noise_alb.pt"

with open(DATASET_DIR / "data.yaml") as _f:
    _cfg = yaml.safe_load(_f)
CLASS_NAMES = _cfg['names']
_PALETTE = ['#00ff00', '#ff0000', '#0000ff', '#ffff00', '#ff00ff', '#00ffff', '#ff8000']
CLASS_COLORS = [_PALETTE[i % len(_PALETTE)] for i in range(len(CLASS_NAMES))]
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
CANVAS_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}


def yolo_to_pixels(cls_id, xc, yc, w, h, img_w, img_h):
    x1 = (xc - w / 2) * img_w
    y1 = (yc - h / 2) * img_h
    x2 = (xc + w / 2) * img_w
    y2 = (yc + h / 2) * img_h
    return int(cls_id), x1, y1, x2, y2


def pixels_to_yolo_norm(x1, y1, x2, y2, img_w, img_h):
    xc = ((x1 + x2) / 2) / img_w
    yc = ((y1 + y2) / 2) / img_h
    w = abs(x2 - x1) / img_w
    h = abs(y2 - y1) / img_h
    return xc, yc, w, h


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


def write_yolo_labels(path, boxes):
    with open(path, 'w') as f:
        for b in boxes:
            f.write(f"{b['cls']} {b['xc']:.6f} {b['yc']:.6f} {b['w']:.6f} {b['h']:.6f}\n")


def compute_iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (area1 + area2 - inter)


def find_dataset_images(dataset_dir):
    items = []
    for split in ('train', 'valid'):
        img_dir = dataset_dir / split / 'images'
        lbl_dir = dataset_dir / split / 'labels'
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            continue
        for f in sorted(img_dir.iterdir()):
            if f.suffix.lower() in IMAGE_EXTENSIONS:
                label_f = lbl_dir / (f.stem + '.txt')
                if label_f.exists():
                    items.append({
                        'image_path': f,
                        'label_path': label_f,
                        'split': split,
                    })
    return items

def find_dataset_images_custom(dataset_dir, split):
    items = []
    img_dir = dataset_dir / split / 'images'
    lbl_dir = dataset_dir / split / 'labels'
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        return items
    for f in sorted(img_dir.iterdir()):
        if f.suffix.lower() in IMAGE_EXTENSIONS:
            label_f = lbl_dir / (f.stem + '.txt')
            if label_f.exists():
                items.append({
                    'image_path': f,
                    'label_path': label_f,
                    'split': split,
                })
    return items


def scan_dataset(model, dataset_items, result_queue):
    mistakes_batch = []
    total = len(dataset_items)
    for idx, item in enumerate(dataset_items):
        img_path = item['image_path']
        lbl_path = item['label_path']
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        gt_boxes = read_yolo_labels(lbl_path)
        results = model(img_path, conf=CONF_THRESHOLD, verbose=False, device=DEVICE)
        pred_boxes = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].tolist()
                pred_boxes.append({
                    'cls': int(boxes.cls[i].item()),
                    'conf': float(boxes.conf[i].item()),
                    'x1': xyxy[0], 'y1': xyxy[1],
                    'x2': xyxy[2], 'y2': xyxy[3],
                    'added': False,
                })
        has_error = False
        gt_pixel = []
        for b in gt_boxes:
            _, x1, y1, x2, y2 = yolo_to_pixels(
                b['cls'], b['xc'], b['yc'], b['w'], b['h'], img_w, img_h)
            gt_pixel.append((b['cls'], x1, y1, x2, y2))
        pred_used = [False] * len(pred_boxes)
        for g_cls, gx1, gy1, gx2, gy2 in gt_pixel:
            best_iou = 0.0
            best_p = -1
            for pi, p in enumerate(pred_boxes):
                if pred_used[pi]:
                    continue
                iou = compute_iou(
                    (gx1, gy1, gx2, gy2),
                    (p['x1'], p['y1'], p['x2'], p['y2']))
                if iou > best_iou:
                    best_iou = iou
                    best_p = pi
            if best_p >= 0 and best_iou >= IOU_THRESHOLD:
                pred_used[best_p] = True
                if pred_boxes[best_p]['cls'] != g_cls:
                    has_error = True
            else:
                has_error = True
        if not all(pred_used):
            has_error = True
        if has_error:
            mistakes_batch.append({
                'image_path': img_path,
                'label_path': lbl_path,
                'gt_boxes': gt_boxes,
                'pred_boxes': pred_boxes,
                'img_w': img_w,
                'img_h': img_h,
                'split': item['split'],
            })
        if (idx + 1) % 100 == 0 or idx == total - 1:
            result_queue.put(('batch', mistakes_batch, idx + 1, total))
            mistakes_batch = []
    result_queue.put(('done', total))


class AnnotationApp:
    def __init__(self, root, result_queue, total_images):
        self.root = root
        self.root.title("PPE Annotation — fix ground truth where model erred")
        self.result_queue = result_queue
        self.total_images = total_images
        self.mistakes = []
        self.all_mistakes = []
        self.filter_no_det = False
        self.scanned = 0
        self.scan_complete = False
        self.current_idx = 0
        self.selected_idx = None
        self.add_box_mode = False
        self.is_dragging = False
        self.is_drawing = False
        self.drag_start = None
        self.temp_rect_id = None
        self.zoom_level = 1.0
        self.canvas_w = CANVAS_SIZE
        self.canvas_h = CANVAS_SIZE
        self.scale = 1.0
        self.off_x = 0
        self.off_y = 0
        self.img_w = 0
        self.img_h = 0
        self.img_rgb = None
        self._tkimg_gt = None
        self._tkimg_pred = None

        self._build_ui()
        self._poll_queue()

    def _build_ui(self):
        nav = ttk.Frame(self.root)
        nav.pack(fill=tk.X, padx=5, pady=4)
        ttk.Button(nav, text="\u25c0 Prev", command=self._prev).pack(side=tk.LEFT, padx=2)
        self.lbl_counter = ttk.Label(nav, text="0 / 0  (scanning...)")
        self.lbl_counter.pack(side=tk.LEFT, padx=12)
        ttk.Button(nav, text="Next \u25b6", command=self._next).pack(side=tk.LEFT, padx=2)
        ttk.Button(nav, text="Save", command=self._save_current).pack(side=tk.RIGHT, padx=2)
        ttk.Button(nav, text="Delete Image", command=self._delete_current_image).pack(side=tk.RIGHT, padx=2)
        self.btn_filter = ttk.Button(nav, text="No detections", command=self._toggle_filter)
        self.btn_filter.pack(side=tk.RIGHT, padx=2)

        body = ttk.Frame(self.root)
        body.pack(fill=tk.BOTH, expand=True, padx=5)

        left = ttk.LabelFrame(body, text="Ground Truth  (click-drag to move, Del to delete)")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        self.cv_gt = tk.Canvas(left, bg='#222')
        self.cv_gt.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        right = ttk.LabelFrame(body, text="Model Predictions  (read-only)")
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=2)
        self.cv_pred = tk.Canvas(right, bg='#222')
        self.cv_pred.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        tb = ttk.Frame(self.root)
        tb.pack(fill=tk.X, padx=5, pady=4)
        ttk.Label(tb, text="Class:").pack(side=tk.LEFT, padx=2)
        self.class_var = tk.StringVar(value=CLASS_NAMES[0])
        ttk.Combobox(tb, textvariable=self.class_var, values=CLASS_NAMES,
                      state='readonly', width=14).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb, text="Add Box", command=self._toggle_add).pack(side=tk.LEFT, padx=6)
        ttk.Button(tb, text="Delete Box", command=self._delete_selected).pack(side=tk.LEFT, padx=2)

        self.lbl_status = ttk.Label(tb, text="Ready")
        self.lbl_status.pack(side=tk.LEFT, padx=12)

        self.cv_gt.bind("<Button-1>", self._on_mouse_down)
        self.cv_gt.bind("<B1-Motion>", self._on_mouse_move)
        self.cv_gt.bind("<ButtonRelease-1>", self._on_mouse_up)
        self.cv_gt.bind("<Configure>", self._on_gt_resize)
        self.cv_gt.bind("<Control-MouseWheel>", self._on_zoom)
        self.cv_pred.bind("<Button-1>", self._on_pred_click)
        self.cv_pred.bind("<Control-MouseWheel>", self._on_zoom)
        self.root.bind("<Left>", lambda e: self._prev())
        self.root.bind("<Right>", lambda e: self._next())
        self.root.bind("<Delete>", lambda e: self._delete_selected())
        self.root.bind("<BackSpace>", lambda e: self._delete_selected())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -----------------------------------------------------------------
    # Image loading and drawing
    # -----------------------------------------------------------------
    def _load_image(self):
        if not self.mistakes or self.current_idx >= len(self.mistakes):
            return
        info = self.mistakes[self.current_idx]
        self._update_counter()
        img_bgr = cv2.imread(str(info['image_path']))
        if img_bgr is None:
            self._status(f"FAILED to load {info['image_path'].name}")
            return
        self.img_w = info['img_w']
        self.img_h = info['img_h']
        self.img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self.zoom_level = 1.0
        self.canvas_w = self.cv_gt.winfo_width()
        self.canvas_h = self.cv_gt.winfo_height()
        if self.canvas_w <= 1:
            self.canvas_w = CANVAS_SIZE
        if self.canvas_h <= 1:
            self.canvas_h = CANVAS_SIZE
        self._redraw_both()
        self.selected_idx = None
        self.add_box_mode = False

    def _draw_gt_boxes(self):
        info = self.mistakes[self.current_idx]
        self.cv_gt.delete("gt_box", "gt_label")
        for i, b in enumerate(info['gt_boxes']):
            _, x1, y1, x2, y2 = yolo_to_pixels(
                b['cls'], b['xc'], b['yc'], b['w'], b['h'], self.img_w, self.img_h)
            sx1 = x1 * self.scale + self.off_x
            sy1 = y1 * self.scale + self.off_y
            sx2 = x2 * self.scale + self.off_x
            sy2 = y2 * self.scale + self.off_y
            color = CLASS_COLORS[b['cls'] % len(CLASS_COLORS)]
            self.cv_gt.create_rectangle(sx1, sy1, sx2, sy2, outline=color, width=2, tags="gt_box")
            cid = b['cls']
            label = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"c{cid}"
            self.cv_gt.create_text(sx1 + 3, sy1 - 12, text=label, anchor=tk.NW,
                                    fill=color, font=('Segoe UI', 8, 'bold'), tags="gt_label")

    def _draw_pred_boxes(self):
        info = self.mistakes[self.current_idx]
        for b in info['pred_boxes']:
            sx1 = b['x1'] * self.scale + self.off_x
            sy1 = b['y1'] * self.scale + self.off_y
            sx2 = b['x2'] * self.scale + self.off_x
            sy2 = b['y2'] * self.scale + self.off_y
            color = CLASS_COLORS[b['cls'] % len(CLASS_COLORS)]
            if b.get('added', False):
                self.cv_pred.create_rectangle(sx1, sy1, sx2, sy2, outline=color, width=3)
            else:
                self.cv_pred.create_rectangle(sx1, sy1, sx2, sy2, outline=color, width=2, dash=(5, 3))
            cid = b['cls']
            label = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"c{cid}"
            label = f"{label} {b['conf']:.2f}"
            self.cv_pred.create_text(sx1 + 3, sy1 - 12, text=label, anchor=tk.NW,
                                      fill=color, font=('Segoe UI', 8, 'bold'))

    # -----------------------------------------------------------------
    # Zoom and resize
    # -----------------------------------------------------------------
    def _redraw_both(self):
        fit_scale = min(self.canvas_w / self.img_w, self.canvas_h / self.img_h)
        self.scale = fit_scale * self.zoom_level
        self.off_x = (self.canvas_w - self.img_w * self.scale) // 2
        self.off_y = (self.canvas_h - self.img_h * self.scale) // 2

        disp = cv2.resize(self.img_rgb, (0, 0), fx=self.scale, fy=self.scale)
        self._tkimg_gt = ImageTk.PhotoImage(Image.fromarray(disp))
        self._tkimg_pred = ImageTk.PhotoImage(Image.fromarray(disp))

        self.cv_gt.delete("all")
        self.cv_pred.delete("all")
        self.cv_gt.create_image(self.off_x, self.off_y, anchor=tk.NW, image=self._tkimg_gt)
        self.cv_pred.create_image(self.off_x, self.off_y, anchor=tk.NW, image=self._tkimg_pred)

        self._draw_gt_boxes()
        self._draw_pred_boxes()

    def _on_zoom(self, event):
        if self.img_rgb is None:
            return
        mouse_x = event.x
        mouse_y = event.y
        img_x = (mouse_x - self.off_x) / self.scale
        img_y = (mouse_y - self.off_y) / self.scale
        self.zoom_level *= 1.1 if event.delta > 0 else 1 / 1.1
        self.zoom_level = max(0.1, min(10.0, self.zoom_level))
        fit_scale = min(self.canvas_w / self.img_w, self.canvas_h / self.img_h)
        self.scale = fit_scale * self.zoom_level
        self.off_x = mouse_x - img_x * self.scale
        self.off_y = mouse_y - img_y * self.scale
        self._redraw_both()

    def _on_gt_resize(self, event):
        if self.img_rgb is not None and (event.width != self.canvas_w or event.height != self.canvas_h):
            self.canvas_w = event.width
            self.canvas_h = event.height
            self._redraw_both()

    # -----------------------------------------------------------------
    # Mouse handlers for ground-truth canvas
    # -----------------------------------------------------------------
    def _on_mouse_down(self, e):
        if not self.mistakes:
            return
        if self.add_box_mode:
            self.is_drawing = True
            self.drag_start = (e.x, e.y)
            self.temp_rect_id = self.cv_gt.create_rectangle(
                e.x, e.y, e.x, e.y, outline='yellow', width=2, dash=(3, 2))
            return

        info = self.mistakes[self.current_idx]
        for i in range(len(info['gt_boxes']) - 1, -1, -1):
            b = info['gt_boxes'][i]
            _, x1, y1, x2, y2 = yolo_to_pixels(
                b['cls'], b['xc'], b['yc'], b['w'], b['h'], self.img_w, self.img_h)
            sx1 = x1 * self.scale + self.off_x
            sy1 = y1 * self.scale + self.off_y
            sx2 = x2 * self.scale + self.off_x
            sy2 = y2 * self.scale + self.off_y
            pad = 4
            if sx1 - pad <= e.x <= sx2 + pad and sy1 - pad <= e.y <= sy2 + pad:
                self.selected_idx = i
                self.is_dragging = True
                self.drag_start = (e.x, e.y)
                self._highlight_selected()
                cid = b['cls']
                label = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"c{cid}"
                self._status(f"Selected box {i} ({label})")
                return

        self.selected_idx = None
        self._highlight_selected()
        self._status("No box selected")

    def _on_mouse_move(self, e):
        if self.is_drawing:
            if self.temp_rect_id:
                x0, y0 = self.drag_start
                self.cv_gt.coords(self.temp_rect_id, x0, y0, e.x, e.y)
            return

        if self.is_dragging and self.selected_idx is not None:
            info = self.mistakes[self.current_idx]
            b = info['gt_boxes'][self.selected_idx]
            cx = b['xc'] * self.img_w * self.scale + self.off_x
            cy = b['yc'] * self.img_h * self.scale + self.off_y
            dx = e.x - self.drag_start[0]
            dy = e.y - self.drag_start[1]
            self.drag_start = (e.x, e.y)
            cx += dx
            cy += dy
            hw = b['w'] * self.img_w * self.scale / 2
            hh = b['h'] * self.img_h * self.scale / 2
            img_l = self.off_x
            img_r = self.off_x + self.img_w * self.scale
            img_t = self.off_y
            img_b = self.off_y + self.img_h * self.scale
            cx = max(img_l + hw, min(img_r - hw, cx)) if hw < (img_r - img_l) / 2 else (img_l + img_r) / 2
            cy = max(img_t + hh, min(img_b - hh, cy)) if hh < (img_b - img_t) / 2 else (img_t + img_b) / 2
            b['xc'] = (cx - self.off_x) / self.img_w / self.scale
            b['yc'] = (cy - self.off_y) / self.img_h / self.scale
            b['xc'] = max(0.0, min(1.0, b['xc']))
            b['yc'] = max(0.0, min(1.0, b['yc']))
            self._draw_gt_boxes()
            self._highlight_selected()

    def _on_mouse_up(self, e):
        if self.is_drawing:
            self.is_drawing = False
            if self.temp_rect_id:
                self.cv_gt.delete(self.temp_rect_id)
                self.temp_rect_id = None
            x0, y0 = self.drag_start
            x1, y1 = e.x, e.y
            if x0 > x1:
                x0, x1 = x1, x0
            if y0 > y1:
                y0, y1 = y1, y0
            if abs(x1 - x0) < 8 or abs(y1 - y0) < 8:
                self._status("Box too small, ignored")
                return
            ix1 = (x0 - self.off_x) / self.scale
            iy1 = (y0 - self.off_y) / self.scale
            ix2 = (x1 - self.off_x) / self.scale
            iy2 = (y1 - self.off_y) / self.scale
            ix1 = max(0, min(self.img_w, ix1))
            iy1 = max(0, min(self.img_h, iy1))
            ix2 = max(0, min(self.img_w, ix2))
            iy2 = max(0, min(self.img_h, iy2))
            xc, yc, w, h = pixels_to_yolo_norm(ix1, iy1, ix2, iy2, self.img_w, self.img_h)
            cls_name = self.class_var.get()
            cls_id = CLASS_NAMES.index(cls_name) if cls_name in CLASS_NAMES else 0
            info = self.mistakes[self.current_idx]
            info['gt_boxes'].append({'cls': cls_id, 'xc': xc, 'yc': yc, 'w': w, 'h': h})
            self._draw_gt_boxes()
            self._status(f"Added {cls_name} box")
        self.is_dragging = False

    # -----------------------------------------------------------------
    # Selection highlight
    # -----------------------------------------------------------------
    def _highlight_selected(self):
        self.cv_gt.delete("sel_highlight")
        if self.selected_idx is None:
            return
        info = self.mistakes[self.current_idx]
        if self.selected_idx >= len(info['gt_boxes']):
            return
        b = info['gt_boxes'][self.selected_idx]
        _, x1, y1, x2, y2 = yolo_to_pixels(
            b['cls'], b['xc'], b['yc'], b['w'], b['h'], self.img_w, self.img_h)
        sx1 = x1 * self.scale + self.off_x
        sy1 = y1 * self.scale + self.off_y
        sx2 = x2 * self.scale + self.off_x
        sy2 = y2 * self.scale + self.off_y
        self.cv_gt.create_rectangle(sx1 - 3, sy1 - 3, sx2 + 3, sy2 + 3,
                                     outline='yellow', width=3, tags="sel_highlight")

    # -----------------------------------------------------------------
    # Pred-click toggle
    # -----------------------------------------------------------------
    def _on_pred_click(self, e):
        if not self.mistakes:
            self._status("Scanning in progress — no images yet")
            return
        info = self.mistakes[self.current_idx]
        for i in range(len(info['pred_boxes']) - 1, -1, -1):
            b = info['pred_boxes'][i]
            sx1 = b['x1'] * self.scale + self.off_x
            sy1 = b['y1'] * self.scale + self.off_y
            sx2 = b['x2'] * self.scale + self.off_x
            sy2 = b['y2'] * self.scale + self.off_y
            pad = 4
            if sx1 - pad <= e.x <= sx2 + pad and sy1 - pad <= e.y <= sy2 + pad:
                if not b['added']:
                    xc, yc, w, h = pixels_to_yolo_norm(
                        b['x1'], b['y1'], b['x2'], b['y2'], self.img_w, self.img_h)
                    info['gt_boxes'].append({
                        'cls': b['cls'],
                        'xc': xc, 'yc': yc, 'w': w, 'h': h,
                        '_pred_ref': i,
                    })
                    b['added'] = True
                    self._status(f"Added {CLASS_NAMES[b['cls']]} prediction to ground truth")
                else:
                    info['gt_boxes'] = [
                        g for g in info['gt_boxes'] if g.get('_pred_ref') != i
                    ]
                    b['added'] = False
                    self._status("Removed prediction from ground truth")
                self._redraw_both()
                return
        self._status("No prediction box selected")

    # -----------------------------------------------------------------
    # Scan queue polling
    # -----------------------------------------------------------------
    def _update_counter(self):
        if self.mistakes:
            base = f"{self.current_idx + 1} / {len(self.mistakes)}"
        else:
            base = "0 / 0"
        if self.scan_complete:
            self.lbl_counter.config(text=base)
        else:
            self.lbl_counter.config(text=f"{base}  (scanning {self.scanned}/{self.total_images})")

    def _poll_queue(self):
        try:
            while True:
                msg = self.result_queue.get_nowait()
                if msg[0] == 'batch':
                    _, batch, scanned, total = msg
                    if batch:
                        self.all_mistakes.extend(batch)
                        first_load = not self.mistakes
                        for item in batch:
                            if not self.filter_no_det or not item['pred_boxes']:
                                self.mistakes.append(item)
                        self.scanned = scanned
                        if first_load and self.mistakes:
                            self.current_idx = 0
                            self._load_image()
                    self._update_counter()
                elif msg[0] == 'done':
                    self.scan_complete = True
                    self._update_counter()
                    if not self.mistakes:
                        self._status("No mistakes found — scan complete")
        except queue.Empty:
            pass
        self.root.after(200, self._poll_queue)

    # -----------------------------------------------------------------
    # Actions / navigation
    # -----------------------------------------------------------------
    def _toggle_filter(self):
        self._save_current()
        self.filter_no_det = not self.filter_no_det
        if self.filter_no_det:
            self.mistakes = [m for m in self.all_mistakes if not m['pred_boxes']]
            self._status("Filter ON — showing only images with no detections")
        else:
            self.mistakes = list(self.all_mistakes)
            self._status("Filter OFF — showing all images")
        self.current_idx = 0
        if self.mistakes:
            self._load_image()
        else:
            self.cv_gt.delete("all")
            self.cv_pred.delete("all")
            self._update_counter()

    def _toggle_add(self):
        self.add_box_mode = not self.add_box_mode
        if self.add_box_mode:
            self._status("Click and drag to draw a new box")
            self.selected_idx = None
            self._highlight_selected()
        else:
            self._status("Ready")

    def _delete_selected(self):
        if self.selected_idx is None:
            return
        info = self.mistakes[self.current_idx]
        if 0 <= self.selected_idx < len(info['gt_boxes']):
            del info['gt_boxes'][self.selected_idx]
            self.selected_idx = None
            self._draw_gt_boxes()
            self._status("Box deleted")

    def _delete_current_image(self):
        if not self.mistakes or self.current_idx >= len(self.mistakes):
            return
        info = self.mistakes[self.current_idx]
        confirm = messagebox.askyesno(
            "Delete Image",
            f"Delete {info['image_path'].name}\nand its label file?",
            icon='warning')
        if not confirm:
            return
        try:
            info['image_path'].unlink(missing_ok=True)
            info['label_path'].unlink(missing_ok=True)
        except Exception:
            traceback.print_exc()
            self._status("ERROR deleting files")
            return
        self._status(f"Deleted {info['image_path'].name}")
        img_path = info['image_path']
        self.all_mistakes = [m for m in self.all_mistakes if m['image_path'] != img_path]
        del self.mistakes[self.current_idx]
        if self.current_idx >= len(self.mistakes) and self.current_idx > 0:
            self.current_idx -= 1
        if self.mistakes:
            self._load_image()
        else:
            self.cv_gt.delete("all")
            self.cv_pred.delete("all")
            self._update_counter()
            self._status("No more images")

    def _save_current(self):
        if not self.mistakes or self.current_idx >= len(self.mistakes):
            return
        info = self.mistakes[self.current_idx]
        try:
            write_yolo_labels(info['label_path'], info['gt_boxes'])
            self._status(f"Saved -> {info['label_path'].name}")
        except Exception:
            traceback.print_exc()
            self._status(f"ERROR saving {info['label_path'].name}")

    def _prev(self):
        if self.current_idx > 0:
            self._save_current()
            self.current_idx -= 1
            self._load_image()

    def _next(self):
        if self.current_idx < len(self.mistakes) - 1:
            self._save_current()
            self.current_idx += 1
            self._load_image()

    def _status(self, text):
        self.lbl_status.config(text=text)
        self.root.update_idletasks()

    def _on_close(self):
        print("Shutting down...")
        try:
            self._save_current()
        except Exception:
            traceback.print_exc()
        self.root.destroy()


def main():
    print("=" * 55)
    print("  PPE Annotation Tool")
    print("=" * 55)

    print(f"\nLoading model (device: {'cuda' if DEVICE == 0 else 'cpu'})...")
    model = YOLO(MODEL_PATH)
    if DEVICE == 0:
        model.to('cuda')

    print("\nScanning dataset for mistakes in background...")
    #items = find_dataset_images(DATASET_DIR)
    items = find_dataset_images_custom(DATASET_DIR, "test1")
    print(f"  Found {len(items)} labeled images")

    result_queue = queue.Queue()
    scan_thread = threading.Thread(
        target=scan_dataset,
        args=(model, items, result_queue),
        daemon=True,
    )
    scan_thread.start()

    print("\nStarting GUI (results appear as they load)...")
    root = tk.Tk()
    root.geometry("1350x730+100+50")
    app = AnnotationApp(root, result_queue, len(items))
    root.mainloop()
    print("Done.")


if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()
