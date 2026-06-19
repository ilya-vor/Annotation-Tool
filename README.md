# YOLO11 Detection — Annotation Tool

YOLO11-based detection with classes defined in `dataset/data.yaml`. Includes a dataset annotation GUI, training pipeline, inference, and evaluation.

## Quick Start

```bash
pip install ultralytics torch albumentations opencv-python pillow
python annotation_app.py
```

Requires a display (tkinter). Launches a GUI that scans images, finds where the model's predictions disagree with ground truth, and lets you fix labels interactively.

## Dataset structure

```
dataset/
├── data.yaml          # nc: <N>, names: [<class0>, <class1>, ...]
├── train/images/      # training images
├── train/labels/      # YOLO .txt labels
├── valid/images/      # validation images
├── valid/labels/
├── test1/images/      # images scanned by annotation_app.py (hardcoded)
└── test1/labels/
```

Classes, names, and display colours are loaded from `dataset/data.yaml` at runtime. No hardcoded class lists anywhere.

## Annotation App (`annotation_app.py`)

A tkinter GUI that helps correct ground-truth labels where the model makes mistakes.

### How it works

1. Loads a trained model and runs inference on every labeled image.
2. Matches predictions to ground-truth boxes by IoU (threshold: 0.5).
3. Flags images with mismatched class, unmatched GT, or unmatched prediction.
4. Shows them one by one in a side-by-side viewer (GT left, predictions right).

### Features

| Action | How |
|---|---|
| Navigate | Prev/Next buttons, or Left/Right arrows |
| Save | Auto-saves on Prev/Next/Close; manual "Save" button |
| Drag box | Click and drag on GT canvas to reposition a box |
| Delete box | Select a box, press Delete/Backspace, or use "Delete Box" button |
| Add box | Click "Add Box", then click-drag on GT canvas to draw a new box |
| Add prediction to GT | Click a prediction box on the right canvas — it gets copied to GT |
| Remove prediction from GT | Click again to remove it |
| Zoom | Ctrl+scroll wheel |
| Filter no-detections | "No detections" toggle — shows only images where model found nothing |
| Delete image + label | "Delete Image" button removes both files from disk |
| Class selector | Dropdown in the bottom bar for "Add Box" class — populated from `data.yaml` |

### Configuration (top of `annotation_app.py`)

| Constant | Default | Description |
|---|---|---|
| `CONF_THRESHOLD` | 0.25 | Confidence threshold for inference |
| `IOU_THRESHOLD` | 0.5 | IoU threshold for prediction↔GT matching |
| `CANVAS_SIZE` | 640 | Default canvas size |
| `DATASET_DIR` | `dataset/` | Root dataset directory |

`CLASS_NAMES` and `CLASS_COLORS` are loaded from `DATASET_DIR/data.yaml` — no need to edit the script when changing class set.

## Other scripts

| Script | Purpose |
|---|---|
| `main.py` | Train the model (hardcoded hyperparams). Classes from `data.yaml`. |
| `select_best.py` | Run inference on all images, copy top 1000 by F1@0.5 to `dataset/test/` |
| `test.py` | Evaluate model on clean + 5 degraded versions (overexposure, occlusion, motion blur, glare, smoke/haze) |
| `predict_one.py` | Run inference on a single image |

## Adding a new class or changing classes

1. Update `dataset/data.yaml` — set `nc` and `names` to your classes.
2. Add corresponding labels to your images (YOLO format: `cls_id xc yc w h`).
3. Retrain the model: `python main.py`.
4. The annotation app and all other scripts pick up the new class list automatically.

## Model

- Architecture: YOLO11 (nano — `yolo11n.pt`)
- Trained with custom Albumentations: `GaussianBlur` + `GaussNoise`
- Model weights path is set in each script (currently `best_model_ppe_3class_blur_noise_alb.pt`)

## Notes

- GPU auto-detected (falls back to CPU).
- All scripts use `freeze_support()` for Windows multiprocessing — do not remove.
- No pinned dependencies, no `requirements.txt`.
- No `.gitignore` — `__pycache__/`, `runs/`, `*.pt`, `labels.cache` are all tracked.
- `annotation_app.py` currently scans `dataset/test1/` (hardcoded in `main()`).
