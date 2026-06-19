#!/usr/bin/env python3
"""
Обучение YOLO для детекции PPE с аугментациями blur/noise.
Классы загружаются из dataset/data.yaml.
"""

import yaml
import torch
import shutil
from pathlib import Path
from ultralytics import YOLO
from ultralytics.data.augment import Albumentations  # необходимо для совместимости
import albumentations as A

def main():
    # Проверка GPU
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ========== НАСТРОЙКА АУГМЕНТАЦИЙ ==========
    # Список дополнительных трансформаций из albumentations
    # p — вероятность применения
    my_augmentations = [
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),   # размытие по Гауссу
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.4), # гауссов шум
    ]
    print("✅ Дополнительные аугментации (blur, noise) настроены через Albumentations")

    # ========== ГИПЕРПАРАМЕТРЫ ==========
    data_yaml = "dataset/data.yaml"
    model = YOLO("yolo11n.pt")        # можно заменить на yolo11l.pt или yolo11x.pt
    device = 0 if torch.cuda.is_available() else 'cpu'

    hyperparams = {
        # Основные параметры
        'data': data_yaml,
        'device': device,
        'epochs': 100,
        'batch': 32,
        'imgsz': 640,
        'workers': 12,
        'patience': 50,
        'optimizer': 'AdamW',
        'lr0': 0.001,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'cos_lr': True,
        
        # Функции потерь (стандартные значения)
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        
        # Регуляризация
        'dropout': 0.0,
        'amp': True,               # автоматическая смешанная точность
        'cache': False,            # не кэшируем все изображения в RAM
        
        # Логирование и сохранение
        'save': True,
        'save_period': 10,
        'plots': True,
        'verbose': True,
        'exist_ok': True,
        'project': 'runs/train',
        'name': 'ppe_3class_blur_noise_alb',
        
        # Стандартные аугментации YOLO
        'mosaic': 1.0,
        'close_mosaic': 15,
        'mixup': 0.2,
        'copy_paste': 0.3,
        'fliplr': 0.5,
        'flipud': 0.0,
        'degrees': 10.0,
        'shear': 5.0,
        'scale': 0.8,
        'hsv_h': 0.02,
        'hsv_s': 0.2,
        'hsv_v': 0.25,
        
        # КЛЮЧЕВОЙ МОМЕНТ: передаём список кастомных аугментаций в параметр augmentations (во множественном числе)
        'augmentations': my_augmentations,
    }

    # ========== ЗАПУСК ОБУЧЕНИЯ ==========
    print("\n🚀 Начинаем обучение с blur и noise (Albumentations)...")
    with open(data_yaml) as _f:
        _cfg = yaml.safe_load(_f)
    print(f"Модель: yolo11n.pt, классы: {', '.join(_cfg['names'])}")
    
    results = model.train(**hyperparams)
    
    # Сохраняем лучшую модель в текущую директорию
    best_model_path = Path(results.save_dir) / 'weights' / 'best.pt'
    if best_model_path.exists():
        shutil.copy(best_model_path, 'best_model_ppe_3class_blur_noise_alb.pt')
        print(f"✅ Лучшая модель сохранена как 'best_model_ppe_3class_blur_noise_alb.pt'")
    
    print(f"\n📁 Логи и графики: {results.save_dir}")
    print("🎉 Обучение завершено!")

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()