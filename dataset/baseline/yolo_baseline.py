import os
import shutil
import cv2
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from baseline.metrics import CommonEvaluator
from baseline.utils_io import cv2_imread_safe, cv2_imwrite_safe

class YOLOBaselineRunner:
    """
    베이스라인 2: Ultralytics YOLO 기본 설정 파이프라인
    - 설계안 기반: 딥러닝 기준선이자 주력 모델의 출발점
    - 누수 비교 실험: (1) 무작위 분할(가이드북 조건) vs (2) 그룹 분할(우리 방식)
    - 공통 평가 틀(CommonEvaluator)과 연동하여 동일한 잣대로 평가
    """
    def __init__(self, workspace_dir: str):
        self.workspace_dir = workspace_dir
        self.yolo_data_root = os.path.join(workspace_dir, "yolo_datasets")

    def prepare_yolo_data(self, split_dict: Dict[str, pd.DataFrame], experiment_name: str) -> str:
        """
        Train 및 Val 분할을 Ultralytics YOLO 형식의 디렉토리 구조 및 data.yaml로 준비.
        Directory Structure:
            yolo_datasets/<exp_name>/
                images/train, images/val
                labels/train, labels/val
                data.yaml
        """
        exp_dir = os.path.join(self.yolo_data_root, experiment_name)
        if os.path.exists(exp_dir):
            shutil.rmtree(exp_dir)

        img_train_dir = os.path.join(exp_dir, "images", "train")
        img_val_dir = os.path.join(exp_dir, "images", "val")
        lbl_train_dir = os.path.join(exp_dir, "labels", "train")
        lbl_val_dir = os.path.join(exp_dir, "labels", "val")

        for d in [img_train_dir, img_val_dir, lbl_train_dir, lbl_val_dir]:
            os.makedirs(d, exist_ok=True)

        for phase, df_phase in [('train', split_dict['train']), ('val', split_dict['val'])]:
            cur_img_dir = img_train_dir if phase == 'train' else img_val_dir
            cur_lbl_dir = lbl_train_dir if phase == 'train' else lbl_val_dir

            for _, row in df_phase.iterrows():
                src_img = row['image_path']
                src_lbl = row['label_path']
                img_id = row['image_id']

                if src_img and os.path.exists(src_img):
                    dst_img = os.path.join(cur_img_dir, f"{img_id}.jpg")
                    img = cv2_imread_safe(src_img, cv2.IMREAD_UNCHANGED)
                    if img is not None:
                        cv2_imwrite_safe(dst_img, img)

                if src_lbl and os.path.exists(src_lbl):
                    dst_lbl = os.path.join(cur_lbl_dir, f"{img_id}.txt")
                    shutil.copy(src_lbl, dst_lbl)

        # Write data.yaml
        yaml_path = os.path.join(exp_dir, "data.yaml")
        abs_exp_path = os.path.abspath(exp_dir).replace('\\', '/')
        yaml_content = f"""path: {abs_exp_path}
train: images/train
val: images/val

names:
  0: defect
"""
        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)

        return yaml_path

    def train_baseline(self, data_yaml: str, epochs: int = 15, imgsz: int = 512, batch: int = 4, device: str = 'cpu') -> Any:
        """Ultralytics YOLOv8n 기본 설정 학습."""
        from ultralytics import YOLO
        # Initialize default nano model (lightweight baseline suitable for Colab T4 / CPU)
        model = YOLO('yolov8n.pt')
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            verbose=False,
            workers=0,  # Windows safe
            plots=False
        )
        return model

    def predict_and_evaluate(self, model: Any, val_df: pd.DataFrame, evaluator: CommonEvaluator) -> Dict[str, Any]:
        """
        학습된 YOLO 모델을 검증 데이터에 추론하고 CommonEvaluator로 공통 평가지표 산출.
        """
        predictions = {}
        ground_truths = {}
        metadata = {}

        for _, row in val_df.iterrows():
            img_id = row['image_id']
            img_path = row['image_path']
            metadata[img_id] = {
                'equipment': row['equipment'],
                'product': row['product_id'],
                'is_hard': row.get('is_hard', False)
            }

            if not img_path or not os.path.exists(img_path):
                continue

            # Load image
            img = cv2_imread_safe(img_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            h, w = img.shape[:2]

            # Parse ground truth
            gt_boxes = []
            for xc, yc, bw, bh in row['yolo_boxes']:
                x1 = (xc - bw / 2.0) * w
                y1 = (yc - bh / 2.0) * h
                x2 = (xc + bw / 2.0) * w
                y2 = (yc + bh / 2.0) * h
                gt_boxes.append([x1, y1, x2, y2])
            ground_truths[img_id] = np.array(gt_boxes, dtype=float) if gt_boxes else np.empty((0, 4), dtype=float)

            # Run YOLO prediction
            results = model.predict(img, conf=0.15, iou=0.5, verbose=False)
            pred_boxes = []
            if results and len(results) > 0:
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    pred_boxes = xyxy.tolist()
            predictions[img_id] = np.array(pred_boxes, dtype=float) if pred_boxes else np.empty((0, 4), dtype=float)

        # Run CommonEvaluator
        eval_results = evaluator.evaluate(predictions, ground_truths, metadata)
        return eval_results
