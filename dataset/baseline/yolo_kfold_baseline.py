import os
import shutil
import cv2
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from baseline.metrics import CommonEvaluator
from baseline.utils_io import cv2_imread_safe, cv2_imwrite_safe

# ==============================================================================
# YOLO 5-Fold 누수 방지 교차 검증 파이프라인
# ==============================================================================

class YOLOKFoldBaseline:
    """
    기본 YOLO 모델 기반 5-Fold 누수 방지 교차 검증 파이프라인
    - 라벨링된 500장 전수 활용 (각 Fold당 Train 400장, Test/Val 100장)
    - 동일 배치(date_hour)를 완벽히 격리하는 그룹 스플릿 적용 (배치 간 누수 원천 차단)
    - 5개 Fold의 Out-Of-Fold(OOF) 검증 예측을 취합하여 최종 모델 성능 판단
    - 설비별(1, 2, 3호기), 월별(6, 7, 8, 9월), 제품별(001, 002) 성능 테이블 산출
    """
    def __init__(self, workspace_dir: str, kfold_dirname: str = "yolo_kfold"):
        # 작업 루트 및 5-Fold 데이터셋 저장 경로 설정
        self.workspace_dir = workspace_dir
        self.kfold_data_root = os.path.join(workspace_dir, kfold_dirname)
        os.makedirs(self.kfold_data_root, exist_ok=True)

    def prepare_kfold_directories(self, df_kfold: pd.DataFrame) -> List[str]:
        """
        [1단계] 5개 Fold별 YOLO 디렉토리 구조 및 data.yaml 생성
        각 Fold마다 Train 400장, Val 100장의 이미지와 라벨을 독립적으로 구성합니다.
        """
        yaml_paths = []

        # 5개 Fold (0 ~ 4) 순회
        for fold in range(5):
            fold_dir = os.path.join(self.kfold_data_root, f"fold_{fold}")
            # 기존 데이터가 있으면 초기화하여 깨끗한 상태 유지
            if os.path.exists(fold_dir):
                shutil.rmtree(fold_dir)

            # YOLO 표준 디렉토리 구조 생성 (images/train, images/val, labels/train, labels/val)
            img_train_dir = os.path.join(fold_dir, "images", "train")
            img_val_dir = os.path.join(fold_dir, "images", "val")
            lbl_train_dir = os.path.join(fold_dir, "labels", "train")
            lbl_val_dir = os.path.join(fold_dir, "labels", "val")

            for d in [img_train_dir, img_val_dir, lbl_train_dir, lbl_val_dir]:
                os.makedirs(d, exist_ok=True)

            # 해당 Fold의 Train(400장)과 Val(100장) 분리
            train_df = df_kfold[df_kfold['kfold'] != fold]
            val_df = df_kfold[df_kfold['kfold'] == fold]

            # 이미지 및 라벨 파일 복사 (Windows 한글 경로 호환 safe IO 사용)
            for phase, cur_df in [('train', train_df), ('val', val_df)]:
                target_img_dir = img_train_dir if phase == 'train' else img_val_dir
                target_lbl_dir = lbl_train_dir if phase == 'train' else lbl_val_dir

                for _, row in cur_df.iterrows():
                    img_id = row['image_id']
                    src_img = row['image_path']
                    src_lbl = row['label_path']

                    # 이미지 안전 로드 후 JPG로 변환 저장
                    if src_img and os.path.exists(src_img):
                        dst_img = os.path.join(target_img_dir, f"{img_id}.jpg")
                        img = cv2_imread_safe(src_img, cv2.IMREAD_UNCHANGED)
                        if img is not None:
                            cv2_imwrite_safe(dst_img, img)

                    # YOLO 텍스트 라벨 복사
                    if src_lbl and os.path.exists(src_lbl):
                        dst_lbl = os.path.join(target_lbl_dir, f"{img_id}.txt")
                        shutil.copy(src_lbl, dst_lbl)

            # YOLO 학습용 data.yaml 작성 (절대 경로 슬래시 정규화)
            yaml_path = os.path.join(fold_dir, "data.yaml")
            abs_fold_path = os.path.abspath(fold_dir).replace('\\', '/')
            yaml_content = f"""path: {abs_fold_path}
train: images/train
val: images/val

names:
  0: defect
"""
            with open(yaml_path, 'w', encoding='utf-8') as f:
                f.write(yaml_content)

            yaml_paths.append(yaml_path)

        return yaml_paths

    def train_and_eval_fold(self, fold: int, yaml_path: str, val_df: pd.DataFrame,
                            epochs: int = 5, imgsz: int = 512, batch: int = 8,
                            device: str = 'cpu', conf_thresh: float = 0.15) -> Dict[str, np.ndarray]:
        """
        [2단계] 단일 Fold 학습 및 해당 Fold의 검증 100장 OOF 예측 수행
        - 기본 YOLO(YOLOv8n) 모델 로드 및 기본 설정으로 학습 진행
        - 학습 완료 후 검증 세트에 대한 바운딩 박스 추론 좌표 반환
        """
        from ultralytics import YOLO

        print(f"\n--- [Fold {fold}/4 학습 시작] (Train: 400장, Val: 100장, Epochs: {epochs}, Device: {device}) ---")

        # 1. Ultralytics 기본 YOLOv8n 모델 초기화
        model = YOLO('yolov8n.pt')

        # 2. 기본 하이퍼파라미터로 학습 수행 (기본 옵티마이저, 러닝레이트, 손실함수 적용)
        model.train(
            data=yaml_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            verbose=False,
            workers=0,      # Windows 멀티프로세싱 안정성 확보
            plots=False,
            project=os.path.join(self.kfold_data_root, "runs"),
            name=f"fold_{fold}_baseline"
        )

        print(f"--- [Fold {fold}/4 검증 추론 수행 중 (100장)] ---")

        # 3. 해당 Fold의 검증 100장에 대한 추론 수행
        fold_predictions = {}
        for _, row in val_df.iterrows():
            img_id = row['image_id']
            img_path = row['image_path']

            if not img_path or not os.path.exists(img_path):
                fold_predictions[img_id] = np.empty((0, 4), dtype=float)
                continue

            img = cv2_imread_safe(img_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                fold_predictions[img_id] = np.empty((0, 4), dtype=float)
                continue

            # 모델 추론 수행 (NMS 및 신뢰도 필터링)
            preds = model.predict(img, conf=conf_thresh, iou=0.5, verbose=False)
            boxes_list = []
            if preds and len(preds) > 0 and preds[0].boxes is not None:
                boxes_xyxy = preds[0].boxes.xyxy.cpu().numpy()
                boxes_list = boxes_xyxy.tolist()

            fold_predictions[img_id] = np.array(boxes_list, dtype=float) if boxes_list else np.empty((0, 4), dtype=float)

        return fold_predictions

    def run_5fold_pipeline(self, df_kfold: pd.DataFrame, evaluator: CommonEvaluator,
                           epochs: int = 5, imgsz: int = 512, batch: int = 8,
                           device: str = 'cpu', conf_thresh: float = 0.05) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        [3단계] 전체 5-Fold 누수 방지 교차 검증 실행 및 OOF 취합
        - 5개 Fold 각각 학습 $\rightarrow$ 검증 100장씩 추론 $\rightarrow$ 500장 전체 OOF 예측 딕셔너리 구축
        - 취합된 500장 OOF에 대해 공통 평가 틀(CommonEvaluator)을 적용하여 최종 성능 산출
        """
        # 1. 5개 Fold별 데이터셋 디렉토리 및 yaml 준비
        print("\n>> 5-Fold 누수 방지 데이터셋 구축 중 (각 Fold Train 400장, Val 100장)...")
        yaml_paths = self.prepare_kfold_directories(df_kfold)

        # 2. 500장 전체 Out-Of-Fold(OOF) 예측 저장소 초기화
        oof_predictions: Dict[str, np.ndarray] = {}

        # 3. Fold 0부터 4까지 순차 실행
        for fold in range(5):
            val_df = df_kfold[df_kfold['kfold'] == fold]
            yaml_path = yaml_paths[fold]

            # Fold 학습 및 검증 추론 (초미세 결함 검출을 위해 conf_thresh 파라미터 전달)
            fold_preds = self.train_and_eval_fold(
                fold=fold,
                yaml_path=yaml_path,
                val_df=val_df,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch,
                device=device,
                conf_thresh=conf_thresh
            )

            # OOF 저장소에 예측 결과 병합 (5개 Fold 합산 = 500장 완제)
            oof_predictions.update(fold_preds)

        # 4. 정답(Ground Truth) 바운딩 박스 및 메타데이터 준비
        from baseline.dataset_builder import DatasetBuilder
        builder = DatasetBuilder(self.workspace_dir)
        ground_truths = builder.get_pixel_boxes(df_kfold)

        # 메타데이터 매핑: 설비, 월, 제품, Hard Test 여부
        metadata = {}
        for _, row in df_kfold.iterrows():
            img_id = row['image_id']
            metadata[img_id] = {
                'equipment': row['equipment'],
                'month': row['month'],
                'product_id': row['product_id'],
                'is_hard': row.get('is_hard', False)
            }

        # 5. 공통 평가 틀(CommonEvaluator)을 통해 500장 전체 OOF 최종 성능 평가 수행
        print("\n>> 500장 전체 OOF 예측 취합 완료! 공통 평가 틀 기반 최종 성능 분석 중...")
        final_results = evaluator.evaluate(oof_predictions, ground_truths, metadata)

        # 6. 설비별, 월별, 제품별 세부 성능 테이블 출력
        evaluator.print_breakdown_reports("기본 YOLOv8n (5-Fold Group OOF 최종 성능)", final_results)

        return oof_predictions, final_results
