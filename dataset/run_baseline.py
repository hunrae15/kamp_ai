import os
import sys
import numpy as np
import pandas as pd

# Add current dataset folder to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from baseline.metrics import CommonEvaluator
from baseline.classic_cv import ClassicCVDetector
from baseline.dataset_builder import DatasetBuilder
from baseline.yolo_baseline import YOLOBaselineRunner

def main():
    print("=" * 80)
    print(" [KAMP 공모전] 02_baseline: 공통 평가 틀 + 고전 CV + YOLO 기본 + 누수 비교 실험")
    print("=" * 80)

    # 1. Dataset loading & Parsing
    base_dir = r"c:\Users\KimH\Downloads\4. X-ray 검사장비 AI 데이터셋"
    builder = DatasetBuilder(base_dir)
    print("\n[1단계] 라벨 및 원본 메타데이터 파싱 중...")
    df = builder.load_dataset_metadata()
    print(f"  - 총 라벨링 데이터 수: {len(df)} 장")
    print(f"  - 설비별 분포: {dict(df['equipment'].value_counts())}")
    print(f"  - 제품별 분포: {dict(df['product_id'].value_counts())}")
    print(f"  - 총 BBox 수: {df['num_boxes'].sum()} 개 (평균 {df['num_boxes'].mean():.2f} 개/장)")

    # 2. Leakage comparison split
    print("\n[2단계] 누수 비교 데이터 분할 수행...")
    rand_split, group_split = builder.split_leakage_comparison(df, test_ratio=0.2, seed=42)
    print(f"  (A) 가이드북 무작위 분할 (Random Split, 누수 있음): Train {len(rand_split['train'])}, Val {len(rand_split['val'])}")
    print(f"  (B) 우리 방식 그룹 분할   (Group Split, 누수 차단): Train {len(group_split['train'])}, Val {len(group_split['val'])}")

    # 3. Virtual Normal Image Generation (for FPR evaluation)
    normal_dir = os.path.join(current_dir, "virtual_normals")
    print("\n[3단계] 과검률 검증용 가상 양품(Virtual Normal) 영상 생성 중...")
    normal_paths = builder.create_virtual_normal_images(df.head(50), normal_dir, max_count=30)
    print(f"  - 가상 양품 영상 {len(normal_paths)} 장 생성 완료: {normal_dir}")

    # Initialize Common Evaluator
    evaluator = CommonEvaluator(iou_threshold=0.25, max_center_dist=8.0)
    pixel_boxes_all = builder.get_pixel_boxes(df)

    # 4. Baseline 1: Classic CV (scan_dots) Evaluation
    print("\n[4단계] 베이스라인 1: 고전 CV (블랙햇 점 탐지 scan_dots) 평가 중...")
    classic_detector = ClassicCVDetector(kernel_size=9, noise_sigma_mult=3.5)

    # Evaluate on Group Val (Leakage-free)
    val_group_df = group_split['val']
    group_val_img_paths = [p for p in val_group_df['image_path'].tolist() if p and os.path.exists(p)]
    classic_preds = classic_detector.predict_boxes_dict(group_val_img_paths)

    classic_gts = {row['image_id']: pixel_boxes_all[row['image_id']] for _, row in val_group_df.iterrows()}
    classic_meta = {row['image_id']: {'equipment': row['equipment'], 'product': row['product_id'], 'is_hard': row['is_hard']}
                    for _, row in val_group_df.iterrows()}

    classic_res = evaluator.evaluate(classic_preds, classic_gts, classic_meta)
    evaluator.print_summary_table("베이스라인 1: 고전 CV (scan_dots)", classic_res)

    # Evaluate Classic CV on Virtual Normal images (False Alarm / FPR)
    normal_preds = classic_detector.predict_boxes_dict(normal_paths)
    normal_gts = {os.path.splitext(os.path.basename(p))[0]: np.empty((0, 4)) for p in normal_paths}
    normal_res = evaluator.evaluate(normal_preds, normal_gts)
    print(f" >> 고전 CV 가상 양품 과검률(FPR): {normal_res['image_level']['fpr']:.4f} ({normal_res['image_level']['fp']} / {len(normal_paths)} 장 오탐)")

    # 5. Baseline 2: YOLO Preparation and Leakage Comparison
    print("\n[5단계] 베이스라인 2: YOLO 기본 설정 및 누수 비교 준비...")
    yolo_runner = YOLOBaselineRunner(current_dir)
    yaml_rand = yolo_runner.prepare_yolo_data(rand_split, "exp_random_leakage")
    yaml_group = yolo_runner.prepare_yolo_data(group_split, "exp_group_leakage_free")
    print(f"  - 가이드북 무작위 데이터 YAML 생성: {yaml_rand}")
    print(f"  - 우리 방식 그룹 분할 데이터 YAML 생성: {yaml_group}")

    print("\n" + "=" * 80)
    print(" [요약] 베이스라인 구축 완료!")
    print("  - 베이스라인 1 (고전 CV scan_dots) 결과 산출 완료")
    print("  - 베이스라인 2 (Ultralytics YOLO) 데이터 및 평가 파이프라인 준비 완료")
    print("  - 가상 양품 및 Hard Test Wilson 95% CI 평가 체계 구축 완료")
    print("=" * 80)

if __name__ == '__main__':
    main()
