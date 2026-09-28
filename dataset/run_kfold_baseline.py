import os
import sys
import argparse
import pandas as pd
import numpy as np

# ==============================================================================
# 환경 설정 및 모듈 경로 추가
# ==============================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# 프로젝트 커스텀 베이스라인 모듈 임포트
from baseline.metrics import CommonEvaluator
from baseline.dataset_builder import DatasetBuilder
from baseline.yolo_kfold_baseline import YOLOKFoldBaseline

def parse_args():
    """
    명령줄 인자(CLI Arguments) 파서 설정
    """
    parser = argparse.ArgumentParser(description="KAMP X-ray 5-Fold Group Split YOLO Baseline Pipeline")
    parser.add_argument("--epochs", type=int, default=5, help="Fold당 학습 에폭 수 (기본값: 5)")
    parser.add_argument("--batch-size", type=int, default=8, help="배치 크기 (기본값: 8)")
    parser.add_argument("--imgsz", type=int, default=512, help="입력 이미지 해상도 (기본값: 512)")
    parser.add_argument("--conf", type=float, default=0.05, help="추론 신뢰도 임계값 (기본값: 0.05)")
    parser.add_argument("--device", type=str, default="cpu", help="학습 장치 ('cpu' 또는 '0', 'cuda')")
    parser.add_argument("--base-dir", type=str, default=r"c:\Users\KimH\Downloads\4. X-ray 검사장비 AI 데이터셋",
                        help="데이터셋 루트 디렉토리 경로")
    parser.add_argument("--use-clean", action="store_true", default=False,
                        help="박스가 지워진 clean_images 데이터셋을 사용하여 학습 및 평가 수행")
    return parser.parse_args()

def main():
    args = parse_args()

    mode_str = "박스 제거 클린 데이터 (clean_images)" if args.use_clean else "기존 원본 데이터 (바운딩 박스 포함)"
    print("=" * 85)
    print(" [KAMP 공모전] 5-Fold 누수 방지 그룹 분할 YOLO 베이스라인 파이프라인")
    print(f"  - 입력 데이터 모드: {mode_str}")
    print("  - 데이터 수량: 라벨링된 500장 전수 활용")
    print("  - 분할 방식: 동일 배치(date_hour) 완벽 격리 5-Fold 그룹 분할 (Train 400장, Val 100장)")
    print("  - 모델: Ultralytics 기본 YOLOv8n")
    print("  - 최종 성능 판단: 5-Fold Out-Of-Fold (OOF) 500장 전체 예측 취합 기준")
    print(f"  - 설정: Epochs={args.epochs}, Batch={args.batch_size}, ImgSz={args.imgsz}, Device={args.device}")
    print("=" * 85)

    # --------------------------------------------------------------------------
    # 1. 데이터셋 로드 및 메타데이터 파싱
    # --------------------------------------------------------------------------
    print("\n[단계 1] 500장 라벨 및 원본 영상 메타데이터 파싱 중...")
    builder = DatasetBuilder(args.base_dir)
    df = builder.load_dataset_metadata()

    # --use-clean 옵션 지정 시 이미지 경로를 박스 제거 이미지(clean_images)로 교체
    if args.use_clean:
        clean_img_dir = os.path.join(current_dir, "clean_images", "images")
        if not os.path.exists(clean_img_dir):
            raise FileNotFoundError(f"clean_images 디렉토리를 찾을 수 없습니다: {clean_img_dir}")
        print(f"  ▶ [데이터 교체] 박스 지운 clean_images 경로로 전환: {clean_img_dir}")
        df['image_path'] = df['image_id'].apply(lambda img_id: os.path.join(clean_img_dir, f"{img_id}.png"))

        # 전수 유효성 검사
        missing = [p for p in df['image_path'] if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"clean_images 내 {len(missing)}개의 이미지가 누락되었습니다: {missing[0]}")
        print(f"  ▶ [검증 완료] 500장 클린 영상 전수 매핑 성공 (누락 0건)")

    print(f"  총 라벨링 영상 : {len(df)} 장")
    print(f"  총 바운딩 박스 : {df['num_boxes'].sum()} 개 (평균 {df['num_boxes'].mean():.2f} 개/장)")
    print(f"  설비별 분포    : {dict(df['equipment'].value_counts())}")
    print(f"  제품별 분포    : {dict(df['product_id'].value_counts())}")
    print(f"  월별 분포      : {dict(df['month'].value_counts().sort_index())}")

    # --------------------------------------------------------------------------
    # 2. 누수 방지 5-Fold 그룹 분할 수행 (Train 400장, Val 100장 보장)
    # --------------------------------------------------------------------------
    print("\n[단계 2] 누수 방지 5-Fold 그룹 스플릿 수행 중 (Train 400 / Val 100)...")
    df_kfold = builder.split_exact_5fold_group(df)

    # 각 Fold별 분할 무결성 검증 및 출력
    print("  ▶ 5-Fold 분할 검증 결과:")
    for f in range(5):
        val_sub = df_kfold[df_kfold['kfold'] == f]
        train_sub = df_kfold[df_kfold['kfold'] != f]
        print(f"    - Fold {f}: Train {len(train_sub)} 장, Val {len(val_sub)} 장 | 설비: {dict(val_sub['equipment'].value_counts())} | 제품: {dict(val_sub['product_id'].value_counts())}")

    # --------------------------------------------------------------------------
    # 3. 5-Fold YOLO 파이프라인 가동 및 OOF(Out-of-Fold) 예측 취합
    # --------------------------------------------------------------------------
    kfold_dirname = "yolo_kfold_clean" if args.use_clean else "yolo_kfold"
    print(f"\n[단계 3] 5-Fold YOLO 학습 및 OOF 추론 실행 (저장소: {kfold_dirname})...")
    evaluator = CommonEvaluator(iou_threshold=0.25, max_center_dist=8.0)
    pipeline = YOLOKFoldBaseline(current_dir, kfold_dirname=kfold_dirname)

    oof_preds, final_results = pipeline.run_5fold_pipeline(
        df_kfold=df_kfold,
        evaluator=evaluator,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        device=args.device,
        conf_thresh=args.conf
    )

    # --------------------------------------------------------------------------
    # 4. 최종 결과 요약 및 테이블 저장
    # --------------------------------------------------------------------------
    print("[단계 4] 최종 5-Fold OOF 성능 테이블 저장 완료!")
    exp_dir = os.path.join(current_dir, "experiments")
    os.makedirs(exp_dir, exist_ok=True)

    # 마크다운 형태의 성능 보고서 파일 생성 (clean 데이터셋인 경우 EXP-03A로 별도 저장)
    report_filename = "EXP-03A_clean_yolo_5fold_oof_report.md" if args.use_clean else "EXP-02C_yolo_5fold_oof_report.md"
    report_path = os.path.join(exp_dir, report_filename)
    with open(report_path, "w", encoding="utf-8") as f:
        title_prefix = "[Clean Images - 박스 제거] " if args.use_clean else ""
        f.write(f"# {title_prefix}5-Fold Group Split YOLO Baseline OOF 최종 성능 보고서\n\n")
        f.write(f"- 입력 데이터: {mode_str}\n")
        f.write(f"- 실행 조건: 5-Fold Group Split (각 Fold Train 400장, Val 100장)\n")
        f.write(f"- 학습 설정: Epochs={args.epochs}, Batch={args.batch_size}, ImgSz={args.imgsz}, Device={args.device}\n\n")
        f.write(f"## 1. 박스 단위 전체 성능\n")
        b = final_results['box_level']
        f.write(f"- Precision: {b['precision']:.4f}\n")
        f.write(f"- Recall: {b['recall']:.4f}\n")
        f.write(f"- F1-Score: {b['f1']:.4f}\n")
        f.write(f"- Total TP: {b['tp']} / {b['total_targets']}\n\n")

        f.write("## 2. 설비별(1, 2, 3호기) 성능 테이블\n\n")
        f.write(final_results['tables']['equipment'].to_markdown(index=False))
        f.write("\n\n## 3. 월별(6, 7, 8, 9월) 성능 테이블\n\n")
        f.write(final_results['tables']['month'].to_markdown(index=False))
        f.write("\n\n## 4. 제품별(001, 002) 성능 테이블\n\n")
        f.write(final_results['tables']['product_id'].to_markdown(index=False))
        f.write("\n")

    print(f"  성능 보고서가 저장되었습니다: {report_path}")
    print("=" * 85)

if __name__ == "__main__":
    main()
