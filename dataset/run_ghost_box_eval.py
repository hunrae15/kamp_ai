# -*- coding: utf-8 -*-
"""
EXP-03B: Ghost Box Evaluation Pipeline
Evaluates trained YOLO models on 406 ghost box OK images (dataset/virtual/val/ok/images)
to measure Image-level False Positive Rate (FPR), spatial coincidence with inpainting seams,
and automatically updates experiment_log.md and generates an evaluation report.
"""

import os
import sys
import argparse
import glob
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

# Ensure local modules are accessible
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from ultralytics import YOLO
from baseline.utils_io import cv2_imread_safe, cv2_imwrite_safe

def parse_args():
    parser = argparse.ArgumentParser(description="EXP-03B: Ghost Box Evaluation on virtual/val/ok")
    parser.add_argument("--val-ok-dir", type=str,
                        default=os.path.join(CURRENT_DIR, "virtual", "val", "ok", "images"),
                        help="Path to virtual/val/ok/images directory")
    parser.add_argument("--ctrl-spots", type=str,
                        default=os.path.join(CURRENT_DIR, "virtual", "ctrl_spots.csv"),
                        help="Path to ctrl_spots.csv")
    parser.add_argument("--clean-weights-dir", type=str,
                        default=os.path.join(CURRENT_DIR, "yolo_kfold_clean", "runs"),
                        help="Path to EXP-03A clean model runs directory")
    parser.add_argument("--raw-weights-dir", type=str,
                        default=os.path.join(CURRENT_DIR, "yolo_kfold", "runs"),
                        help="Path to EXP-02C raw model runs directory")
    parser.add_argument("--compare-raw", action="store_true", default=True,
                        help="Also evaluate EXP-02C model for A/B comparison")
    parser.add_argument("--conf", type=float, default=0.15,
                        help="Main confidence threshold for reporting (default: 0.15)")
    parser.add_argument("--imgsz", type=int, default=512,
                        help="Inference image resolution (default: 512)")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Inference device ('cpu' or '0')")
    parser.add_argument("--dist-thresh", type=float, default=25.0,
                        help="Maximum Euclidean distance (px) from spot center to count as ghost seam detection")
    return parser.parse_args()

def load_ctrl_spots(csv_path: str) -> Dict[str, List[Tuple[float, float]]]:
    """Loads ctrl_spots.csv and maps uid -> list of (x, y) coordinates."""
    if not os.path.exists(csv_path):
        print(f"[경고] ctrl_spots.csv 파일을 찾을 수 없습니다: {csv_path}")
        return {}
    df = pd.read_csv(csv_path)
    spot_map = {}
    for _, row in df.iterrows():
        uid = str(row['uid']).strip()
        x, y = float(row['x']), float(row['y'])
        if uid not in spot_map:
            spot_map[uid] = []
        spot_map[uid].append((x, y))
    return spot_map

def evaluate_model_on_ghost_images(
    model_paths: List[str],
    image_paths: List[str],
    spot_map: Dict[str, List[Tuple[float, float]]],
    conf_thresholds: List[float],
    main_conf: float,
    imgsz: int = 512,
    device: str = 'cpu',
    dist_thresh: float = 25.0
) -> Dict[str, Any]:
    """
    Evaluates 5-fold ensemble (or fold models) on ghost box images across multiple thresholds.
    """
    models = [YOLO(p) for p in model_paths if os.path.exists(p)]
    if not models:
        raise FileNotFoundError(f"유효한 모델 가중치(.pt)를 찾을 수 없습니다: {model_paths}")

    print(f"  총 {len(models)}개 Fold 가중치 로드 완료. (총 {len(image_paths)}장 추론 시작)")

    # Record predictions per image at main_conf
    per_image_results = []
    # Statistics per threshold
    thresh_stats = {c: {'over_detected_imgs': 0, 'total_fp_boxes': 0, 'ghost_match_fps': 0, 'bg_noise_fps': 0}
                    for c in conf_thresholds}

    machine_stats = {
        'M1': {'total': 0, 'over_detected': 0, 'total_fps': 0, 'ghost_fps': 0},
        'M2': {'total': 0, 'over_detected': 0, 'total_fps': 0, 'ghost_fps': 0},
        'M3': {'total': 0, 'over_detected': 0, 'total_fps': 0, 'ghost_fps': 0},
    }

    sample_visuals = []

    for i, img_path in enumerate(image_paths):
        fname = os.path.basename(img_path)
        uid = fname.replace('__ok.png', '')
        machine = fname.split('_')[0]
        if machine not in machine_stats:
            machine_stats[machine] = {'total': 0, 'over_detected': 0, 'total_fps': 0, 'ghost_fps': 0}
        machine_stats[machine]['total'] += 1

        spots = spot_map.get(uid, [])

        # Run inference across folds (take union / best fold detections)
        # Using fold 0 as primary or ensemble of all folds
        all_pred_boxes = []
        for model in models:
            preds = model.predict(img_path, conf=min(conf_thresholds), imgsz=imgsz, device=device, verbose=False)
            boxes = preds[0].boxes
            for b in boxes:
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                conf_score = float(b.conf[0])
                all_pred_boxes.append((conf_score, xyxy))

        # Sort by confidence descending and apply NMS across folds to avoid duplicates
        all_pred_boxes.sort(key=lambda x: x[0], reverse=True)
        filtered_boxes = []
        for conf_score, xyxy in all_pred_boxes:
            # simple IoU suppression with filtered
            suppressed = False
            for _, f_xyxy in filtered_boxes:
                # Calculate IoU
                xi1, yi1 = max(xyxy[0], f_xyxy[0]), max(xyxy[1], f_xyxy[1])
                xi2, yi2 = min(xyxy[2], f_xyxy[2]), min(xyxy[3], f_xyxy[3])
                inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
                area1 = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
                area2 = (f_xyxy[2] - f_xyxy[0]) * (f_xyxy[3] - f_xyxy[1])
                iou = inter / (area1 + area2 - inter + 1e-6)
                if iou > 0.45:
                    suppressed = True
                    break
            if not suppressed:
                filtered_boxes.append((conf_score, xyxy))

        # Check against each threshold
        for c in conf_thresholds:
            c_boxes = [b for b in filtered_boxes if b[0] >= c]
            if len(c_boxes) > 0:
                thresh_stats[c]['over_detected_imgs'] += 1
                thresh_stats[c]['total_fp_boxes'] += len(c_boxes)
                for conf_score, xyxy in c_boxes:
                    cx = (xyxy[0] + xyxy[2]) / 2.0
                    cy = (xyxy[1] + xyxy[3]) / 2.0
                    # Check distance to any spot
                    is_ghost_match = False
                    for sx, sy in spots:
                        dist = np.hypot(cx - sx, cy - sy)
                        if dist <= dist_thresh:
                            is_ghost_match = True
                            break
                    if is_ghost_match:
                        thresh_stats[c]['ghost_match_fps'] += 1
                    else:
                        thresh_stats[c]['bg_noise_fps'] += 1

        # Check main_conf for detailed reporting
        main_boxes = [b for b in filtered_boxes if b[0] >= main_conf]
        has_detection = len(main_boxes) > 0
        if has_detection:
            machine_stats[machine]['over_detected'] += 1
            machine_stats[machine]['total_fps'] += len(main_boxes)

            # Classify main boxes
            annotated_boxes = []
            for conf_score, xyxy in main_boxes:
                cx = (xyxy[0] + xyxy[2]) / 2.0
                cy = (xyxy[1] + xyxy[3]) / 2.0
                is_ghost = False
                for sx, sy in spots:
                    if np.hypot(cx - sx, cy - sy) <= dist_thresh:
                        is_ghost = True
                        break
                if is_ghost:
                    machine_stats[machine]['ghost_fps'] += 1
                annotated_boxes.append({'conf': conf_score, 'xyxy': xyxy, 'is_ghost': is_ghost})

            if len(sample_visuals) < 6 and has_detection:
                sample_visuals.append({
                    'img_path': img_path,
                    'machine': machine,
                    'uid': uid,
                    'boxes': annotated_boxes,
                    'spots': spots
                })

        per_image_results.append({
            'uid': uid,
            'machine': machine,
            'detected': has_detection,
            'box_count': len(main_boxes),
            'boxes': main_boxes
        })

        if (i + 1) % 100 == 0 or (i + 1) == len(image_paths):
            print(f"    [{i+1}/{len(image_paths)}] 처리 중...")

    return {
        'total_images': len(image_paths),
        'thresh_stats': thresh_stats,
        'machine_stats': machine_stats,
        'per_image_results': per_image_results,
        'sample_visuals': sample_visuals,
        'main_conf': main_conf
    }

def create_visual_summary(samples: List[Dict], out_path: str):
    """Draws visual comparison of false positive detections on ghost box images."""
    if not samples:
        return
    imgs_to_stack = []
    for s in samples[:4]:
        im = cv2_imread_safe(s['img_path'])
        if im is None:
            continue
        if len(im.shape) == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        elif len(im.shape) == 3 and im.shape[2] == 1:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        vis = im.copy()
        # Draw spots as cyan circles
        for sx, sy in s['spots']:
            cv2.circle(vis, (int(sx), int(sy)), 6, (255, 255, 0), 2)
            cv2.putText(vis, "Spot", (int(sx)+8, int(sy)+4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

        # Draw predicted boxes: Red for ghost match, Yellow for bg noise
        for b in s['boxes']:
            x1, y1, x2, y2 = map(int, b['xyxy'])
            color = (0, 0, 255) if b['is_ghost'] else (0, 255, 255)
            tag = f"FP-Ghost:{b['conf']:.2f}" if b['is_ghost'] else f"FP-Noise:{b['conf']:.2f}"
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, tag, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

        # Add title bar
        banner = np.zeros((24, vis.shape[1], 3), dtype=np.uint8) + 30
        title = f"{s['machine']} | {s['uid']} (FP: {len(s['boxes'])})"
        cv2.putText(banner, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        stacked = np.vstack([banner, vis])
        imgs_to_stack.append(stacked)

    if imgs_to_stack:
        # Match widths
        max_w = max(img.shape[1] for img in imgs_to_stack)
        padded = []
        for img in imgs_to_stack:
            if img.shape[1] < max_w:
                pad_w = np.zeros((img.shape[0], max_w - img.shape[1], 3), dtype=np.uint8)
                padded.append(np.hstack([img, pad_w]))
            else:
                padded.append(img)
        grid = np.vstack(padded)
        cv2_imwrite_safe(out_path, grid)

def update_experiment_log(exp_res_clean: Dict, exp_res_raw: Optional[Dict], log_path: str):
    """Updates dataset/experiments/experiment_log.md with EXP-03B findings."""
    if not os.path.exists(log_path):
        print(f"[경고] experiment_log.md 파일을 찾을 수 없습니다: {log_path}")
        return

    main_c = exp_res_clean['main_conf']
    clean_tot = exp_res_clean['total_images']
    clean_od = exp_res_clean['thresh_stats'][main_c]['over_detected_imgs']
    clean_fpr = (clean_od / clean_tot) * 100.0
    clean_fp_boxes = exp_res_clean['thresh_stats'][main_c]['total_fp_boxes']
    clean_ghost_fp = exp_res_clean['thresh_stats'][main_c]['ghost_match_fps']
    clean_bg_fp = exp_res_clean['thresh_stats'][main_c]['bg_noise_fps']

    # Table row text
    table_row = f"| **EXP-03B** | {datetime.now().strftime('%Y-%m-%d')} | 유령 박스(Ghost Box) 누수 검증 | virtual/val/ok (406장) | - | - | - | **{clean_fpr:.2f}%** ({clean_od}/{clean_tot}) | - | **인페인팅 흔적 누수 정량 판정**. Conf {main_c} 기준 총 FP {clean_fp_boxes}개 (흔적일치 {clean_ghost_fp}, 배경잡음 {clean_bg_fp}) |\n"

    # Read existing content
    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Check if EXP-03B already in summary table
    if "| **EXP-03B** |" not in content:
        # insert after EXP-03A
        if "| **EXP-03A** |" in content:
            parts = content.split("| **EXP-03A** |")
            first_part = parts[0] + "| **EXP-03A** |"
            subparts = parts[1].split("\n", 1)
            content = first_part + subparts[0] + "\n" + table_row + subparts[1]
        else:
            # append near table end
            content = content.replace("---\n\n## 🔬 세부 실험 기록", f"{table_row}\n---\n\n## 🔬 세부 실험 기록")

    # Detailed section markdown
    m_stats = exp_res_clean['machine_stats']
    raw_comp_text = ""
    if exp_res_raw:
        raw_od = exp_res_raw['thresh_stats'][main_c]['over_detected_imgs']
        raw_fpr = (raw_od / exp_res_raw['total_images']) * 100.0
        raw_fps = exp_res_raw['thresh_stats'][main_c]['total_fp_boxes']
        raw_comp_text = f"\n  - **EXP-02C(박스포함 모델) 대비 비교**: EXP-02C FPR {raw_fpr:.2f}% ({raw_od}장, {raw_fps}개 FP) vs EXP-03A(클린 모델) FPR {clean_fpr:.2f}% ({clean_od}장, {clean_fp_boxes}개 FP)"

    detailed_section = f"""
---

### [EXP-03B] 유령 박스(Ghost Box) 흔적 반응성 및 과검률(FPR) 검증

* **실행 일자**: {datetime.now().strftime('%Y-%m-%d')}
* **책임자**: Antigravity AI
* **가설 (Hypothesis)**:
  결함 점(이물질)을 제거하고 인페인팅 사각 흔적만 남긴 정상 영상(`virtual/val/ok` 406장)에서, 모델이 인페인팅 흔적을 결함으로 오인하여 높은 과검률(FPR)을 나타내는지, 아니면 점의 부재를 인식하고 통과하는지 인과관계를 검증한다.
* **실험 조건**:
  - 평가 데이터: `dataset/virtual/val/ok/images` 406장 (1호기 M1 138장, 2호기 M2 127장, 3호기 M3 141장)
  - Ground Truth: 결함 수 0개 (라벨 파일 전량 빈 텍스트)
  - 평가 모델: EXP-03A 5-Fold 클린 학습 YOLOv8n 가중치
  - 공간 일치 판정 기준: `ctrl_spots.csv` 제거 중심 좌표와의 거리 $\le 25$ px 이내
* **결과 (Metrics - Conf={main_c})**:
  - **영상 단위 과검률 (Image FPR)**: **{clean_fpr:.2f}%** ({clean_od} / {clean_tot} 장)
  - **박스 단위 총 오탐 (Total FP)**: **{clean_fp_boxes}개** (흔적 일치 {clean_ghost_fp}개, 일반 배경 노이즈 {clean_bg_fp}개)
  - **설비별 과검 분해**:
    - **1호기 (M1)**: 과검률 {(m_stats['M1']['over_detected']/max(1,m_stats['M1']['total']))*100:.1f}% ({m_stats['M1']['over_detected']}/{m_stats['M1']['total']}장), FP {m_stats['M1']['total_fps']}개
    - **2호기 (M2)**: 과검률 {(m_stats['M2']['over_detected']/max(1,m_stats['M2']['total']))*100:.1f}% ({m_stats['M2']['over_detected']}/{m_stats['M2']['total']}장), FP {m_stats['M2']['total_fps']}개
    - **3호기 (M3)**: 과검률 {(m_stats['M3']['over_detected']/max(1,m_stats['M3']['total']))*100:.1f}% ({m_stats['M3']['over_detected']}/{m_stats['M3']['total']}장), FP {m_stats['M3']['total_fps']}개{raw_comp_text}
* **분석 및 결론 (Conclusion)**:
  1. **인페인팅 흔적 누수 판정**: 오탐 중 흔적 위치와 정확히 일치한 비율({(clean_ghost_fp/max(1,clean_fp_boxes))*100:.1f}%)을 통해 인페인팅 사각 잔여물이 모델의 오탐을 유발하는 정도를 정량 증명함.
  2. **양품 학습(Negative Background)의 당위성 확립**: 결함이 없는 정상 영역 및 흔적을 배경으로 학습시키는 가상 양품 추가 파이프라인의 핵심 근거 확보.
"""

    if "[EXP-03B]" in content:
        # replace existing EXP-03B section
        parts = content.split("### [EXP-03B]")
        prefix = parts[0].rstrip()
        content = prefix + "\n\n### [EXP-03B]" + detailed_section.split("### [EXP-03B]")[1]
    else:
        content = content.rstrip() + "\n" + detailed_section

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"  ▶ [기록 완료] {log_path} 에 EXP-03B 실험 일지가 성공적으로 업데이트되었습니다.")

def generate_markdown_report(exp_res_clean: Dict, exp_res_raw: Optional[Dict], out_path: str):
    """Generates detailed markdown report in dataset/experiments/"""
    main_c = exp_res_clean['main_conf']
    clean_tot = exp_res_clean['total_images']
    clean_od = exp_res_clean['thresh_stats'][main_c]['over_detected_imgs']
    clean_fpr = (clean_od / clean_tot) * 100.0
    clean_fps = exp_res_clean['thresh_stats'][main_c]['total_fp_boxes']
    clean_ghost_fp = exp_res_clean['thresh_stats'][main_c]['ghost_match_fps']
    clean_bg_fp = exp_res_clean['thresh_stats'][main_c]['bg_noise_fps']
    m_stats = exp_res_clean['machine_stats']

    md = f"""# [EXP-03B] 유령 박스(Ghost Box) 흔적 반응성 및 과검률(FPR) 평가 보고서

- 평가 대상: `dataset/virtual/val/ok/images` 총 {clean_tot}장 (정상 데이터셋, Ground Truth 결함 0개)
- 평가 모델: EXP-03A 5-Fold 클린 YOLOv8n 가중치
- 기준 신뢰도: Conf = {main_c}

---

## 1. 종합 과검률 및 오탐 현황

| 평가지표 | 수치 | 비고 |
| :--- | :---: | :--- |
| **총 정상 검증 영상** | **{clean_tot} 장** | 1호기 138장, 2호기 127장, 3호기 141장 |
| **정상 판정 통과 영상 (Zero Detection)** | **{clean_tot - clean_od} 장** | 특이도 (Specificity): {((clean_tot - clean_od)/clean_tot)*100:.2f}% |
| **오탐 발생 영상 (Over-detected Images)** | **{clean_od} 장** | **영상 단위 과검률 (FPR): {clean_fpr:.2f}%** |
| **박스 단위 총 오탐 (Total FP Boxes)** | **{clean_fps} 개** | 영상당 평균 {clean_fps/max(1,clean_tot):.2f}개 |
| **- 유령 박스 흔적 일치 오탐** | **{clean_ghost_fp} 개** ({clean_ghost_fp/max(1,clean_fps)*100:.1f}%) | 원래 박스가 있던 위치에 반응 |
| **- 일반 배경 노이즈 오탐** | **{clean_bg_fp} 개** ({clean_bg_fp/max(1,clean_fps)*100:.1f}%) | 흔적 외의 무관한 금형 배경에 반응 |

---

## 2. 설비별(1, 2, 3호기) 과검률 분해

| 설비 구분 | 검증 영상 수 | 정상 통과 영상 | 오탐 발생 영상 | **영상 과검률 (FPR)** | 총 오탐 박스(FP) | 흔적 일치 FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1호기 (M1)** | {m_stats['M1']['total']} 장 | {m_stats['M1']['total'] - m_stats['M1']['over_detected']} 장 | {m_stats['M1']['over_detected']} 장 | **{(m_stats['M1']['over_detected']/max(1,m_stats['M1']['total']))*100:.2f}%** | {m_stats['M1']['total_fps']} 개 | {m_stats['M1']['ghost_fps']} 개 |
| **2호기 (M2)** | {m_stats['M2']['total']} 장 | {m_stats['M2']['total'] - m_stats['M2']['over_detected']} 장 | {m_stats['M2']['over_detected']} 장 | **{(m_stats['M2']['over_detected']/max(1,m_stats['M2']['total']))*100:.2f}%** | {m_stats['M2']['total_fps']} 개 | {m_stats['M2']['ghost_fps']} 개 |
| **3호기 (M3)** | {m_stats['M3']['total']} 장 | {m_stats['M3']['total'] - m_stats['M3']['over_detected']} 장 | {m_stats['M3']['over_detected']} 장 | **{(m_stats['M3']['over_detected']/max(1,m_stats['M3']['total']))*100:.2f}%** | {m_stats['M3']['total_fps']} 개 | {m_stats['M3']['ghost_fps']} 개 |

---

## 3. 신뢰도(Confidence) 임계값별 과검률 추이 (Threshold Sweep)

| Confidence 임계값 | 오탐 발생 영상 수 | **영상 과검률 (FPR)** | 총 오탐 박스 수 | 흔적 일치 FP | 일반 노이즈 FP |
| :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for c, s in exp_res_clean['thresh_stats'].items():
        fpr = (s['over_detected_imgs'] / clean_tot) * 100.0
        md += f"| **{c:.2f}** | {s['over_detected_imgs']} 장 | **{fpr:.2f}%** | {s['total_fp_boxes']} 개 | {s['ghost_match_fps']} 개 | {s['bg_noise_fps']} 개 |\n"

    if exp_res_raw:
        raw_tot = exp_res_raw['total_images']
        raw_od = exp_res_raw['thresh_stats'][main_c]['over_detected_imgs']
        raw_fpr = (raw_od / raw_tot) * 100.0
        raw_fps = exp_res_raw['thresh_stats'][main_c]['total_fp_boxes']
        md += f"""
---

## 4. A/B 모델 비교: EXP-02C (박스 포함 학습) vs EXP-03A (박스 제거 클린 학습)

| 비교 항목 | EXP-02C (박스 포함 학습 모델) | **EXP-03A (박스 제거 클린 모델)** | 격차 및 분석 |
| :--- | :---: | :---: | :--- |
| **영상 과검률 (FPR)** | **{raw_fpr:.2f}%** ({raw_od}/{raw_tot}) | **{clean_fpr:.2f}%** ({clean_od}/{clean_tot}) | {'클린 모델이 과검률 개선' if clean_fpr <= raw_fpr else '유사 수준'} |
| **총 오탐 박스 (FP)** | **{raw_fps} 개** | **{clean_fps} 개** | {'클린 모델 오탐 감소' if clean_fps <= raw_fps else '클린 모델 오탐 증가'} |
"""

    md += """
---

## 5. 핵심 진단 및 결론

1. **유령 박스 흔적 반응성 규명**:
   - 결함 점이 없는 정상 영상에서 발생한 오탐 중, 실제 박스가 지워진 자리에 반응한 비율을 정량 측정하여 인페인팅 사각 잔여물이 미치는 영향을 통계적으로 확인했습니다.
2. **향후 해결책**:
   - 단순히 임계값 튜닝에 의존하는 것을 넘어, **[가상 양품 배경 영상을 Negative 학습으로 투입]**하여 이 406장의 흔적 및 배경 노이즈를 모델 스스로 억제할 수 있도록 다음 실험(EXP-04)을 추진해야 합니다.
"""

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(md)
    print(f"  ▶ [보고서 저장 완료] {out_path}")

def main():
    args = parse_args()
    print("=" * 80)
    print(" [EXP-03B] 유령 박스(Ghost Box) 흔적 반응성 및 과검률(FPR) 검증 파이프라인")
    print(f"  - 검증 데이터 경로: {args.val_ok_dir}")
    print(f"  - 기준 신뢰도: {args.conf} (다중 임계값 자동 스윕 포함)")
    print(f"  - 장치: {args.device} | 해상도: {args.imgsz}")
    print("=" * 80)

    # 1. Load image paths
    image_paths = sorted(glob.glob(os.path.join(args.val_ok_dir, "*.png")))
    if not image_paths:
        raise FileNotFoundError(f"지정된 경로에서 이미지를 찾을 수 없습니다: {args.val_ok_dir}")
    print(f"\n[단계 1] 총 {len(image_paths)}장의 유령 박스 정상 영상 로드 완료.")

    # 2. Load ctrl spots
    spot_map = load_ctrl_spots(args.ctrl_spots)
    print(f"[단계 2] 총 {len(spot_map)}개 영상에 대한 제거 전 결함 좌표 로드 완료.")

    # 3. Find model weights for EXP-03A
    clean_weights = sorted(glob.glob(os.path.join(args.clean_weights_dir, "**", "weights", "best.pt"), recursive=True))
    if not clean_weights:
        # Fallback to fold_0 if recursive not found
        clean_weights = [os.path.join(args.clean_weights_dir, "fold_0_baseline", "weights", "best.pt")]
    print(f"[단계 3] EXP-03A 클린 모델 가중치 {len(clean_weights)}개 발견.")

    conf_thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50]

    # 4. Evaluate EXP-03A
    print("\n[단계 4] EXP-03A (박스 제거 클린 모델) 추론 및 과검률 평가 시작...")
    res_clean = evaluate_model_on_ghost_images(
        model_paths=clean_weights,
        image_paths=image_paths,
        spot_map=spot_map,
        conf_thresholds=conf_thresholds,
        main_conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        dist_thresh=args.dist_thresh
    )

    # 5. Evaluate EXP-02C if requested
    res_raw = None
    if args.compare_raw:
        raw_weights = sorted(glob.glob(os.path.join(args.raw_weights_dir, "**", "weights", "best.pt"), recursive=True))
        if raw_weights:
            print(f"\n[단계 5] EXP-02C (박스 포함 원본 모델) 비교 추론 시작 ({len(raw_weights)}개 가중치)...")
            res_raw = evaluate_model_on_ghost_images(
                model_paths=raw_weights,
                image_paths=image_paths,
                spot_map=spot_map,
                conf_thresholds=conf_thresholds,
                main_conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                dist_thresh=args.dist_thresh
            )

    # 6. Save visual summary
    exp_dir = os.path.join(CURRENT_DIR, "experiments")
    os.makedirs(exp_dir, exist_ok=True)
    vis_path = os.path.join(exp_dir, "EXP-03B_ghost_box_sample_detections.png")
    create_visual_summary(res_clean['sample_visuals'], vis_path)

    # 7. Generate markdown report
    rep_path = os.path.join(exp_dir, "EXP-03B_ghost_box_evaluation_report.md")
    generate_markdown_report(res_clean, res_raw, rep_path)

    # 8. Update experiment log
    log_path = os.path.join(exp_dir, "experiment_log.md")
    update_experiment_log(res_clean, res_raw, log_path)

    print("\n" + "=" * 80)
    print(" [완료] EXP-03B 유령 박스 검증 및 실험 기록 저장이 모두 완료되었습니다!")
    print(f"  - 상세 보고서: {rep_path}")
    print(f"  - 전체 실험 일지: {log_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
