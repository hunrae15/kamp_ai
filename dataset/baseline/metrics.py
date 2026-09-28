import math
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any, Optional

# ==============================================================================
# 1. 기하학적 매칭 및 보조 지표 계산 함수
# ==============================================================================

def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    두 바운딩 박스 간의 IoU(Intersection over Union) 계산.
    박스 포맷: [x1, y1, x2, y2]
    """
    # 교집합(Intersection) 좌표 계산
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    # 개별 박스 면적 계산
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    # 합집합(Union) 면적 계산
    union_area = area1 + area2 - inter_area
    if union_area <= 0:
        return 0.0
    return float(inter_area / union_area)

def compute_center_distance(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    두 박스의 중심점(Center Point) 간 유클리드 거리 계산 (초미세 점 객체 매칭 보조용).
    """
    c1 = np.array([(box1[0] + box1[2]) / 2.0, (box1[1] + box1[3]) / 2.0])
    c2 = np.array([(box2[0] + box2[2]) / 2.0, (box2[1] + box2[3]) / 2.0])
    return float(np.linalg.norm(c1 - c2))

def wilson_score_interval(successes: int, trials: int, confidence: float = 0.95) -> Tuple[float, float, float]:
    """
    소표본(Hard test 등)의 재현율에 대한 Wilson Score 95% 신뢰구간 산출.
    반환값: (점추정치, 하한값, 상한값)
    """
    if trials == 0:
        return (0.0, 0.0, 0.0)

    z = 1.95996  # 95% 신뢰수준 z-값
    p_hat = successes / trials
    denominator = 1.0 + (z**2) / trials
    centre_adj = p_hat + (z**2) / (2 * trials)
    adj_std = math.sqrt((p_hat * (1 - p_hat) + (z**2) / (4 * trials)) / trials)

    lower_bound = (centre_adj - z * adj_std) / denominator
    upper_bound = (centre_adj + z * adj_std) / denominator
    return (p_hat, max(0.0, lower_bound), min(1.0, upper_bound))

# ==============================================================================
# 2. 공통 평가 틀 (Common Evaluator) 클래스
# ==============================================================================

class CommonEvaluator:
    """
    공통 평가 틀 (Common Evaluation Framework)
    - 박스 단위 Precision / Recall / F1-Score
    - 이미지 단위 Accuracy / Recall / 과검률(FPR)
    - 다차원 분해 테이블: 설비별(1, 2, 3호기), 월별(6, 7, 8, 9월), 제품별(001, 002)
    """
    def __init__(self, iou_threshold: float = 0.25, max_center_dist: float = 8.0):
        # 1~10px 초미세 객체 특성을 고려하여 IoU 0.25 및 중심점 거리 8px 이내 허용
        self.iou_threshold = iou_threshold
        self.max_center_dist = max_center_dist

    def match_boxes(self, pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> Tuple[int, int, int]:
        """
        예측 박스와 정답 박스 간의 1:1 그리디 이분 매칭 수행.
        반환값: (True Positive, False Positive, False Negative)
        """
        n_pred = len(pred_boxes)
        n_gt = len(gt_boxes)

        if n_gt == 0:
            return 0, n_pred, 0
        if n_pred == 0:
            return 0, 0, n_gt

        matched_gt = set()
        matched_pred = set()

        # IoU 및 중심점 거리 기반 유효 매칭 쌍 탐색
        matches = []
        for p_idx, p_box in enumerate(pred_boxes):
            for g_idx, g_box in enumerate(gt_boxes):
                iou = compute_iou(p_box, g_box)
                dist = compute_center_distance(p_box, g_box)
                # IoU가 임계값 이상이거나, 중심점 거리가 기준치 이내이면 매칭 후보로 인정
                if iou >= self.iou_threshold or dist <= self.max_center_dist:
                    score = iou + max(0.0, 1.0 - dist / self.max_center_dist)
                    matches.append((score, p_idx, g_idx))

        # 매칭 유사도 높은 순으로 정렬 후 1:1 확정
        matches.sort(key=lambda x: x[0], reverse=True)
        for _, p_idx, g_idx in matches:
            if p_idx not in matched_pred and g_idx not in matched_gt:
                matched_pred.add(p_idx)
                matched_gt.add(g_idx)

        tp = len(matched_pred)
        fp = n_pred - tp
        fn = n_gt - tp
        return tp, fp, fn

    def evaluate(self, predictions: Dict[str, np.ndarray],
                 ground_truths: Dict[str, np.ndarray],
                 metadata: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        전체 데이터셋에 대한 종합 평가 및 세부 그룹 통계 집계.
        predictions: {image_id: [[x1, y1, x2, y2], ...]}
        ground_truths: {image_id: [[x1, y1, x2, y2], ...]}
        metadata: {image_id: {'equipment': '1호기', 'month': '06월', 'product_id': '001', ...}}
        """
        total_tp, total_fp, total_fn = 0, 0, 0
        img_tp, img_fp, img_fn, img_tn = 0, 0, 0, 0
        hard_tp, hard_gt_total = 0, 0

        # 다차원 분해 통계 저장소 (설비별, 월별, 제품별)
        breakdowns = {
            'equipment': {},
            'month': {},
            'product_id': {}
        }

        all_keys = sorted(list(set(ground_truths.keys()).union(set(predictions.keys()))))

        for img_id in all_keys:
            p_boxes = np.array(predictions.get(img_id, []))
            g_boxes = np.array(ground_truths.get(img_id, []))
            meta = metadata.get(img_id, {}) if metadata else {}

            # 박스 레벨 매칭
            tp, fp, fn = self.match_boxes(p_boxes, g_boxes)
            total_tp += tp
            total_fp += fp
            total_fn += fn

            # 이미지 레벨 판정 (1개 이상 검출 시 불량 판정)
            has_gt = len(g_boxes) > 0
            has_pred = len(p_boxes) > 0

            if has_gt and has_pred:
                img_tp += 1
            elif not has_gt and has_pred:
                img_fp += 1
            elif has_gt and not has_pred:
                img_fn += 1
            else:
                img_tn += 1

            # Hard Test (장비 미검 등) 집계
            if meta.get('is_hard', False):
                hard_tp += tp
                hard_gt_total += len(g_boxes)

            # 설비별 / 월별 / 제품별 분해 집계
            for dim in ['equipment', 'month', 'product_id']:
                val = str(meta.get(dim, 'unknown'))
                if val not in breakdowns[dim]:
                    breakdowns[dim][val] = {'tp': 0, 'fp': 0, 'fn': 0, 'images': 0, 'targets': 0}
                breakdowns[dim][val]['tp'] += tp
                breakdowns[dim][val]['fp'] += fp
                breakdowns[dim][val]['fn'] += fn
                breakdowns[dim][val]['images'] += 1
                breakdowns[dim][val]['targets'] += len(g_boxes)

        # 전체 박스 단위 지표 계산
        box_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        box_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        box_f1 = (2 * box_p * box_r / (box_p + box_r)) if (box_p + box_r) > 0 else 0.0

        # 전체 이미지 단위 지표 계산
        img_acc = (img_tp + img_tn) / len(all_keys) if all_keys else 0.0
        img_p = img_tp / (img_tp + img_fp) if (img_tp + img_fp) > 0 else 0.0
        img_r = img_tp / (img_tp + img_fn) if (img_tp + img_fn) > 0 else 0.0
        img_fpr = img_fp / (img_fp + img_tn) if (img_fp + img_tn) > 0 else 0.0
        img_f1 = (2 * img_p * img_r / (img_p + img_r)) if (img_p + img_r) > 0 else 0.0

        # Hard Test Wilson CI
        hard_r, hard_ci_l, hard_ci_u = wilson_score_interval(hard_tp, hard_gt_total)

        # 다차원 분해 테이블 생성
        summary_tables = {}
        for dim, dim_data in breakdowns.items():
            rows = []
            for k, d in sorted(dim_data.items()):
                p = d['tp'] / (d['tp'] + d['fp']) if (d['tp'] + d['fp']) > 0 else 0.0
                r = d['tp'] / (d['tp'] + d['fn']) if (d['tp'] + d['fn']) > 0 else 0.0
                f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                rows.append({
                    dim: k,
                    'Images': d['images'],
                    'Targets': d['targets'],
                    'TP': d['tp'],
                    'FP': d['fp'],
                    'FN': d['fn'],
                    'Precision': round(p, 4),
                    'Recall': round(r, 4),
                    'F1-Score': round(f1, 4)
                })
            summary_tables[dim] = pd.DataFrame(rows)

        return {
            'box_level': {
                'precision': box_p, 'recall': box_r, 'f1': box_f1,
                'tp': total_tp, 'fp': total_fp, 'fn': total_fn,
                'total_targets': total_tp + total_fn
            },
            'image_level': {
                'accuracy': img_acc, 'precision': img_p, 'recall': img_r,
                'fpr': img_fpr, 'f1': img_f1, 'total_images': len(all_keys)
            },
            'hard_test': {
                'recall': hard_r, 'ci_95_lower': hard_ci_l, 'ci_95_upper': hard_ci_u,
                'tp': hard_tp, 'total': hard_gt_total
            },
            'tables': summary_tables
        }

    def print_breakdown_reports(self, title: str, results: Dict[str, Any]):
        """
        설비별, 월별, 제품별 세부 성능 테이블을 콘솔에 가독성 높게 출력.
        """
        b = results['box_level']
        im = results['image_level']
        h = results['hard_test']
        tables = results['tables']

        print(f"\n{'='*80}")
        print(f" [최종 OOF 성능 평가 결과] {title}")
        print(f"{'='*80}")
        print(f" ▶ 박스 단위 전체 성능: Precision = {b['precision']:.4f} | Recall = {b['recall']:.4f} | F1-Score = {b['f1']:.4f} (TP={b['tp']}, Targets={b['total_targets']})")
        print(f" ▶ 이미지 단위 전체 성능: Accuracy = {im['accuracy']:.4f} | Recall(NG) = {im['recall']:.4f} | 과검률(FPR) = {im['fpr']:.4f}")
        if h['total'] > 0:
            print(f" ▶ Hard Test 재현율 (Wilson 95% CI): {h['recall']:.4f} [{h['ci_95_lower']:.4f} ~ {h['ci_95_upper']:.4f}] ({h['tp']}/{h['total']})")

        # 1. 설비별 성능 테이블
        print(f"\n[1] 설비별(1, 2, 3호기) 성능 테이블:")
        print(tables['equipment'].to_string(index=False))

        # 2. 월별 성능 테이블
        print(f"\n[2] 월별(6, 7, 8, 9월) 성능 테이블:")
        print(tables['month'].to_string(index=False))

        # 3. 제품별 성능 테이블
        print(f"\n[3] 제품별(001, 002) 성능 테이블:")
        print(tables['product_id'].to_string(index=False))
        print(f"{'='*80}\n")
