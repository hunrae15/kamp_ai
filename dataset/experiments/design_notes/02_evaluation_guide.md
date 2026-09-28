# 📊 [설계 노트 02] 공통 평가 틀 (Common Evaluation Framework) 가이드

* **작성일**: 2026-09-25
* **참조 모듈**: `baseline/metrics.py` (`CommonEvaluator`)

---

## 1. 공통 평가 틀의 필요성

객체 탐지(YOLO), 패치 분류(CNN), 비지도 이상탐지(PatchCore), 규칙 기반(고전 CV)은 **모델 출력 형태가 서로 완전히 다릅니다**:
- YOLO: 바운딩 박스 좌표 + 클래스 확률
- 2단계 패치 CNN: 제안된 패치별 이물 확률
- PatchCore: 픽셀별 이상 히트맵 + 이미지 단위 이상 점수
- 고전 CV: 연결요소(Blob) 중심점 및 마스크

이들을 서로 다른 잣대(예: YOLO는 mAP, PatchCore는 AUROC)로 비교하면 공정한 비교가 불가능합니다.  
따라서 본 프로젝트는 **모든 모델 출력을 공통 지표 4대 영역으로 표준화**하여 평가합니다.

---

## 2. 세부 평가 지표 및 계산 공식

### ① 박스 단위 성능 (Box-level Precision / Recall / F1)
* **매칭 기준**:
  - 초미세 점(1~10px)의 특성상 IoU 0.5 기준은 1~2 픽셀 오차에도 매칭이 실패할 수 있습니다.
  - 따라서 **IoU $\ge 0.25$** 또는 **유클리드 중심점 거리 $\le 8$px** 중 하나를 만족하면 True Positive(TP)로 인정합니다 (이분 매칭).
* **수식**:
  $$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

### ② 이미지 단위 판정 및 과검률 (Image-level Classification & FPR)
* **판정 규칙**: 이미지 내에 검출된 점이 1개 이상이면 **불량(NG)**, 0개이면 **정상(Pass)**.
* **과검률 (False Positive Rate, FPR)**:
  $$\text{FPR} = \frac{FP_{img}}{FP_{img} + TN_{img}}$$
  가상 양품(Virtual Normal) 영상 세트에서 불량으로 잘못 판정한 비율. 공정 수율 저하를 막기 위해 **FPR $\le 0.05$ (5% 이하)** 유지가 목표.

### ③ Hard Test 재현율 및 Wilson 95% 신뢰구간
* **배경**:
  - "장비가 놓친 점(장비 미검)"이나 저대비 극미세 점은 데이터 수가 수십 장 수준으로 적습니다.
  - 소표본에서는 단순 퍼센트(예: "80% 달성")가 통계적으로 신뢰할 수 없으므로, **Wilson Score Interval**을 함께 보고합니다.
* **Wilson Score 수식**:
  $$\text{CI}_{95\%} = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}} \quad (z = 1.95996)$$

### ④ 호기별 성능 분해 (Equipment Breakdown)
* **목적**:
  - 3호기(001 제품, 노이즈 $\sigma=1.48$)와 1·2호기(002 제품, 노이즈 $\sigma=2.97$)의 해상도 및 영상 노이즈 특성이 다름.
  - 전체 평균 뒤에 숨겨진 특정 호기에서의 성능 급락(예: 노이즈가 큰 2호기에서의 미탐)을 방지하고, 호기별 편차를 정량화.

---

## 3. 코드 연동 방법

```python
from baseline.metrics import CommonEvaluator

evaluator = CommonEvaluator(iou_threshold=0.25, max_center_dist=8.0)

# predictions: {image_id: [[x1, y1, x2, y2], ...]}
# ground_truths: {image_id: [[x1, y1, x2, y2], ...]}
# metadata: {image_id: {'equipment': '3호기', 'product': '001', 'is_hard': False}}

results = evaluator.evaluate(predictions, ground_truths, metadata)
evaluator.print_summary_table("모델명", results)
```
