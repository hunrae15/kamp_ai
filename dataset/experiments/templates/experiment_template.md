# [EXP-XX] 실험 제목 (예: X선 곱셈 물리 합성 증강 효과 검증)

* **실행 일자**: 2026-09-XX
* **담당자 / 작성자**: 
* **관련 노트북 / 코드**: `03_augment.ipynb` / `train_augment.py`

---

## 1. 실험 배경 및 가설 (Hypothesis)

* **문제 정의**: 
  - (예: 이물 위치가 막대 끝으로 거의 고정되어 있어 지도학습 모델이 위치를 암기하고 새로운 형태나 위치의 이물에 취약함)
* **가설 (Hypothesis)**:
  - (예: X선 Beer-Lambert 법칙에 기반한 물리 곱셈 합성을 적용하여 막대 중간 및 다양한 위치에 이물을 합성 증강하면, 위치 암기 편향을 극복하고 임의 위치의 이물 탐지율이 향상될 것이다.)

---

## 2. 변경 내용 (Changes)

* **베이스라인 대비 변경점**:
  1. 
  2. 
* **데이터셋 분할**: `Group Split (date_hour)` / 5-Fold
* **하이퍼파라미터 / 설정값**:
  - 모델 백본:
  - 입력 해상도:
  - 에폭 / 배치 크기:
  - 주요 파라미터:

---

## 3. 검증 전략 (Validation Plan)

* **검증 데이터**: 누수 차단 Group Split Val 세트 (100장) + 가상 양품 세트 (30~50장)
* **평가 지표**:
  - 1차 지표 (Primary): Box F1-Score, Box Recall
  - 2차 지표 (Secondary): Image FPR (과검률), Hard Test Recall (Wilson 95% CI)
  - 보조 지표: 호기별 편차, 추론 지연시간 (Latency)

---

## 4. 실험 결과 (Quantitative Results)

### [공통 평가 틀 산출 결과]

| 평가 영역 | 세부 지표 | 베이스라인 (이전 최고) | 본 실험 결과 (EXP-XX) | 증감 ($\Delta$) |
| :--- | :--- | :---: | :---: | :---: |
| **박스 단위** | **Precision** | | | |
| | **Recall** | | | |
| | **F1-Score** | | | |
| **이미지 단위** | **Accuracy** | | | |
| | **Recall (NG)** | | | |
| | **FPR (과검률)** | | | |
| **Hard Test** | **Recall** | | | |
| | **Wilson 95% CI** | | | |
| **호기별 성능** | **3호기 F1 (001)** | | | |
| | **1호기 F1 (002)** | | | |
| | **2호기 F1 (002)** | | | |

---

## 5. 정성적 분석 및 오류 분석 (Qualitative / Error Analysis)

* **탐지 성공 사례 (True Positive)**:
  - (이미지 첨부 또는 경로, 특징 설명)
* **미탐지 사례 (False Negative)**:
  - (어떤 조건에서 놓쳤는가? 저대비, 막대 경계면, 노이즈 등)
* **오탐지 사례 (False Positive)**:
  - (가상 양품이나 정상 영역에서 무엇을 결함으로 오인했는가?)

---

## 6. 결론 및 다음 단계 (Decision & Next Steps)

* **가설 검증 판정**: [채택 (Accept) / 기각 (Reject) / 추가 검증 필요 (Need More Iteration)]
* **핵심 인사이트**:
  1. 
  2. 
* **다음 실험 연계 계획**:
  - (예: EXP-03B로 확률 보정 Temperature Scaling 추가 실험 진행)
