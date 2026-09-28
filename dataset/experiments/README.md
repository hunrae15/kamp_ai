# 🧪 KAMP X-ray 완제품 이물질 탐지 AI 경진대회 — 실험 및 설계 기록소

본 디렉토리(`experiments/`)는 **X-ray 영상 기반 완제품 이물질 탐지 및 AI 미탐지 조건 분석** 프로젝트의 모든 가설 수립, 실험 결과, 모델 검토 과정, 설계 히스토리를 체계적으로 누적 기록하고 관리하는 전용 공간입니다.

---

## 📂 폴더 구조 안내

```text
experiments/
├── README.md                      # [현재 파일] 실험 관리 체계, 규칙 및 로드맵 가이드
├── experiment_log.md              # [실험 일지] 모든 실험의 가설, 변경점, 결과, 결론 누적 기록
├── model_benchmark_table.md       # [통합 리더보드] 모든 모델의 공통 평가 틀 기반 성능 비교표
│
├── templates/                     # [실험 템플릿]
│   └── experiment_template.md     # 새로운 실험 시작 시 복사하여 작성하는 표준 양식
│
└── design_notes/                  # [설계 과정 및 기술 분석 노트]
    ├── 01_project_architecture.md # 설계 B (4개 계열 모델 비교 + 평가 6대 항목) 전략
    ├── 02_evaluation_guide.md     # 공통 평가 틀 (박스 P/R/F1, 과검률, Wilson CI, 호기별 분해)
    └── 03_data_synthesis_and_augmentation_strategy.md # 도메인 기반 데이터 합성 및 물리 증강 전략
```

---

## 🎯 프로젝트 핵심 방향성 (설계안 요약)

* **핵심 주제**: "어디까지 잡을 수 있는가(탐지 한계)"를 측정하고, 그 한계를 운영 기준으로 막는다.
* **스토리라인**:  
  **진단(①)** $\rightarrow$ **모델 비교(②)** $\rightarrow$ **탐지 한계와 미탐 조건(③)** $\rightarrow$ **한계를 막는 임계값·재검사(④)** $\rightarrow$ **이를 가능하게 한 기법(⑤)** $\rightarrow$ **재현 가능한 코드(⑥)**
* **비교 4대 계열 (설계 B - 추천안 ★★★★★)**:
  1. **베이스라인 1: 고전 CV (`scan_dots`)** — 학습 없는 규칙 기반 기준선 (라벨 감사 자산 활용)
  2. **베이스라인 2: YOLO 기본 설정** — 최신 Ultralytics 기반 딥러닝 출발점 (누수 비교 실험)
  3. **주력 모델: YOLO + 개선** — 소형 객체 설정 + X선 물리 곱셈 합성 증강 + 확률 보정 (Ablation)
  4. **대안 A: 2단계 방식** — 점 탐지 후보(scan_dots) + 패치 CNN(ResNet18) 판정 (미탐 원인 분해)
  5. **대안 B: PatchCore** — 가상 양품 기반 비지도 이상탐지 (위치 무관성, 처음 보는 이물 대응)

---

## 📏 실험 ID 명명 규칙 (Naming Convention)

모든 실험은 고유 ID를 부여하여 추적합니다:

| 실험 ID 접두사 | 대상 영역 및 내용 | 예시 |
| :--- | :--- | :--- |
| **`EXP-00`** | 가이드북 레거시 코드 검증 및 재현 | `EXP-00-yolov3-baseline` |
| **`EXP-02`** | 02_baseline: 공통 평가 틀, 고전 CV, YOLO 기본, 누수 비교 | `EXP-02A-classic-cv`, `EXP-02B-yolo-leakage-test` |
| **`EXP-03`** | 03_augment: YOLO 개선 및 X선 곱셈 물리 합성 증강, 확률 보정 | `EXP-03A-small-obj`, `EXP-03B-xray-mult-aug` |
| **`EXP-04`** | 04_two_stage: 후보 생성(scan_dots) + 패치 CNN 판정 | `EXP-04A-candidate-recall`, `EXP-04B-patch-resnet` |
| **`EXP-05`** | 05_patchcore: 가상 양품 학습 기반 호기별 PatchCore 이상탐지 | `EXP-05A-patchcore-crop`, `EXP-05B-equip-models` |
| **`EXP-06`** | 06_analysis: 미탐 조건 분석, 합성 POD 곡선, 3단계 판정 임계값 | `EXP-06A-pod-curve`, `EXP-06B-reinspection-gate` |

---

## 📋 실험 기록 3대 원칙

1. **동일한 잣대 (Common Evaluation Framework)**:
   - 모든 모델과 실험은 반드시 `baseline/metrics.py`의 동일한 공통 평가 기준(박스 P/R/F1, 가상 양품 FPR, Hard Test Wilson CI, 호기별 성능)으로 기록합니다.
2. **누수 절대 금지 (Leakage-Free Validation)**:
   - 모든 성능 판단은 동일 배치/초 단위 연속 프레임이 격리된 `Group Split (date_hour)` 검증 세트로만 평가합니다.
   - 가상 양품과 원본 검증 세트를 명확히 구분합니다.
3. **가설 기반 기록 (Hypothesis-Driven)**:
   - 단순 하이퍼파라미터 튜닝이 아닌, "무엇을 해결하기 위한 가설인가", "실패했다면 원인이 무엇인가"를 기록하여 공모전 보고서의 오류 분석 자산으로 축적합니다.
