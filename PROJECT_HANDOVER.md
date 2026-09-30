# 🚀 [PROJECT HANDOVER] KAMP X-ray 완제품 이물질 탐지 AI 경진대회

> **다른 PC(노트북)에서 작업 재개 시 필독 가이드 (최종 갱신: 2026-09-30 00:15)**  
> 이 문서는 집 노트북 또는 다른 PC 환경에서 본 프로젝트를 이어서 진행할 때, 새로운 AI 에이전트(Antigravity/Cursor/Claude 등) 및 팀원이 **지금까지의 모든 진행 흐름, 30에폭 정규 완주 결과, 과검률 0.00% 달성 및 골든 마진 분석, 그리고 차기 2단계 하이브리드 실험과 미탐 분석을 100% 동일하게 복원**할 수 있도록 작성된 종합 인수인계 마스터 문서입니다.

---

## 📌 0. 새 PC에서 작업 재개하는 초간단 3단계

1. **저장소 열기**: 본 프로젝트 폴더(`4. X-ray 검사장비 AI 데이터셋`)를 새 PC의 IDE(Antigravity / VS Code)로 엽니다.
2. **Google Drive 연동 확인**: 팀원 공유 드라이브 `kamp-v2` 바로가기가 내 Google Drive에 연결되어 있는지 확인합니다.
3. **AI 에이전트에게 시작 프롬프트 입력**:
   > *"PROJECT_HANDOVER.md 파일을 완벽히 숙지하고, 4장에 명시된 다음 할 일 우선순위(02_two_stage_hybrid_experiment.ipynb 실행 및 미탐 조건 분석)를 이어서 진행해줘."*

---

## 🎯 1. 프로젝트 개요 및 핵심 미션

* **대회명**: 중소벤처기업부 KAMP 제조데이터 AI 경진대회
* **과제명**: 과제④ X-ray 검사장비 영상 기반 완제품 내부 미세 이물질(결함) 자동 탐지 및 **AI 미탐지 조건 분석**
* **팀명**: KAI26
* **데이터 도메인 특성**:
  * **1호기, 2호기**: 002 제품군 전담 (316×332 또는 332×352 크롭 영상, 노이즈 $\sigma = 1.48$)
  * **3호기**: 001 제품군 전담 (576×444 원본 센서 영상, 노이즈 $\sigma = 2.97$)
  * **결함 형태**: 테스트피스 막대 끝에 박힌 3~8px 수준의 초미세 어두운 원형 점 (일부 3개형 제품)
  * **데이터 특이점**: 원본 데이터 전량 불량(NG) 영상만 존재(정상 0장), 검사장비 빨간색/파란색 테두리선 물리 각인
* **대회 전략적 승부처**:
  * 승부처 ①: **재현율 유지(≥ 99.5%) 하에 과검률(9.46% $\rightarrow$ 1% 미만) 극적 억제 (YOLO-B 및 Two-Stage)**.
  * 승부처 ②: **크기, 형태, 호기 노이즈별 미탐 한계선 정량 규명 (공모전 핵심 과제인 'AI 미탐지 조건 분석' 직결)**.

---

## 🏆 2. [2026-09-30 최신 확정] YOLO 30에폭 공식 채점 결과

Colab T4 GPU에서 Colab 로컬 SSD 격리 학습, Assertion Gate 통과, 30에폭 완주 후 공식 채점기(`src/06_evaluate.py`)로 산출된 최종 공식 리더보드입니다.

### 📊 공식 단일 채점 리더보드 비교표

| Model ID | 모델명 | Threshold | Test Recall (%) | Test 과검률 (FPR %) | AUROC | 장비 미검 (Hard 27개) | 사람 라벨 (독립 133장) | 지운 흔적 오탐 (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** | 고전 CV (`scan_dots`) | Fixed (10) | **99.91%** | 9.46% | 0.9987 | 27/27 (100.0%) | 133/133 (100.0%) | 0.0% |
| **B1** | YOLO-A (양품 0%) | 0.756 | 97.84% | 1.25% | 0.9994 | 26/27 (96.3%) | 126/133 (94.7%) | 0.0% |
| **B2** | **YOLO-B (양품 25%)** | **0.733** | **98.97%** | **0.00%** | **1.0000** | **27/27 (100.0%)** | **130/133 (97.7%)** | **0.0%** |

*(산출 파일 위치: Google Drive `kamp-v2/runs/official_benchmark_comparison_table.csv`, `.md`, `official_comparison_chart.png`)*

---

## 💡 3. 심층 분석: 과검률 0.00%와 AUROC 1.0000의 진실

### ① 과검률 0.00%의 원리 및 데이터 누수 검증
* **데이터 누수 0건 입증**:
  - `05_build_yolo.py` 142행 `assert all(len(v) == 1 for v in where.values())` 통과. Train/Val/Test 간 단 1장의 ID 중복도 없음.
  - `04_merge_track1.py`에서 **호기 × 생산일 묶음 층화 분할**을 적용하여 날짜/배치 누출 원천 차단.
  - 대조군인 YOLO-A는 동일한 테스트셋에서 1.25%(7장 오탐)를 기록함. YOLO-B에서 0%가 된 것은 25% 가상 양품 투입에 따른 실제 네거티브 학습 효과임.
* **학습 메커니즘**:
  - 364장의 빈 라벨(`.txt`) 양품 영상을 학습하면서, FPN 헤드가 배경 구조물(트레이 테두리, 노이즈)에 박스를 칠 때마다 강력한 분류 손실($L_{cls}$) 페널티 부여.
  - 양품 영상의 최고 신뢰도(Confidence)가 0.571 이하로 억제되어 공식 임계값(0.733)을 넘는 박스가 0건 발생.

### ② "골든 마진(Golden Margin)"의 발견과 AUROC 1.0000
* **점수 분포 현황**:
  $$\text{양품 최고 점수}(0.571) < \mathbf{[골든\ 마진:\ 0.571 \sim 0.715]} < \text{미탐 11개 점수}(0.715 \sim 0.731) < \text{공식 임계값}(0.733)$$
* **미탐 점 11개의 실체**:
  - 리더보드에서 재현율이 98.97%인 이유는 점 11개를 완전히 놓친 것이 아니라, **0.715 ~ 0.731의 고신뢰도로 검출되었으나 공식 임계값(0.733)에 불과 0.002 ~ 0.018 차이로 미달**했기 때문임.
* **AUROC 1.0000의 의미**:
  - 모든 불량 이미지(562장)의 최고 점수가 모든 양품 이미지(560장)의 최고 점수(0.571)보다 높음.
  - 정상과 불량의 이미지 순위 역전이 0건이므로 수학적으로 AUROC = 1.0000 성립.
  - 만약 임계값을 골든 마진 구간(예: 0.650)으로 설정할 경우, **Test Recall 100.0%, 과검률 0.00%의 완벽 분리가 가능함**.

### ③ 1에폭 버그의 자연 치유 및 3호기 편향 극복
* **지운 흔적 오탐 0건**: 1에폭 모델에서 보였던 인페인팅 자국 오탐(57장)이 30에폭 수렴 후 **0/560 (0.0%)**으로 완전 박멸.
* **3호기 노이즈 적응**: YOLO-A의 미탐 23개는 전량 3호기(노이즈 $\sigma=2.97$)에서 발생했으나, YOLO-B는 3호기 정상 배경을 학습하여 미탐을 11개로 52% 이상 급감시킴.

### ④ 심사위원 대응용 주의사항 (Caveat)
* 본 평가셋의 양품(`test_ok`, 560장)은 인페인팅 기반 가상 양품이므로, 실제 공장 라인 실전 투입 시에는 분진/온도 변화로 약 0.1~0.5%의 과검이 발생할 수 있음. 보고서에는 **"가상 양품 560장 기준 과검률 0.00% 달성 (고전 CV 9.46% 대비 완전 억제)"**로 명시할 것.

---

## 🛠️ 4. 노트북 및 파이프라인 시스템 구조

모든 코드는 구글 공유 드라이브(`kamp-v2`)와 연동되어 실행할 수 있도록 3단계 노트북으로 분리 완비되어 있습니다.

| 노트북 파일명 | 위치 | 역할 및 상태 |
| :--- | :--- | :--- |
| **`00_drive_file_manager.ipynb`** | `kamp-v2/notebooks/` | 드라이브 파일 감사, 1에폭 잔재 원클릭 청소, FUSE 중복 파일 제거 |
| **`01_yolo_30ep_experiment.ipynb`** | `kamp-v2/notebooks/` | YOLO-A/B 30에폭 로컬 SSD 학습, Assertion Gate, 공식 채점 **(실행 완료)** |
| **`02_two_stage_hybrid_experiment.ipynb`** | `kamp-v2/notebooks/` | **[다음 실행 대상]** B0 후보 생성 + 32×32 PatchVerifierCNN 하이브리드 검증 |

### 핵심 소스 코드 (`src/`)
* **`src/06_evaluate.py`**: **[절대 수정 금지]** 팀 공용 공식 채점기 (MATCH_PX=5.0, Val Recall 99.5% 임계값 자동 산출).
* **`src/08_two_stage_pipeline.py`**: B0 고전 CV + 경량 CNN 결합 독립 파이프라인 모듈.
* **`src/dotscan.py`**: B0 고전 CV 핵심 알고리즘 (`scan_dots`).

---

## 🏃 5. 새 PC에서 즉시 수행할 작업 순서 (Action Steps)

### [우선순위 1] 2단계 하이브리드 파이프라인 공식 채점 (즉시 실행 가능)
1. Colab에서 `kamp-v2/notebooks/02_two_stage_hybrid_experiment.ipynb`를 엽니다.
2. **[런타임] → [모두 실행]**을 클릭합니다 (약 1분 소요).
3. **목표 및 기대 효과**:
   - B0의 초고감도 결함 탐지(재현율 99.91%)로 후보 좌표를 추출.
   - 32×32 경량 CNN(PatchVerifierCNN)이 B0의 9.46% 과검(막대 홈, 노이즈)을 필터링.
   - `06_evaluate.py`를 통해 **최종 재현율 ≥ 99.5% 유지 하에 과검률 < 1.0% 달성**을 공식 입증하여 리더보드에 4번째 모델로 등록.

### [우선순위 2] 공모전 핵심 과제: AI 미탐지 조건 정량 분석
* **재료 파일**: `runs/eval_yolo_ok25/per_gt.csv` (1,160개 점별 실측 데이터)
* **분석 내용**:
  1. 점 크기(면적/반경)별 검출 성공/실패 분포 (POD 곡선 도출).
  2. 결함 점의 명암비(Contrast, 주변 배경 대비 깊이) 임계선 도출.
  3. 3호기 고노이즈($\sigma=2.97$) 환경에서의 SNR 한계선 규명.
  4. 미탐 점 11개에 대한 시각화 갤러리 생성 (`missed_dots_analysis.png`).

### [우선순위 3] 비정형 이물(선/파편) 일반화 검증
* B0가 유일하게 놓친 실제 제품 선 모양 이물(`215738_0`)에 대한 일반화 성능 평가.
* `src/05b_fix_line_object.py` 및 LOSO(Leave-One-Set-Out) 합성 평가 연계.

---

## 📁 6. Google Drive (`kamp-v2`) 폴더 맵

```text
kamp-v2/
├── data/
│   └── yolo.zip                        # YOLO 정규 데이터셋 압축본 (169MB)
├── notebooks/
│   ├── 00_drive_file_manager.ipynb      # 드라이브 파일 관리/정리
│   ├── 01_yolo_30ep_experiment.ipynb   # YOLO 30에폭 학습 및 공식 채점 (완료)
│   └── 02_two_stage_hybrid_experiment.ipynb # 2단계 하이브리드 파이프라인 (다음 실행)
├── runs/
│   ├── b0_scandots/                    # 고전 CV 공식 기준선
│   ├── baseline_ok0/                   # YOLO-A 30에폭 완주 가중치 및 로그
│   ├── baseline_ok25/                  # YOLO-B 30에폭 완주 가중치 및 로그
│   ├── eval_yolo_ok0/                  # YOLO-A 채점 리포트, metrics.json, per_gt.csv
│   ├── eval_yolo_ok25/                 # YOLO-B 채점 리포트, metrics.json, per_gt.csv
│   ├── official_benchmark_comparison_table.csv # 최종 공식 리더보드 표
│   ├── official_benchmark_comparison_table.md  # 최종 공식 리더보드 마크다운
│   ├── official_comparison_chart.png   # 공식 비교 막대 그래프
│   │
│   ├── [M2 & M3 시리즈]
│   │   ├── M2/ , eval_yolo_M2/ , eval_synth_v2_yolo_M2/ # Dot만 학습
│   │   └── M3/ , eval_yolo_M3/ , eval_synth_v2_yolo_M3/ # 6종 전체 학습 (D,L,B,F,C,T)
│   │
│   ├── [M4 LOO 결함 배제 실험 및 시드 반복군 (M4-L, T, F, B, C)]
│   │   ├── M4-L/ , eval_yolo_M4-L/ , eval_synth_v2_yolo_M4-L/ # Line 제외
│   │   ├── M4-T_s1/, M4-T_s2/ (eval_yolo_*, eval_synth_v2_*) # Low-contrast 제외 시드 반복
│   │   ├── M4-F_s1/, M4-F_s2/ (eval_yolo_*, eval_synth_v2_*) # Fragment 제외 시드 반복
│   │   ├── M4-B_s1/, M4-B_s2/ (eval_yolo_*, eval_synth_v2_*) # Blob 제외 시드 반복
│   │   └── M4-C_s1/, M4-C_s2/ (eval_yolo_*, eval_synth_v2_*) # Cluster 제외 시드 반복
│   │
│   ├── [각 <run>별 6대 표준 산출물 구조]
│   │   ├── runs/<run>/                 # weights/best.pt, results.csv, args.yaml
│   │   ├── runs/env_<run>.json         # 학습 메타데이터, best_epoch, best_md5
│   │   ├── runs/preds_yolo_<run>.csv   # 06 평가 추론 예측 결과
│   │   ├── runs/eval_yolo_<run>/       # 06 공식 채점 리포트 (metrics.json)
│   │   ├── runs/preds_synth_yolo_<run>.csv # 09 합성 데이터 추론 예측 결과
│   │   └── runs/eval_synth_v2_yolo_<run>/ # 09 합성 v2 채점 리포트 (mask_or_box)
│   │
│   └── _teammate_oldlabel/             # [백업] 팀원의 구 라벨 기준 채점 결과 백업
└── src/
    ├── 05_build_yolo.py
    ├── 06_evaluate.py                  # [수정 금지] 공통 공식 채점 엔진
    ├── 07_predict_scandots.py
    ├── 08_two_stage_pipeline.py        # 2단계 하이브리드 엔진
    └── dotscan.py                      # 고전 CV scan_dots 알고리즘
```

### 🛡️ 절대 작업 규칙
1. **`src/06_evaluate.py`는 절대 수정하지 않는다.** 채점 공정성을 위한 불변 잣대임.
2. **Colab 학습 시 반드시 로컬 디스크(`/content/runs`)에서 완주 후 Drive로 복사한다.** (FUSE 중복 방지).
3. **새 PC에서 작업 재개 시 `02_two_stage_hybrid_experiment.ipynb`부터 실행한다.**

---
*본 문서는 2026-09-30 00:15 기준 프로젝트의 모든 최신 상태, 30에폭 완주 수치, 분석 결과, 차기 작업 순서를 100% 온전히 반영하고 있습니다.*
