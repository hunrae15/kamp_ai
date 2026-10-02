# kamp-v2 (KAMP 과제④ X-ray 이물 탐지)

## 폴더
- data/yolo.zip : YOLO 학습·평가 데이터 전부 (불량 directional본 + 가상 양품 + 대조군 ctrl, 목록·yaml 포함). 설명은 압축 안 yolo/README.txt
- data/meta.zip : 분석용 메타 (splits.csv, index.csv, labels/final, normal_masks, ctrl_masks, reports, track1)
- src/  : 데이터 생성 스크립트 (로컬에서 실행한 것, 재현용). dotscan.py = scan_dots 고전 CV
- docs/ : 작업 기록 md, 설계안 PDF. 시작은 `docs/0.project_status.md`(현황·문서 안내), 데이터 파이프라인 요약은 `docs/6.data_pipeline_summary.md`
- notebooks/ : Colab 노트북 저장 위치
- runs/ : 학습 결과 저장 위치

## Colab 시작
```python
from google.colab import drive
drive.mount('/content/drive')
D = '/content/drive/MyDrive/kamp-v2'
!unzip -q {D}/data/yolo.zip -d /content      # -> /content/yolo (yaml path와 일치)
!unzip -q {D}/data/meta.zip -d /content      # -> /content/meta (분석 때만)

from ultralytics import YOLO
YOLO('yolov8n.pt').train(data='/content/yolo/data_ok25.yaml', project=f'{D}/runs', name='baseline_ok25')
```
- Drive에서 바로 읽지 말고 매 세션 /content 에 풀어서 사용
- 양품 비율: data_ok0 / 10 / 25 / 50 / 100 .yaml
- 이미지 파일명(<id>.png, <id>_ok.png, <id>_ctrl.png)의 id로 meta/splits.csv 와 연결 (호기·형태·라벨 출처·hard)
