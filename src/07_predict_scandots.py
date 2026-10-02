"""베이스라인 B0: 고전 CV(scan_dots, 학습 없음)로 채점 대상 목록을 예측해 06_evaluate.py 형식 CSV 로 저장.

conf = scan_dots 반응값 (블랙햇 또는 1~2픽셀 점의 중앙값 차). 기본 기준(thr=10, 3호기는 노이즈 적응)을 넘은 점만 나온다.
주의: 자동 라벨은 scan_dots 로 보정·감사되었으므로 이 베이스라인의 성적은 라벨과 순환 관계다.
      human·manual 라벨 이미지 성적을 독립 평가로 볼 것 (docs/5.model_review_critique.md 약점 ①).

사용: python src/07_predict_scandots.py [--yolo work/yolo] [--out work/preds/b0_scandots.csv]
"""
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

import dotscan

ROOT = Path(__file__).resolve().parents[1]
LISTS = ("val", "val_ok", "val_ctrl", "test", "test_ok", "test_ctrl")


def run(path):
    g = np.array(Image.open(path))
    return Path(path).stem, dotscan.scan_dots(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", type=Path, default=ROOT / "work" / "yolo")
    ap.add_argument("--out", type=Path, default=ROOT / "work" / "preds" / "b0_scandots.csv")
    a = ap.parse_args()
    paths = [str(a.yolo / l.strip()) for k in LISTS for l in (a.yolo / f"{k}.txt").read_text().splitlines() if l.strip()]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with Pool() as pool, open(a.out, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["image", "cx", "cy", "conf"])
        for stem, dots in pool.imap(run, paths, chunksize=16):
            for v, x, y in dots:
                w.writerow([stem, f"{x:.2f}", f"{y:.2f}", f"{v:.3f}"])
                n += 1
    print(f"{len(paths)}장, 예측 점 {n}개 -> {a.out}")


if __name__ == "__main__":
    main()
