"""합성 시험 세트 채점 (문서 7 5.4절, 문서 8).

맞춤 = conf ≥ 임계값인 예측이 (a) 중심이 이물 마스크(3px 확장) 안이거나 (b) 정답 박스와 IoU ≥ 0.5.
  이물 하나에 예측 여러 개면 하나만 인정(나머지는 중복, 오탐 아님).
  (b)는 09-30 추가: 링(G)·군집(C)·휜 선(L)은 박스 가운데가 빈 공간이라 정확한 박스도 (a)로는 미검이 된다.
  --match mask 로 (a)만 쓰는 이전 규칙을 재현한다. 박스 크기(w, h)가 없는 예측(B0)은 (a)만 적용된다.
임계값 = 06_evaluate 가 val 실제 점으로 정한 값 (합성 세트로 정하지 않는다). --metrics 로 metrics.json 을 주거나 --thr 로 직접.
오탐 = 맞춤이 아닌 예측 (이미지 단위로 "다른 곳 오탐 있음" 비율 보고).

입력 예측 CSV: image, cx, cy, [w, h,] conf  (06 과 같은 형식. 합성·null·line 이미지 포함)
출력: <out>/summary.md, metrics.json, per_object.csv

사용
  python src/09_evaluate_synth.py --pred runs/preds_synth_yolo_ok25.csv --metrics runs/eval_yolo_ok25/metrics.json \
      --name yolo_ok25 --seen D
  (--seen: 이 모델이 학습에서 본 계열. 나머지는 T-unseen 으로 묶어 보고. 예: M4-L 이면 --seen D,B,F,C,T)

예측 만들기
  YOLO : python src/09_evaluate_synth.py --predict-yolo runs/baseline_ok25/weights/best.pt --pred runs/preds_synth_yolo_ok25.csv
  B0   : python src/09_evaluate_synth.py --predict-b0 --pred runs/preds_synth_b0.csv
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DILATE = 3
IOU = 0.5
LINE_ID = "m2_002_20200915_215738_0"
FAMS = ("D", "L", "B", "F", "C", "T")
LISTS = ["synth_fam_" + f for f in FAMS] + ["synth_G", "synth_extrap", "synth_pos", "synth_null", "synth_line"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, c - h), min(1.0, c + h)


def fr(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if n else "-"


def list_paths(yolo, name):
    return [str(yolo / l.strip()) for l in (yolo / f"{name}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]


def predict_yolo(weights, yolo, out_csv, imgsz=640):
    from ultralytics import YOLO
    model = YOLO(weights)
    with open(out_csv, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["image", "cx", "cy", "w", "h", "conf"])
        for name in LISTS:
            paths = list_paths(yolo, name)
            for i in range(0, len(paths), 128):
                for r in model.predict(paths[i:i + 128], imgsz=imgsz, conf=0.001, verbose=False, stream=True):
                    for (cx, cy, bw, bh), c in zip(r.boxes.xywh.tolist(), r.boxes.conf.tolist()):
                        w.writerow([Path(r.path).stem, f"{cx:.2f}", f"{cy:.2f}", f"{bw:.2f}", f"{bh:.2f}", f"{c:.5f}"])


def _b0_one(path):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import dotscan
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return Path(path).stem, dotscan.scan_dots(g)


def predict_b0(yolo, out_csv, workers=8):
    from multiprocessing import Pool
    paths = [p for name in LISTS for p in list_paths(yolo, name)]
    with open(out_csv, "w", newline="", encoding="utf-8") as fp, Pool(workers) as pool:
        w = csv.writer(fp)
        w.writerow(["image", "cx", "cy", "conf"])
        for stem, dets in pool.imap(_b0_one, paths, chunksize=16):
            for v, x, y in dets:
                w.writerow([stem, f"{x:.2f}", f"{y:.2f}", f"{v:.3f}"])


def iou_box(x, y, w, h, g):
    """예측 (중심, 크기) 와 정답 박스 (x0..x1, y0..y1 픽셀 포함) 의 IoU"""
    gx0, gy0, gx1, gy1 = float(g["x0"]), float(g["y0"]), float(g["x1"]) + 1, float(g["y1"]) + 1
    ix = max(0.0, min(x + w / 2, gx1) - max(x - w / 2, gx0))
    iy = max(0.0, min(y + h / 2, gy1) - max(y - h / 2, gy0))
    inter = ix * iy
    return inter / (w * h + (gx1 - gx0) * (gy1 - gy0) - inter)


def evaluate(pred_csv, yolo, thr, name, out, seen, match="mask_or_box"):
    ev = yolo / "eval_synth"
    gt = {r["image"]: r for r in csv.DictReader(open(ev / "gt.csv", encoding="utf-8"))}
    null = [r["image"] for r in csv.DictReader(open(ev / "null.csv", encoding="utf-8"))]
    line_gt = [r for r in csv.DictReader(open(yolo / "eval/gt.csv", encoding="utf-8-sig")) if r["image"] == LINE_ID]
    preds = defaultdict(list)
    for p in csv.DictReader(open(pred_csv, encoding="utf-8-sig")):
        if float(p["conf"]) >= thr:
            preds[p["image"]].append((float(p["cx"]), float(p["cy"]), float(p["conf"]),
                                      float(p.get("w") or 0), float(p.get("h") or 0)))
    ker = np.ones((2 * DILATE + 1, 2 * DILATE + 1), np.uint8)

    rows = []
    for img, g in gt.items():
        m = cv2.imread(str(ev / "masks" / f"{img}.png"), cv2.IMREAD_GRAYSCALE) > 0
        md = cv2.dilate(m.astype(np.uint8), ker).astype(bool)
        H, W = m.shape
        by_mask, by_box = [], []
        for x, y, c, w, h in preds[img]:
            if md[min(max(int(round(y)), 0), H - 1), min(max(int(round(x)), 0), W - 1)]:
                by_mask.append(c)
            elif match == "mask_or_box" and w > 0 and iou_box(x, y, w, h, g) >= IOU:
                by_box.append(c)
        inside = by_mask + by_box
        outside = len(preds[img]) - len(inside)
        rows.append(dict(image=img, set=g["set"], family=g["family"], position=g["position"], extrap=g["extrap"],
                         difficulty=g["difficulty"], machine=g["machine"], size=g["size"], mu=g["mu"],
                         hit=int(bool(inside)), hit_mask=int(bool(by_mask)), conf=max(inside) if inside else 0.0,
                         fp_elsewhere=int(outside > 0)))
    with open(out / "per_object.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def agg(sel):
        rs = [r for r in rows if sel(r)]
        return sum(r["hit"] for r in rs), len(rs), sum(r["fp_elsewhere"] for r in rs)

    rule = f"마스크 {DILATE}px 확장 안" + (f" 또는 정답 박스 IoU ≥ {IOU}" if match == "mask_or_box" else "")
    M = dict(name=name, thr=thr, seen=sorted(seen), match=match)
    L = [f"# 합성 시험 세트 채점: {name}", "",
         f"- 예측: `{pred_csv}` · 임계값 {thr} (val 실제 점 기준) · 맞춤: {rule}",
         f"- 학습에서 본 계열(seen): {', '.join(sorted(seen)) or '없음'}", "",
         "## 계열별 재현율 (fam 세트, 계열당 300)", "",
         "| 계열 | 구분 | 재현율 [95% CI] | 마스크 규칙만 | 다른 곳 오탐 이미지 |", "|---|---|---|---|---|"]
    M["family"] = {}
    for f in FAMS + ("G",):
        st = "fam" if f != "G" else "G"
        k, n, fp = agg(lambda r: r["set"] == st and r["family"] == f)
        tag = "seen" if f in seen else "**unseen**"
        km = sum(r["hit_mask"] for r in rows if r["set"] == st and r["family"] == f)
        M["family"][f] = dict(k=k, n=n, recall=k / n if n else None, seen=f in seen, k_mask_only=km)
        L.append(f"| {f} | {tag} | {fr(k, n)} | {km} | {fp}/{n} |")
    for tag, cond in (("seen", lambda r: r["family"] in seen), ("unseen", lambda r: r["family"] not in seen)):
        k, n, _ = agg(lambda r: r["set"] in ("fam", "G") and cond(r))
        M[f"T-{tag}"] = dict(k=k, n=n)
        L.append(f"| T-{tag} 합계 | | {fr(k, n)} | | |")

    L += ["", "## 계열 × 난이도(대비 구간)", "", "| 계열 | easy | medium | hard |", "|---|---|---|---|"]
    for f in FAMS:
        cells = []
        for d in ("easy", "medium", "hard"):
            k, n, _ = agg(lambda r: r["set"] == "fam" and r["family"] == f and r["difficulty"] == d)
            cells.append(f"{100 * k / n:.1f}% ({k}/{n})" if n else "-")
        L.append(f"| {f} | " + " | ".join(cells) + " |")

    L += ["", "## 외삽 (T-extrap, 계열당 100 = 모드별 25)", "",
          "괄호 = 마스크 규칙만 썼을 때 (다를 때만 표시)", "", "| 계열 | 작게 | 크게 | 대비 약하게 | 대비 강하게 |", "|---|---|---|---|---|"]
    M["extrap"] = {}
    for f in FAMS:
        cells = []
        for mo in ("size_small", "size_large", "mu_low", "mu_high"):
            k, n, _ = agg(lambda r: r["set"] == "extrap" and r["family"] == f and r["extrap"] == mo)
            km = sum(r["hit_mask"] for r in rows if r["set"] == "extrap" and r["family"] == f and r["extrap"] == mo)
            M["extrap"][f"{f}_{mo}"] = dict(k=k, n=n, k_mask_only=km)
            cells.append((f"{k}/{n}" + (f" ({km})" if km != k else "")) if n else "-")
        L.append(f"| {f} | " + " | ".join(cells) + " |")

    L += ["", "## 위치 (T-pos, D 계열 각 100)", "", "| 위치 | 재현율 [95% CI] |", "|---|---|"]
    M["pos"] = {}
    for pos, lab in (("bar_end", "막대 끝 (원래 점 자리)"), ("bar_body", "막대 몸통"), ("edge", "제품 가장자리"), ("air", "공기(제품 밖)")):
        k, n, _ = agg(lambda r: r["set"] == "pos" and r["position"] == pos)
        M["pos"][pos] = dict(k=k, n=n)
        L.append(f"| {lab} | {fr(k, n)} |")

    n_null = len(null)
    k_null = sum(1 for i in null if preds[i])
    M["null"] = dict(k=k_null, n=n_null)
    hit_line = None
    if line_gt:
        g = line_gt[0]
        x0, x1 = float(g["cx"]) - float(g["w"]) / 2 - DILATE, float(g["cx"]) + float(g["w"]) / 2 + DILATE
        y0, y1 = float(g["cy"]) - float(g["h"]) / 2 - DILATE, float(g["cy"]) + float(g["h"]) / 2 + DILATE
        cs = [c for x, y, c, *_ in preds[LINE_ID] if x0 <= x <= x1 and y0 <= y <= y1]
        hit_line = dict(hit=bool(cs), conf=max(cs) if cs else None)
    M["line"] = hit_line
    L += ["", "## 대조군 · 실제 선", "",
          f"- T-null (μ=0 합성 = test 양품 원본 {n_null}장) 반응 이미지: {fr(k_null, n_null)}",
          f"- T-line (실제 선 이물 {LINE_ID}): " + ("검출" if hit_line and hit_line["hit"] else "미검출")
          + (f" (conf {hit_line['conf']:.3f})" if hit_line and hit_line["hit"] else ""), ""]
    (out / "metrics.json").write_text(json.dumps(M, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--yolo", default=str(ROOT / "data/yolo"))
    ap.add_argument("--metrics", help="06_evaluate 의 metrics.json (val 99.5% 임계값을 읽음)")
    ap.add_argument("--thr", type=float)
    ap.add_argument("--name", default="model")
    ap.add_argument("--seen", default="D", help="학습에서 본 계열 (쉼표 구분). 점만 본 모델 = D")
    ap.add_argument("--out")
    ap.add_argument("--predict-yolo", metavar="WEIGHTS")
    ap.add_argument("--predict-b0", action="store_true")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--match", choices=["mask_or_box", "mask"], default="mask_or_box",
                    help="mask = 09-30 이전 규칙 (마스크 중심 맞춤만)")
    a = ap.parse_args()
    yolo = Path(a.yolo)
    if a.predict_yolo:
        predict_yolo(a.predict_yolo, yolo, a.pred, a.imgsz)
    if a.predict_b0:
        predict_b0(yolo, a.pred)
    thr = a.thr
    if thr is None and a.metrics:
        thr = json.loads(Path(a.metrics).read_text(encoding="utf-8"))["val 99.5% 임계값"]["thr"]
    if thr is None:
        print("예측만 저장함 (채점하려면 --thr 또는 --metrics)")
        return
    out = Path(a.out or Path(a.pred).with_name(f"eval_synth_{a.name}"))
    out.mkdir(parents=True, exist_ok=True)
    seen = {s.strip() for s in a.seen.split(",") if s.strip()}
    evaluate(a.pred, yolo, thr, a.name, out, seen, a.match)


if __name__ == "__main__":
    main()
