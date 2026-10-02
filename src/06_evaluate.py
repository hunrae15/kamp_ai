"""공통 채점: 모든 모델(고전 CV, YOLO, 2단계, PatchCore …)을 같은 잣대로 잰다.

입력
- 예측 CSV: image, cx, cy, conf  (픽셀 좌표, w·h 열은 있어도 무시)
    image = 파일명에서 .png 를 뺀 것 (<id>, <id>_ok, <id>_ctrl). conf 는 클수록 이물 (점수 척도는 모델마다 달라도 됨)
    임계값을 나중에 정하므로 가능한 낮은 conf 까지 전부 저장할 것 (YOLO: conf=0.001)
    예측이 한 줄도 없는 이미지는 "검출 없음"으로 본다. 어떤 목록(val, val_ok, test, …)에 예측이 하나도 없으면
    그 목록은 돌리지 않은 것으로 보고 건너뛴다
- <yolo>/eval/images.csv, gt.csv, masks/  (05_build_yolo.py 가 만든 정답표)

규칙
- 맞춤 = 예측 중심이 정답 점 중심에서 5px 이내 (점이 1~10px이라 IoU 대신 중심 거리). 정답 하나에 예측 하나(conf 큰 순 탐욕 매칭)
- 임계값 = val 불량에서 점 재현율 99.5%를 만족하는 가장 큰 conf (test 는 보지 않고 정함)
- 이미지 점수 = 그 이미지 예측 conf 최댓값 (없으면 -inf). 과검률 = 양품 중 점수 >= 임계값 비율
- 신뢰구간 = Wilson 95%

출력 (--out, 기본 = 예측 CSV 옆 eval_<name>/)
- summary.md   결과표 (전체, hard, 라벨 출처별, 점 출처별, 호기별, 형태별, 지운 흔적 반응)
- metrics.json 주요 숫자
- per_gt.csv   정답 점별 최고 conf·검출 여부 (미탐 분석 06_analysis 재료)
- per_image.csv 이미지별 점수·판정

사용
  python src/06_evaluate.py --pred preds.csv --name yolo_ok25 [--yolo work/yolo] [--thr 0.25]
  (--thr 를 주면 val 기준 임계값 대신 그 값으로도 한 번 더 채점)

YOLO 예측 CSV 만들기 (Colab):
  import importlib; ev = importlib.import_module("06_evaluate")
  ev.predict_yolo("runs/.../best.pt", "/content/yolo", "preds.csv", imgsz=...)
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MATCH_PX = 5.0
TARGET_RECALL = 0.995
LISTS = ("val", "val_ok", "val_ctrl", "test", "test_ok", "test_ctrl")


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def auroc(pos, neg):
    """Mann-Whitney U (동점은 0.5)"""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):   # 동점 평균 순위
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def match(gts, preds, thr):
    """conf >= thr 예측과 정답을 탐욕 1:1 매칭 → (정답별 검출 여부, 매칭 안 된 예측 목록)"""
    ps = sorted([p for p in preds if p[2] >= thr], key=lambda p: -p[2])
    hit, fp = [False] * len(gts), []
    for x, y, c in ps:
        best, bd = -1, MATCH_PX
        for k, (gx, gy) in enumerate(gts):
            d = math.hypot(x - gx, y - gy)
            if not hit[k] and d <= bd:
                best, bd = k, d
        if best >= 0:
            hit[best] = True
        else:
            fp.append((x, y, c))
    return hit, fp


def fmt_r(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * p:.2f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if n else "-"


def evaluate(pred_csv, yolo, name, out, extra_thr=None):
    ev = Path(yolo) / "eval"
    images = {r["image"]: r for r in read_csv(ev / "images.csv")}
    gt = defaultdict(list)
    gt_rows = read_csv(ev / "gt.csv")
    gt_by = defaultdict(list)
    for g in gt_rows:
        gt[g["image"]].append((float(g["cx"]), float(g["cy"])))
        gt_by[g["image"]].append(g)

    preds = defaultdict(list)
    unknown = 0
    for p in read_csv(pred_csv):
        if p["image"] not in images:
            unknown += 1   # train 등 채점 대상 밖
            continue
        preds[p["image"]].append((float(p["cx"]), float(p["cy"]), float(p["conf"])))
    lst = lambda sp, kind: [n for n, r in images.items() if r["split"] == sp and r["kind"] == kind]
    ran = {f"{sp}{'' if kind == 'ng' else '_' + kind}": any(n in preds for n in lst(sp, kind))
           for sp in ("val", "test") for kind in ("ng", "ok", "ctrl")}
    assert ran["val"], "val 예측이 없으면 임계값을 정할 수 없음"
    assert ran["test"], "test 예측이 없음"

    # 정답 점별 최고 conf (5px 안 예측 중 최대) → 임계값 결정용
    def best_conf(n):
        out_ = []
        for gx, gy in gt[n]:
            cs = [c for x, y, c in preds[n] if math.hypot(x - gx, y - gy) <= MATCH_PX]
            out_.append(max(cs) if cs else -math.inf)
        return out_
    val_best = sorted((c for n in lst("val", "ng") for c in best_conf(n)), reverse=True)
    k_need = math.ceil(TARGET_RECALL * len(val_best))
    thr = val_best[k_need - 1]
    note = ""
    if thr == -math.inf:
        found = [c for c in val_best if c > -math.inf]
        thr = found[-1] if found else 0.0
        note = f"val 에서 재현율 {100 * TARGET_RECALL}%에 도달 불가 (최대 {100 * len(found) / len(val_best):.2f}%) → 모든 예측 사용"

    thrs = [("val 99.5% 임계값", thr)] + ([("지정 임계값", extra_thr)] if extra_thr is not None else [])
    img_score = {n: max((c for _, _, c in preds[n]), default=-math.inf) for n in images}
    masks = {}

    def erased_hit(n, fps):
        """매칭 안 된 예측이 지운 영역(3px 확장) 위에 있는가"""
        r = images[n]
        kind = r["kind"]
        if kind not in ("ok", "ctrl"):
            return False
        if n not in masks:
            import cv2
            m = cv2.imread(str(ev / "masks" / kind / f"{r['id']}.png"), cv2.IMREAD_GRAYSCALE) > 0
            masks[n] = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        m = masks[n]
        H, W = m.shape
        return any(m[min(H - 1, max(0, int(round(y)))), min(W - 1, max(0, int(round(x))))] for x, y, _ in fps)

    res, md = {"name": name, "match_px": MATCH_PX, "note": note, "unknown_pred_rows": unknown}, []
    md.append(f"# 채점 결과: {name}\n")
    md.append(f"- 예측 파일: `{pred_csv}`  (채점 대상 밖 예측 {unknown}줄 무시)")
    md.append(f"- 돌린 목록: {', '.join(k for k, v in ran.items() if v)}  / 없음: {', '.join(k for k, v in ran.items() if not v) or '-'}")
    md.append(f"- 맞춤 기준: 중심 거리 <= {MATCH_PX:g}px, 정답당 예측 1개")
    if note:
        md.append(f"- **주의**: {note}")
    md.append(f"- 이미지 점수 AUROC (test 불량 vs test 양품): "
              + (f"{auroc([img_score[n] if img_score[n] > -math.inf else -1e9 for n in lst('test', 'ng')], [img_score[n] if img_score[n] > -math.inf else -1e9 for n in lst('test', 'ok')]):.4f}" if ran["test_ok"] else "-"))
    res["auroc_test"] = auroc([max(img_score[n], -1e9) for n in lst("test", "ng")], [max(img_score[n], -1e9) for n in lst("test", "ok")]) if ran["test_ok"] else None

    per_gt, per_img = [], []
    for label, t in thrs:
        R = {"thr": t}
        md.append(f"\n## {label} = {t:.6g}\n")
        # 점 단위
        stat = {}
        for key in ("val", "test", "test_ctrl", "val_ctrl"):
            sp, kind = (key.split("_") + ["ng"])[:2]
            if not ran[key]:
                continue
            tp = fn = fp = 0
            for n in lst(sp, kind):
                hit, fps = match(gt[n], preds[n], t)
                tp += sum(hit)
                fn += len(hit) - sum(hit)
                fp += len(fps)
                if key == "test" and label.startswith("val"):
                    r = images[n]
                    bc = best_conf(n)
                    for k, g in enumerate(gt_by[n]):
                        per_gt.append({**g, "machine": r["machine"], "piece_type": r["piece_type"],
                                       "label_src": r["label_src"], "best_conf": bc[k], "detected": int(hit[k])})
            stat[key] = (tp, fn, fp)
        md.append("| 목록 | 점 재현율 [95% CI] | 정밀도 | F1 | 오탐 점 수 |")
        md.append("|---|---|---|---|---|")
        for key, (tp, fn, fp) in stat.items():
            p = tp / (tp + fp) if tp + fp else float("nan")
            r_ = tp / (tp + fn) if tp + fn else float("nan")
            f1 = 2 * p * r_ / (p + r_) if p + r_ else float("nan")
            md.append(f"| {key} | {fmt_r(tp, tp + fn)} | {100 * p:.2f}% | {100 * f1:.2f}% | {fp} |")
            R[key] = {"tp": tp, "fn": fn, "fp": fp, "recall": r_, "precision": p, "f1": f1}

        # 이미지 단위
        md.append("\n| 이미지 판정 | 결과 |")
        md.append("|---|---|")
        for sp in ("val", "test"):
            ng = lst(sp, "ng")
            k = sum(img_score[n] >= t for n in ng)
            md.append(f"| {sp} 불량 이미지 검출률 | {fmt_r(k, len(ng))} |")
            R[f"{sp}_img_recall"] = k / len(ng)
            if ran[f"{sp}_ok"]:
                ok = lst(sp, "ok")
                k = sum(img_score[n] >= t for n in ok)
                md.append(f"| **{sp} 과검률 (양품 중 검출)** | {fmt_r(k, len(ok))} |")
                R[f"{sp}_fpr"] = k / len(ok)

        # 세부: test 점 재현율
        def recall_by(rows_fn):
            groups = defaultdict(lambda: [0, 0])
            for n in lst("test", "ng"):
                hit, _ = match(gt[n], preds[n], t)
                gs = gt_by[n]
                for k, g in enumerate(gs):
                    v = rows_fn(g, images[n])
                    groups[v][0] += hit[k]
                    groups[v][1] += 1
            return groups
        for title, fn_ in (("장비 미검 점 (hard_box)", lambda g, r: "장비 미검" if g["hard_box"] == "1" else "장비 검출"),
                           ("라벨 출처 (이미지 단위, human·manual = scan_dots와 독립)", lambda g, r: r["label_src"]),
                           ("점 출처 (박스 단위)", lambda g, r: g["box_src"]),
                           ("호기", lambda g, r: r["machine"] + "호기"),
                           ("형태", lambda g, r: {"one": "1개형", "three": "3개형", "product": "실제 제품"}.get(r["piece_type"], r["piece_type"]))):
            g = recall_by(fn_)
            md.append(f"\n**test 점 재현율: {title}**\n")
            md.append("| 구분 | 재현율 [95% CI] |")
            md.append("|---|---|")
            for v in sorted(g):
                md.append(f"| {v} | {fmt_r(*g[v])} |")
            R[f"by_{title.split()[0]}"] = {v: {"k": g[v][0], "n": g[v][1]} for v in g}

        # 호기별 과검률
        if ran["test_ok"]:
            md.append("\n**test 과검률: 호기별**\n")
            md.append("| 호기 | 과검률 [95% CI] |")
            md.append("|---|---|")
            by = defaultdict(lambda: [0, 0])
            for n in lst("test", "ok"):
                by[images[n]["machine"]][0] += img_score[n] >= t
                by[images[n]["machine"]][1] += 1
            for v in sorted(by):
                md.append(f"| {v}호기 | {fmt_r(*by[v])} |")

        # 지운 흔적 반응
        rows_ = []
        for kind, desc in (("ok", "양품: 점을 지운 자리"), ("ctrl", "대조군: 점이 아닌 곳을 지운 자리")):
            if not ran[f"test_{kind}"]:
                continue
            ns = lst("test", kind)
            k = sum(erased_hit(n, match(gt[n], preds[n], t)[1]) for n in ns)
            rows_.append(f"| {desc} | {fmt_r(k, len(ns))} |")
            R[f"erased_resp_{kind}"] = k / len(ns)
        if rows_:
            md.append("\n**지운 흔적 반응 (test, 지운 영역 3px 안 오탐이 있는 이미지 비율)**\n")
            md.append("두 값이 모두 높으면 모델이 인페인팅 흔적에 반응하는 것, 양품만 높으면 점의 잔상에 반응하는 것\n")
            md.append("| 이미지 | 비율 [95% CI] |")
            md.append("|---|---|")
            md += rows_
        res[label] = R

    for n, r in images.items():
        if n in preds or ran[f"{r['split']}{'' if r['kind'] == 'ng' else '_' + r['kind']}"]:
            per_img.append({"image": n, "split": r["split"], "kind": r["kind"], "machine": r["machine"],
                            "score": img_score[n] if img_score[n] > -math.inf else "", "flag": int(img_score[n] >= thr)})

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for fn, rows in (("per_gt.csv", per_gt), ("per_image.csv", per_img)):
        if rows:
            with open(out / fn, "w", newline="", encoding="utf-8") as fp:
                w = csv.DictWriter(fp, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    return "\n".join(md)


def predict_yolo(weights, yolo_dir, out_csv, lists=LISTS, imgsz=640, conf=0.001, batch=16, **kw):
    """Ultralytics 모델로 채점 대상 목록을 예측해 예측 CSV 로 저장 (Colab 용)"""
    from ultralytics import YOLO
    model = YOLO(weights)
    yolo_dir = Path(yolo_dir)
    with open(out_csv, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["image", "cx", "cy", "w", "h", "conf"])
        for key in lists:
            paths = [str(yolo_dir / l.strip()) for l in (yolo_dir / f"{key}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
            for i in range(0, len(paths), 256):
                for r in model.predict(paths[i:i + 256], imgsz=imgsz, conf=conf, batch=batch, verbose=False, stream=True, **kw):
                    for (cx, cy, bw, bh), c in zip(r.boxes.xywh.tolist(), r.boxes.conf.tolist()):
                        w.writerow([Path(r.path).stem, f"{cx:.2f}", f"{cy:.2f}", f"{bw:.2f}", f"{bh:.2f}", f"{c:.5f}"])
    return out_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--yolo", type=Path, default=ROOT / "work" / "yolo")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--thr", type=float, help="추가로 채점할 고정 임계값")
    a = ap.parse_args()
    print(evaluate(a.pred, a.yolo, a.name, a.out or a.pred.parent / f"eval_{a.name}", a.thr))


if __name__ == "__main__":
    main()
