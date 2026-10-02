"""합성기 검증 ③ (YOLO 기준): 학습 모델이 합성 점을 실제 점과 같은 비율로 잡는가.

B2 는 train 으로 학습했으므로 val 에서 본다.
- 실제: val 불량 영상의 실제 점 → 모델 conf
- 합성: val 가상 양품(_ok)의 원래 점 자리(지운 영역 중심)에, train 실제 점에 맞춘 D 파라미터(08b fit.csv, 같은 호기)를
        무작위로 뽑아 합성 → 모델 conf   (val 점의 모양은 쓰지 않는다: 누수 규칙)
- 비교: 운영 임계값(06_evaluate 의 val 99.5% 임계값)에서 탐지율 차이 ±2%p, conf 분포 KS (참고)
실제 선 이물(215738_0)은 제외한다.

사용: python src/08c_validate_synth_yolo.py --weights runs/baseline_ok25/weights/best.pt --thr 0.73269
"""
import argparse
import csv
import json
import math
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import dotscan  # noqa: E402
import synthlib as sl  # noqa: E402

LINE_ID = "m2_002_20200915_215738_0"


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def best_conf(res, pts, r=5.0):
    xy = res.boxes.xywh[:, :2].numpy() if len(res.boxes) else np.zeros((0, 2))
    cf = res.boxes.conf.numpy() if len(res.boxes) else np.zeros(0)
    out = []
    for x, y in pts:
        d = np.hypot(xy[:, 0] - x, xy[:, 1] - y) if len(xy) else np.zeros(0)
        out.append(float(cf[d <= r].max()) if (d <= r).any() else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs/baseline_ok25/weights/best.pt"))
    ap.add_argument("--thr", type=float, default=0.73269, help="06_evaluate 가 정한 val 99.5% 임계값")
    ap.add_argument("--yolo", default=str(ROOT / "data/yolo"))
    ap.add_argument("--meta", default=str(ROOT / "data/meta"))
    ap.add_argument("--fit", default=str(ROOT / "runs/validate_synth/fit.csv"))
    ap.add_argument("--out", default=str(ROOT / "runs/validate_synth"))
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    yolo, out = Path(a.yolo), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    fits = {}
    for r in csv.DictReader(open(a.fit, encoding="utf-8")):
        fits.setdefault(int(r["machine"]), []).append(r)
    gt = {}
    for r in csv.DictReader(open(yolo / "eval/gt.csv", encoding="utf-8-sig")):
        gt.setdefault(r["image"], []).append((float(r["cx"]), float(r["cy"])))
    imgs = [r for r in csv.DictReader(open(yolo / "eval/images.csv", encoding="utf-8-sig"))
            if r["split"] == "val" and r["kind"] == "ng" and r["id"] != LINE_ID]

    real_c, syn_c, b0_real, b0_syn = [], [], 0, 0
    n_real = n_syn = 0
    tmp = out / "_tmp_val_synth"
    tmp.mkdir(exist_ok=True)
    for r in imgs:
        iid, mach = r["id"], int(r["machine"])
        g_path = yolo / "images/val" / f"{iid}.png"
        ok_path = yolo / "images/val" / f"{iid}_ok.png"
        m = cv2.imread(str(Path(a.meta) / "normal_masks" / f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
        if not ok_path.exists() or m is None:
            continue
        ok = cv2.imread(str(ok_path), cv2.IMREAD_GRAYSCALE)
        _, _, _, cen = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8))
        rng = np.random.default_rng(zlib.crc32(iid.encode()))
        sig = float(np.median(np.abs(ok.astype(np.float32) - cv2.medianBlur(ok, 5))) * 1.4826)
        syn, pts = ok.copy(), []
        for cx, cy in cen[1:]:
            f = fits[mach][rng.integers(len(fits[mach]))]
            q = [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), float(f["d"]), float(f["e"]), rng.uniform(0, math.pi), float(f["mu_pre"])]
            T = sl.transmittance("D", dict(d=q[2], e=q[3], th=q[4], size=q[2]), q[5], q[0], q[1], sl.PSF_SIGMA[mach], R=5)
            x, y = int(round(cx)), int(round(cy))
            syn, _ = sl.apply(syn, T, x, y, sigma=sig, rng=rng)
            pts.append((x + q[0], y + q[1]))
        sp = tmp / f"{iid}_syn.png"
        cv2.imwrite(str(sp), syn)
        res_r, res_s = model.predict([str(g_path), str(sp)], imgsz=a.imgsz, conf=0.001, verbose=False)
        real_c += best_conf(res_r, gt[iid])
        syn_c += best_conf(res_s, pts)
        g = cv2.imread(str(g_path), cv2.IMREAD_GRAYSCALE)
        from importlib import import_module  # noqa
        b0_real += sum(1 for c in gt[iid] if any(math.hypot(c[0] - x, c[1] - y) <= 5 for _, x, y in dotscan.scan_dots(g)))
        b0_syn += sum(1 for c in pts if any(math.hypot(c[0] - x, c[1] - y) <= 5 for _, x, y in dotscan.scan_dots(syn)))
        n_real += len(gt[iid])
        n_syn += len(pts)
    for p in tmp.glob("*.png"):
        p.unlink()
    tmp.rmdir()

    real_c, syn_c = np.array(real_c), np.array(syn_c)
    kr, ks_ = int((real_c >= a.thr).sum()), int((syn_c >= a.thr).sum())
    res = dict(weights=a.weights, thr=a.thr, n_real=n_real, n_syn=n_syn,
               yolo_real=kr / n_real, yolo_syn=ks_ / n_syn, yolo_diff=ks_ / n_syn - kr / n_real,
               conf_ks=float(ks_2samp(real_c, syn_c).statistic),
               conf_median_real=float(np.median(real_c)), conf_median_syn=float(np.median(syn_c)),
               b0_real=b0_real / n_real, b0_syn=b0_syn / n_syn)
    ok_ = abs(res["yolo_diff"]) <= 0.02
    res["passed"] = ok_
    (out / "result_yolo.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    lr, hr = wilson(kr, n_real)
    ls, hs = wilson(ks_, n_syn)
    L = ["", "## ③ YOLO 기준 (val, 합성 파라미터는 train 분포에서 뽑음)", "",
         f"- 모델: `{a.weights}`, 임계값 {a.thr}",
         "", "| 구분 | 실제 점 (val 불량) | 합성 점 (val 양품의 원래 자리) | 차이 | 기준 | 통과 |", "|---|---|---|---|---|---|",
         f"| YOLO 탐지율 | {kr}/{n_real} = {100 * res['yolo_real']:.2f}% [{100 * lr:.1f}, {100 * hr:.1f}] | {ks_}/{n_syn} = {100 * res['yolo_syn']:.2f}% [{100 * ls:.1f}, {100 * hs:.1f}] | {100 * res['yolo_diff']:+.2f}%p | ±2%p | {'✓' if ok_ else '✗'} |",
         f"| B0 탐지율 (참고) | {100 * res['b0_real']:.2f}% | {100 * res['b0_syn']:.2f}% | {100 * (res['b0_syn'] - res['b0_real']):+.2f}%p | | |",
         f"| YOLO conf 중앙값 (참고) | {res['conf_median_real']:.3f} | {res['conf_median_syn']:.3f} | KS {res['conf_ks']:.3f} | | |",
         "", "⑤ YOLO 기준: μ=0 합성은 원본과 같은 영상이므로(08b ⑤, 변경 0장) 모델 반응 차이도 0이다.", ""]
    with open(out / "report.md", "a", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
