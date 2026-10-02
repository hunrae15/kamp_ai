"""색상 표시 제거 방법의 정량 검증 (정답을 아는 합성 실험).

실제 표시 아래의 원래 픽셀은 남아 있지 않으므로 직접 비교할 수 없다. 대신
1) 제거가 끝난 영상에서 실제 표시와 겹치지 않는 위치로 표시 모양(마스크)을 옮겨 가짜 표시를 만들고,
2) 같은 방법으로 지운 뒤,
3) 원래 픽셀(정답)과 비교한다.

지표 (방법 × 노이즈 보정 여부)
- rmse       : 채운 픽셀과 정답의 RMSE (작을수록 좋음)
- tex_ratio  : 채운 영역의 평균 |Laplacian| / 정답의 값 (1.0 = 질감 동일, <1 매끈함, >1 거칠음)
- edge_ratio : 02_preprocess.visibility의 edge 지표를 정답 대비 비율로 (1.0 = 흔적 없음)
- corr_diff  : 채운 영역의 이웃 픽셀 고주파 상관 - 정답의 값 (0 = 노이즈 결 동일)

출력: work/reports/removal_validation.csv (+ 표준출력 요약)
사용: python src/02b_validate_removal.py [--work work] [--n 300]
"""
import argparse
import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pre", Path(__file__).with_name("02_preprocess.py"))
pre = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pre)


def abs_lap(a):
    return np.abs(cv2.Laplacian(a.astype(np.float32), cv2.CV_32F))


def make_fake_mask(mask, rng, max_shift=40, tries=300):
    """실제 표시(연결요소)마다 겹치지 않는 위치로 평행이동한 가짜 마스크."""
    h, w = mask.shape
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    avoid = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    fake = np.zeros_like(mask)
    for k in range(1, n):
        ys, xs = np.where(lab == k)
        for _ in range(tries):
            dy, dx = rng.integers(-max_shift, max_shift + 1, 2)
            y2, x2 = ys + dy, xs + dx
            if y2.min() < 2 or x2.min() < 2 or y2.max() >= h - 2 or x2.max() >= w - 2:
                continue
            if avoid[y2, x2].any() or fake[y2, x2].any():
                continue
            fake[y2, x2] = True
            break
    return fake


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "work")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--base", default="directional", help="정답 영상으로 쓸 제거본")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    work = args.work.resolve()

    with open(work / "index.csv", encoding="utf-8-sig") as f:
        index = list(csv.DictReader(f))
    rng = np.random.default_rng(args.seed)
    sample = [index[i] for i in rng.choice(len(index), min(args.n, len(index)), replace=False)]

    rows = []
    for r in sample:
        _, mask, _ = pre.load(work / "images_raw" / f"{r['id']}.bmp")
        truth = np.array(Image.open(work / "images_clean" / args.base / f"{r['id']}.png"))
        fake = make_fake_mask(mask, rng)
        if not fake.any():
            continue
        damaged = truth.copy()
        damaged[fake] = 0
        seed = int(r["md5"][:8], 16) + 1
        t_lap = abs_lap(truth)[fake].mean()
        _, t_edge, _ = pre.visibility(truth, fake)
        t_corr = pre._lag1_corr(pre._highpass(truth), fake)
        for m in pre.METHODS:
            for noise in ("no", "yes"):
                filled = pre.remove_markers(damaged, fake, m, seed, noise=noise == "yes")
                d = filled.astype(np.float32) - truth
                rows.append({
                    "id": r["id"], "machine": r["machine"], "method": m, "noise": noise,
                    "rmse": round(float(np.sqrt((d[fake] ** 2).mean())), 3),
                    "tex_ratio": round(float(abs_lap(filled)[fake].mean() / max(t_lap, 1e-6)), 3),
                    "edge_ratio": round(float(pre.visibility(filled, fake)[1] / max(t_edge, 1e-6)), 3),
                    "corr_diff": round(float(pre._lag1_corr(pre._highpass(filled), fake) - t_corr), 3),
                })

    out = work / "reports" / "removal_validation.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"합성 검증 {len({x['id'] for x in rows})}장 (정답: {args.base} 제거본)")
    print(f"{'machine':7s} {'method':12s} noise |  RMSE | tex_ratio (p5~p95) | edge_ratio | corr_diff")
    for mach in ("all", "1", "2", "3"):
        for m in pre.METHODS:
            for noise in ("no", "yes"):
                sub = [x for x in rows if x["method"] == m and x["noise"] == noise and mach in ("all", x["machine"])]
                tex = [x["tex_ratio"] for x in sub]
                cd = [x["corr_diff"] for x in sub if not np.isnan(x["corr_diff"])]
                print(f"{mach:7s} {m:12s} {noise:5s} | {np.median([x['rmse'] for x in sub]):5.2f} | "
                      f"{np.median(tex):.2f} ({np.percentile(tex, 5):.2f}~{np.percentile(tex, 95):.2f}) | "
                      f"{np.median([x['edge_ratio'] for x in sub]):10.2f} | {np.median(cd):+.2f}")
    print(f"출력: {out}")


if __name__ == "__main__":
    main()
