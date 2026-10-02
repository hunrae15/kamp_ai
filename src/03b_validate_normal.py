"""이물 점 제거의 정량 검증 (정답을 아는 합성 실험).

실제 점 아래의 원래 픽셀은 알 수 없으므로
1) 03_make_normal로 만든 정상 영상에서 실제 점 모양·깊이(= 표시 제거본 - 정상본)를 떼어,
2) 같은 영상의 점·표시와 떨어진 위치에 심고(정답 = 심기 전 픽셀),
3) 라벨 박스처럼 약간 어긋난 탐색 영역을 주어 검출·제거한 뒤 정답과 비교한다.

비교 방법
- dotfill    : 03_make_normal.fill_dots (양쪽 끝 밝기 차이가 작은 방향 2차식 + 크리깅 노이즈) — 현재 사용
- directional: 02_preprocess.remove_markers(directional) (구간이 짧은 방향 2차식)
- telea      : 02_preprocess.remove_markers(telea)

지표
- found      : 점을 검출했는가
- recall     : 심은 점의 진한 픽셀(깊이 >= 15) 중 마스크에 들어간 비율
- rmse       : 심은 자리(점 + 1px)의 정답 대비 오차
- dark_excess: 심은 자리의 블랙햇 최댓값 - 정답의 값 (0이면 점 흔적 없음, 양수면 어두운 흔적이 남음)
- tex_ratio  : 채운 자리의 평균 |Laplacian| / 정답의 값 (1.0 = 질감 동일)

출력: work/reports/normal_validation.csv (+ 표준출력 요약)
사용: python src/03b_validate_normal.py [--n 300]
"""
import argparse
import csv
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mn", Path(__file__).with_name("03_make_normal.py"))
mn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mn)
pre = mn.pre

METHODS = {
    "dotfill": lambda img, m, seed: mn.fill_dots(img, m, seed),
    "directional": lambda img, m, seed: pre.remove_markers(img, m, "directional", seed),
    "telea": lambda img, m, seed: pre.remove_markers(img, m, "telea", seed),
}


def abs_lap(a):
    return np.abs(cv2.Laplacian(a.astype(np.float32), cv2.CV_32F))


def pick_dot(clean, normal, dots):
    """정상 영상 생성 때 지운 점 하나의 깊이 지도(양수 = 더 어두움)와 원래 위치(y0, x0)."""
    n, lab = cv2.connectedComponents(dots.astype(np.uint8), connectivity=8)
    if n < 2:
        return None, None
    comp = lab == 1
    ys, xs = np.where(comp)
    y0, x0 = ys.min(), xs.min()
    depth = np.zeros((ys.max() - y0 + 1, xs.max() - x0 + 1), np.float32)
    depth[ys - y0, xs - x0] = np.maximum(normal[ys, xs].astype(np.float32) - clean[ys, xs], 0)
    return depth, (y0, x0)


def _noise_level(hp, y, x, r=7):
    return pre._robust_std(hp[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1])


def place(depth, origin, truth, avoid, rng, tries=400):
    """실제 점과 비슷한 조건의 위치: 원래 점에서 10~35px 떨어진 같은 제품 위,
    주변 노이즈 세기가 원래 점 주변의 0.6~1.6배 (노이즈 없는 평평한 배경에 심으면 너무 쉬운 문제가 된다)."""
    h, w = avoid.shape
    dh, dw = depth.shape
    hp = pre._highpass(truth)
    ref = _noise_level(hp, *origin)
    if ref < 0.5:
        return None
    for _ in range(tries):
        dy, dx = rng.integers(-35, 36, 2)
        if max(abs(dy), abs(dx)) < 10:
            continue
        y, x = origin[0] + dy, origin[1] + dx
        if y < 8 or x < 8 or y + dh + 8 > h or x + dw + 8 > w:
            continue
        if avoid[y - 6:y + dh + 6, x - 6:x + dw + 6].any():
            continue
        if 0.6 * ref <= _noise_level(hp, y, x) <= 1.6 * ref:
            return y, x
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "work")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    work = args.work.resolve()

    with open(work / "index.csv", encoding="utf-8-sig") as f:
        index = [r for r in csv.DictReader(f) if (work / "images_normal" / f"{r['id']}.png").exists()]
    rng = np.random.default_rng(args.seed)
    sample = [index[i] for i in rng.choice(len(index), min(args.n, len(index)), replace=False)]

    rows = []
    for r in sample:
        clean = np.array(Image.open(work / "images_clean" / "directional" / f"{r['id']}.png"))
        truth = np.array(Image.open(work / "images_normal" / f"{r['id']}.png"))
        dots = np.array(Image.open(work / "normal_masks" / f"{r['id']}.png")) > 0
        _, marker_mask, _ = pre.load(work / "images_raw" / f"{r['id']}.bmp")
        depth, origin = pick_dot(clean, truth, dots)
        if depth is None or depth.max() < mn.DOT_MIN_LEVEL:
            continue
        avoid = cv2.dilate((dots | marker_mask).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        pos = place(depth, origin, truth, avoid, rng)
        if pos is None:
            continue
        y, x = pos
        dh, dw = depth.shape
        foot = np.zeros(truth.shape, bool)
        foot[y:y + dh, x:x + dw] = depth > 0
        foot = cv2.dilate(foot.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        core = np.zeros(truth.shape, bool)
        core[y:y + dh, x:x + dw] = depth >= mn.DOT_MIN_LEVEL
        damaged = truth.astype(np.float32)
        damaged[y:y + dh, x:x + dw] -= depth
        damaged = np.clip(np.rint(damaged), 0, 255).astype(np.uint8)

        # 라벨 박스처럼: 점 중심에서 최대 ±3px 어긋난 10x10 박스
        cy, cx = y + dh / 2 + rng.uniform(-3, 3), x + dw / 2 + rng.uniform(-3, 3)
        h, w = truth.shape
        box = mn._clip_box(cx - 5 - mn.BOX_PAD, cy - 5 - mn.BOX_PAD, cx + 5 + mn.BOX_PAD, cy + 5 + mn.BOX_PAD, w, h)

        seed = int(r["md5"][:8], 16) + 3
        # 검출·마스크는 모든 방법이 같은 것을 쓴다 (채움 방법만 비교)
        bh_img, bh_shape = mn.blackhat(damaged), mn.blackhat(damaged, mn.SHAPE_SIZE)
        excl = cv2.dilate(marker_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) | avoid
        sigma = mn.local_sigma(bh_img, box, excl)
        dot, peak = mn.find_dot(bh_img, bh_shape, box, sigma)
        found = dot is not None
        mask = mn.add_halo(dot, bh_shape, sigma) if found else np.zeros_like(foot)
        recall = float((mask & core).sum() / max(core.sum(), 1))
        bh_truth = mn.blackhat(truth)[foot].max()
        t_lap = abs_lap(truth)[mask].mean() if found else np.nan
        for m, fn in METHODS.items():
            out = fn(damaged, mask, seed) if found else damaged
            d = out.astype(np.float32) - truth
            rows.append({
                "id": r["id"], "machine": r["machine"], "method": m, "found": int(found),
                "recall": round(recall, 3), "depth_max": round(float(depth.max()), 1),
                "rmse": round(float(np.sqrt((d[foot] ** 2).mean())), 3),
                "dark_excess": round(float(mn.blackhat(out)[foot].max() - bh_truth), 2),
                "tex_ratio": round(float(abs_lap(out)[mask].mean() / max(t_lap, 1e-6)), 3) if found else np.nan,
            })
        rows.append({"id": r["id"], "machine": r["machine"], "method": "(지우기 전)", "found": int(found),
                     "recall": round(recall, 3), "depth_max": round(float(depth.max()), 1),
                     "rmse": round(float(np.sqrt(((damaged.astype(np.float32) - truth)[foot] ** 2).mean())), 3),
                     "dark_excess": round(float(mn.blackhat(damaged)[foot].max() - bh_truth), 2), "tex_ratio": np.nan})

    out = work / "reports" / "normal_validation.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ids = {x["id"] for x in rows}
    base = [x for x in rows if x["method"] == "dotfill"]
    print(f"합성 검증 {len(ids)}장 (실제 점 모양을 점 없는 위치에 심어 지움)")
    print(f"검출 {sum(x['found'] for x in base)}/{len(base)}, 진한 픽셀 포함률 중앙값 "
          f"{np.median([x['recall'] for x in base]):.2f} (최소 {min(x['recall'] for x in base):.2f})")
    print(f"{'machine':7s} {'method':12s} |  RMSE | dark_excess (중앙값 / 95%) | tex_ratio")
    for mach in ("all", "1", "2", "3"):
        for m in ["(지우기 전)"] + list(METHODS):
            sub = [x for x in rows if x["method"] == m and mach in ("all", x["machine"])]
            if not sub:
                continue
            de = [x["dark_excess"] for x in sub]
            tx = [x["tex_ratio"] for x in sub if not np.isnan(x["tex_ratio"])]
            print(f"{mach:7s} {m:12s} | {np.median([x['rmse'] for x in sub]):5.2f} | "
                  f"{np.median(de):6.1f} / {np.percentile(de, 95):5.1f}          | "
                  f"{np.median(tx) if tx else float('nan'):.2f}")
    print(f"출력: {out}")


if __name__ == "__main__":
    main()
