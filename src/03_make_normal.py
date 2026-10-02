"""표시를 지운 영상(images_clean/directional)을 복제해 이물 점까지 지운 '정상 영상'을 만든다.

- 입력 영상은 읽기만 하고 수정하지 않는다. 결과는 새 폴더 work/images_normal/ 에만 쓴다.
- 대상: official 라벨이 있는 이미지(기본). 라벨이 없는 이미지는 점 위치를 모르므로 제외한다.
  (--include-unlabeled: 색상 표시 사각형 안쪽만으로 점을 찾아 라벨 없는 이미지도 처리. 주최측 답변 전에는 쓰지 않는다)

절차
1) 탐색 영역: 라벨 박스(+2px) ∪ 색상 표시 사각형 안쪽. 표시 사각형은 이물 점을 둘러싸므로
   라벨이 빠진 점(표시만 있는 경우)도 찾을 수 있다.
2) 점 검출: 블랙햇(닫힘 연산 - 원본)으로 '주변보다 튀게 어두운 작은 덩어리'만 남긴다.
   9x9 블랙햇 최댓값으로 점 유무를 판단하고, 모양은 5x5 블랙햇으로 잘라 제품 띠가 섞이지 않게 한 뒤
   1px(+ 실제로 어두운 바깥 1px) 넓혀 옅은 테두리까지 포함.
3) 채움: 02_preprocess의 부품을 재사용 (양옆 4px 2차식 추세 + 크리깅·조건부 시뮬레이션 노이즈 +
   평평한 곳 최빈값 + 밝기 단계 맞춤). 방향은 양쪽 끝 밝기 차이가 작은 쪽(제품 경계를 따라)으로 고른다.
4) 재검사: 점 자리의 블랙햇이 같은 영역의 원래 구조보다 큰지(남은 점) 확인.

출력
- work/images_normal/<id>.png       정상 영상 (8bit 그레이)
- work/normal_masks/<id>.png        지운 점 마스크 (255 = 지운 픽셀)
- work/reports/normal_log.csv       영역별 검출 결과
- work/reports/normal_compare.png   원본 | 표시 제거 | 정상 | 마스크 확대 비교

- work/reports/normal_images.csv    이미지별 결과 (전역 게이트 scan_dots 잔여점, 통과 여부, 대조군)
- (--splits) work/images_ctrl/<id>.png, work/ctrl_masks/<id>.png   val·test 대조군: 점은 두고
  점 모양 마스크를 20~45px 옮긴 제품 위를 같은 방법으로 지운 영상 (모델이 지운 흔적에 반응하는지 확인용)

사용:
  python src/03_make_normal.py                                              # 공식 라벨 500장
  python src/03_make_normal.py --labels final --splits work/splits.csv      # 트랙 1 최종 라벨 2,427장 (현재 기준)
"""
import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
_spec = importlib.util.spec_from_file_location("pre", Path(__file__).with_name("02_preprocess.py"))
pre = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pre)
import dotscan  # noqa: E402  (트랙 1 점 탐지기 scan_dots, 전역 품질 게이트용)

BOX_PAD = 2          # 라벨 박스를 이만큼 넓혀 탐색 (점이 박스 중심에서 최대 3.5px 벗어남)
TOPHAT_SIZE = 9      # 검출용 블랙햇 창 크기. 이보다 작은 어두운 덩어리만 남는다
SHAPE_SIZE = 5       # 모양(마스크)용 블랙햇 창 크기. 폭 5px 이상인 제품 띠는 빠지고 점(2~4px)만 남는다
DOT_MIN_SIGMA = 5.0  # 점으로 인정할 최소 대비 (주변 노이즈 σ 배수). 실측 점은 최소 7.3σ
DOT_MIN_LEVEL = 15   # 점으로 인정할 최소 대비 (밝기 단계). 실측 점은 최소 33
DOT_REL = 0.4        # 모양용 블랙햇에서 가장 어두운 픽셀 대비 이 비율 이상인 이어진 픽셀을 점으로 포함
DOT_MAX_PX = 16      # 점 마스크 상한. 넘으면 비율 기준을 올려 다시 자른다 (실측 점은 2~15px)
HALO_PX = 1          # 점 마스크를 항상 이만큼 넓혀 옅은 테두리까지 지움
HALO_EXTRA_REL = 0.25  # 그 바깥 1px 중 점 깊이의 이 비율(그리고 3σ) 이상 어두운 픽셀도 테두리로 포함
MAX_RUN = 8          # 점 채움에서 2차식을 쓸 최대 구간 길이 (점 4px + 양쪽 테두리 2px)
LOCAL_PX = 15        # 노이즈 σ를 잴 주변 범위
CTRL_MIN_DIST, CTRL_MAX_DIST = 20, 45  # 대조군: 점 모양 마스크를 옮길 거리 (px)
GATE_RISE = 3        # 전역 게이트: 지우기 전보다 블랙햇이 이만큼 커진 scan_dots 검출은 새로 생긴 흔적으로 본다


def blackhat(img, size=TOPHAT_SIZE):
    """닫힘 연산(어두운 작은 구멍 메우기) - 원본 = 주변보다 어두운 작은 덩어리의 깊이."""
    return cv2.morphologyEx(img.astype(np.float32), cv2.MORPH_BLACKHAT, np.ones((size, size), np.uint8))


def label_regions(boxes, w, h):
    return [("label", _clip_box(cx - bw / 2 - BOX_PAD, cy - bh / 2 - BOX_PAD,
                                cx + bw / 2 + BOX_PAD, cy + bh / 2 + BOX_PAD, w, h))
            for cx, cy, bw, bh in boxes]


def marker_regions(mask, line_px=2):
    """색상 표시 중 속이 빈 사각형(12~30px)의 안쪽 영역. 장비 화면 아이콘 등은 제외."""
    h, w = mask.shape
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    regions = []
    for x, y, bw, bh, area in st[1:]:
        if 12 <= bw <= 30 and 12 <= bh <= 30 and area < 0.6 * bw * bh:
            regions.append(("marker", _clip_box(x + line_px, y + line_px,
                                                x + bw - line_px, y + bh - line_px, w, h)))
    return regions


def _clip_box(x0, y0, x1, y1, w, h):
    return int(max(np.floor(x0), 0)), int(max(np.floor(y0), 0)), int(min(np.ceil(x1), w)), int(min(np.ceil(y1), h))


def local_sigma(bh_img, box, exclude):
    """영역 주변 LOCAL_PX 범위의 블랙햇 노이즈 σ (MAD). 다른 점·표시는 제외."""
    x0, y0, x1, y1 = box
    h, w = bh_img.shape
    win = np.zeros((h, w), bool)
    win[max(y0 - LOCAL_PX, 0):y1 + LOCAL_PX, max(x0 - LOCAL_PX, 0):x1 + LOCAL_PX] = True
    vals = bh_img[win & ~exclude]
    return max(pre._robust_std(vals), 0.5)


def find_dot(bh_img, bh_shape, box, sigma):
    """영역 안에서 가장 어두운 덩어리를 찾는다. 반환: (마스크 또는 None, 최대 대비)
    검출은 bh_img(9x9)의 최댓값으로 판단하고, 모양은 bh_shape(5x5)에서 그 위치와 이어진 픽셀로 자른다."""
    x0, y0, x1, y1 = box
    sub = bh_img[y0:y1, x0:x1]
    peak = float(sub.max()) if sub.size else 0.0
    if peak < max(DOT_MIN_SIGMA * sigma, DOT_MIN_LEVEL):
        return None, peak
    shp = bh_shape[y0:y1, x0:x1]
    sy, sx = np.unravel_index(sub.argmax(), sub.shape)
    speak = float(shp.max())
    rel = DOT_REL
    while True:
        cand = (shp >= max(rel * speak, 3 * sigma)).astype(np.uint8)
        _, lab = cv2.connectedComponents(cand, connectivity=8)
        # 검출 위치가 모양 후보에 없으면 그 주변 3x3에서 가장 강한 후보 픽셀을 씨앗으로
        if not lab[sy, sx]:
            ys, xs = np.where(lab > 0)
            near = np.abs(ys - sy) + np.abs(xs - sx)
            if not len(near) or near.min() > 2:
                return None, peak
            sy, sx = ys[near.argmin()], xs[near.argmin()]
        comp = lab == lab[sy, sx]
        if comp.sum() <= DOT_MAX_PX or rel >= 0.9:
            break
        rel += 0.1
    dot = np.zeros(bh_img.shape, bool)
    dot[y0:y1, x0:x1] = comp
    return dot, peak


def add_halo(dot, bh_shape, sigma):
    """점 둘레의 옅은 어두운 테두리까지 마스크에 포함한다.
    항상 HALO_PX만큼 넓히고, 그 바깥 1px은 실제로 어두운 픽셀만 추가한다 (3호기처럼 테두리가 넓은 경우)."""
    k = 2 * HALO_PX + 1
    base = cv2.dilate(dot.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    ring = cv2.dilate(base.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~base
    deep = bh_shape[dot].max()
    return base | (ring & (bh_shape >= max(HALO_EXTRA_REL * deep, 3 * sigma)))


def _endpoint_gap(low, comp, axis, width=2):
    """점 양쪽 바깥 띠(폭 width)의 평균 밝기 차이. axis=1: 왼쪽 vs 오른쪽, axis=0: 위 vs 아래.
    경계를 따라가는 방향은 양쪽 끝 밝기가 비슷하고, 경계를 가로지르는 방향은 차이가 크다."""
    ys, xs = np.where(comp)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = low.shape
    if axis == 1:
        a = low[y0:y1, max(x0 - width, 0):x0]
        b = low[y0:y1, x1:min(x1 + width, w)]
    else:
        a = low[max(y0 - width, 0):y0, x0:x1]
        b = low[y1:min(y1 + width, h), x0:x1]
    if not a.size or not b.size:
        return 0.0
    return abs(float(a.mean()) - float(b.mean()))


def _dot_trend(g, inv, low, max_run=MAX_RUN, k=4):
    """점마다 '양쪽 끝 밝기 차이가 작은 방향'(= 경계를 따라가는 방향)으로 양옆 k px에 2차식을 맞춘 추세.
    02_preprocess._directional_trend와 같은 구조로, 맞춤에 쓴 양옆 관측 픽셀에도 추세값을 기록해
    노이즈 잔차(g - 추세)가 점 안팎에서 같은 기준선을 쓰게 한다."""
    hv, _, _, _ = pre._quad_runs(g, inv, k, max_run)
    vv = pre._quad_runs(g.T, inv.T, k, max_run)[0].T
    use_v = np.zeros(g.shape, bool)
    n, lab = cv2.connectedComponents(inv.astype(np.uint8), connectivity=8)
    for c in range(1, n):
        comp = lab == c
        if _endpoint_gap(low, comp, axis=1) > _endpoint_gap(low, comp, axis=0):
            use_v |= comp   # 왼쪽·오른쪽 밝기 차이가 더 크면(세로 경계) 세로로 잇는다
    use_v = (use_v & np.isfinite(vv)) | (~np.isfinite(hv) & np.isfinite(vv))
    trend = np.full(g.shape, np.nan, np.float32)
    trend[inv] = np.where(use_v, vv, hv)[inv]
    used_h = inv & ~use_v & np.isfinite(hv)
    used_v = inv & use_v
    s_h, c_h = pre._quad_runs(g, used_h, k, max_run)[2:]
    s_v, c_v = (a.T for a in pre._quad_runs(g.T, used_v.T, k, max_run)[2:])
    ssum, cnt = s_h + s_v, c_h + c_v
    obs = (cnt > 0) & ~inv
    trend[obs] = ssum[obs] / cnt[obs]
    return trend


def fill_dots(img, dots, seed):
    """점 마스크를 채운다. 02_preprocess.remove_markers(directional)와 같은 순서
    (추세 → 크리깅 노이즈 → 평평한 곳 → 밝기 단계)이되, 2차식 방향만 '구간이 짧은 방향' 대신
    '양쪽 끝 밝기 차이가 작은 방향'으로 고른다. 점은 가로·세로 길이가 비슷해 짧은 방향이 의미가 없고,
    제품 띠 가장자리에 붙은 점은 가장자리를 따라 이어야 띠가 튀어나와 보이지 않기 때문이다."""
    g = img.astype(np.float32)
    inv = dots | pre._frame_mask(img, dots)
    low = pre._lowpass_excluding(g, inv)
    trend = low.copy()
    trend[inv] = pre.fill_telea(low, inv)[inv]              # 2차식이 안 되는 곳의 대비책
    q = _dot_trend(g, inv, low)
    ok = np.isfinite(q)
    trend[ok] = q[ok]
    resid = np.where(inv, 0, g - trend)
    out = g.copy()
    out[dots] = (trend + pre._conditional_noise(resid, dots, np.random.default_rng(seed), invalid=inv))[dots]
    pre._fill_flat_pixels(out, g, dots, inv)
    return pre._snap_to_levels(out, g[~inv], dots)


def make_normal(img, regions, marker_mask, seed):
    """img(표시 제거본)에서 영역별 점을 찾아 지운 영상, 점 마스크, 영역별 기록을 반환."""
    bh_img = blackhat(img)
    bh_shape = blackhat(img, SHAPE_SIZE)
    exclude = cv2.dilate(marker_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # 1차: 모든 영역의 가장 강한 덩어리를 σ 계산에서 빼기 위해 대략적인 점 위치를 먼저 모은다
    rough = np.zeros_like(exclude)
    for _, (x0, y0, x1, y1) in regions:
        rough[y0:y1, x0:x1] = True
    rough = cv2.dilate(rough.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    dots = np.zeros_like(exclude)
    records = []
    for src, box in regions:
        sigma = local_sigma(bh_img, box, exclude | rough)
        dot, peak = find_dot(bh_img, bh_shape, box, sigma)
        if dot is not None:
            dots |= add_halo(dot, bh_shape, sigma)
        records.append({"source": src, "box": box, "sigma": round(sigma, 2), "peak": round(peak, 1),
                        "found": dot is not None, "dot_px": int(dot.sum()) if dot is not None else 0})
    normal = fill_dots(img, dots, seed) if dots.any() else img.copy()

    # 재검사: 점을 지운 자리의 어두움(블랙햇)을 같은 영역의 원래 구조 수준과 비교한다.
    # 영역 안에는 제품 띠 모서리·표시를 지운 선 등 원래부터 블랙햇이 큰 구조가 있으므로
    # 영역 최댓값이 아니라 '점 자리 값 - 점과 떨어진 곳의 원래 값'으로 판단해야 한다.
    bh_after = blackhat(normal)
    near = cv2.dilate(dots.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    away = ~cv2.dilate(dots.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    for rec in records:
        x0, y0, x1, y1 = rec["box"]
        sl = (slice(y0, y1), slice(x0, x1))
        at_dot = bh_after[sl][near[sl]]
        ctx = bh_img[sl][away[sl]]
        rec["dot_after"] = round(float(at_dot.max()), 1) if at_dot.size else 0.0
        rec["context"] = round(float(ctx.max()), 1) if ctx.size else 0.0
        rec["residual_found"] = rec["dot_after"] >= DOT_MIN_LEVEL and rec["dot_after"] > rec["context"]
    return normal, dots, records


def make_ctrl(img, dots, marker_mask, seed, min_dist=CTRL_MIN_DIST, max_dist=CTRL_MAX_DIST, tries=400):
    """대조군: 점은 그대로 두고, 점 모양 마스크를 점에서 min_dist~max_dist px 떨어진 제품 위로 옮겨
    같은 방법(fill_dots)으로 지운다. 모델이 '지운 흔적'에 반응하면 대조군에서 없던 검출이 생긴다."""
    rng = np.random.default_rng(seed)
    h, w = img.shape
    pm = cv2.erode(dotscan._product_mask(img).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    k = 2 * min_dist + 1
    avoid = cv2.dilate(dots.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) \
        | cv2.dilate(marker_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ctrl = np.zeros_like(dots)
    n, lab = cv2.connectedComponents(dots.astype(np.uint8), connectivity=8)
    for c in range(1, n):
        ys, xs = np.where(lab == c)
        for _ in range(tries):
            dy, dx = rng.integers(-max_dist, max_dist + 1, 2)
            if max(abs(dy), abs(dx)) < min_dist:
                continue
            ny, nx = ys + dy, xs + dx
            if ny.min() < 0 or nx.min() < 0 or ny.max() >= h or nx.max() >= w:
                continue
            if pm[ny, nx].all() and not (avoid[ny, nx].any() or ctrl[ny, nx].any()):
                ctrl[ny, nx] = True
                break
    if not ctrl.any():
        return None, ctrl
    return fill_dots(img, ctrl, seed), ctrl


def compare_figure(samples, out_path, r=16, zoom=7):
    cols = ["raw", "directional", "normal", "dot mask"]
    tile = 2 * r * zoom
    head = 22
    canvas = np.full((head + len(samples) * (tile + 18), len(cols) * (tile + 6), 3), 255, np.uint8)
    for j, c in enumerate(cols):
        cv2.putText(canvas, c, (j * (tile + 6) + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for i, s in enumerate(samples):
        cx, cy = s["center"]
        panels = [pre.crop(s["rgb"], cx, cy, r)]
        panels += [cv2.cvtColor(pre.crop(s[k], cx, cy, r), cv2.COLOR_GRAY2RGB) for k in ("clean", "normal")]
        panels.append(cv2.cvtColor(pre.crop(s["dots"].astype(np.uint8) * 255, cx, cy, r), cv2.COLOR_GRAY2RGB))
        y0 = head + i * (tile + 18)
        for j, p in enumerate(panels):
            canvas[y0:y0 + tile, j * (tile + 6):j * (tile + 6) + tile] = \
                cv2.resize(p, (tile, tile), interpolation=cv2.INTER_NEAREST)
        cv2.putText(canvas, s["id"], (4, y0 + tile + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1, cv2.LINE_AA)
    Image.fromarray(canvas).save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "work")
    ap.add_argument("--src", default="directional", help="복제할 표시 제거본 (images_clean/<src>)")
    ap.add_argument("--include-unlabeled", action="store_true",
                    help="라벨 없는 이미지도 표시 사각형 안쪽으로 점을 찾아 처리")
    ap.add_argument("--labels", default="official", help="라벨 폴더 (work/labels/<labels>)")
    ap.add_argument("--splits", type=Path, default=None,
                    help="분할표(04_merge_track1 출력). 주면 excluded가 아닌 이미지 전부를 처리하고 val·test 대조군도 만든다")
    ap.add_argument("--n-compare", type=int, default=9)
    args = ap.parse_args()
    work = args.work.resolve()
    out_img, out_mask = work / "images_normal", work / "normal_masks"
    out_ctrl, out_ctrl_mask = work / "images_ctrl", work / "ctrl_masks"
    for d in (out_img, out_mask, work / "reports"):
        d.mkdir(parents=True, exist_ok=True)
    if args.splits:
        for d in (out_ctrl, out_ctrl_mask):
            d.mkdir(parents=True, exist_ok=True)
        for d in (out_img, out_mask, out_ctrl, out_ctrl_mask):   # 이전 결과(다른 라벨 기준)가 섞이지 않게 비움
            for p in d.glob("*.png"):
                p.unlink()

    with open(work / "index.csv", encoding="utf-8-sig") as f:
        index = list(csv.DictReader(f))
    split_of = {}
    if args.splits:
        with open(args.splits, encoding="utf-8-sig") as f:
            split_of = {r["id"]: r["split"] for r in csv.DictReader(f) if r["split"] != "excluded"}
        targets = [r for r in index if r["id"] in split_of]
    else:
        targets = [r for r in index if r["n_boxes_official"] or args.include_unlabeled]
    rng = np.random.default_rng(0)
    pick = set(rng.choice([r["id"] for r in targets], min(args.n_compare, len(targets)), replace=False))

    log, samples, img_log = [], [], []
    for r in targets:
        clean = np.array(Image.open(work / "images_clean" / args.src / f"{r['id']}.png"))
        _, marker_mask, rgb = pre.load(work / "images_raw" / f"{r['id']}.bmp")
        h, w = clean.shape
        boxes = pre.read_labels(work / "labels" / args.labels / f"{r['id']}.txt", w, h)
        regions = label_regions(boxes, w, h) + marker_regions(marker_mask)
        seed = int(r["md5"][:8], 16) + 2  # 표시 제거와 다른 고정 시드
        normal, dots, records = make_normal(clean, regions, marker_mask, seed)
        assert (normal[~dots] == clean[~dots]).all(), "점 마스크 밖 픽셀이 바뀜"
        Image.fromarray(normal).save(out_img / f"{r['id']}.png")
        Image.fromarray(dots.astype(np.uint8) * 255).save(out_mask / f"{r['id']}.png")

        # 전역 품질 게이트: 트랙 1의 scan_dots로 이미지 전체를 다시 검사한다.
        # 막대 끝 어두운 영역의 모서리처럼 지우기 전부터 있던 구조도 기준(10)을 넘는 경우가 많으므로
        # (지운 표시 선 3px 안, 지우기 전과 블랙햇 동일) '지운 자리 1px 안' 또는 '지우기 전보다 3 이상 어두워진 곳'만 남은 점으로 본다.
        hits = dotscan.scan_dots(normal)
        near = cv2.dilate(dots.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        bh_c, bh_n = dotscan._blackhat(clean), dotscan._blackhat(normal)
        left = [(v, x, y) for v, x, y in hits
                if near[int(y), int(x)] or bh_n[int(y), int(x)] - bh_c[int(y), int(x)] >= GATE_RISE]
        split = split_of.get(r["id"], "")
        irec = {"id": r["id"], "machine": r["machine"], "split": split, "n_labels": len(boxes),
                "n_found": sum(rec["found"] for rec in records if rec["source"] == "label"),
                "residual_regions": sum(rec["residual_found"] for rec in records),
                "scan_hits": len(hits), "gate_dots": len(left),
                "gate_max": round(max((v for v, _, _ in left), default=0.0), 1),
                "accepted": int(not left), "ctrl_px": 0}
        if split in ("val", "test"):
            ctrl_img, ctrl = make_ctrl(clean, dots, marker_mask, seed + 1)
            if ctrl_img is not None:
                assert (ctrl_img[~ctrl] == clean[~ctrl]).all()
                Image.fromarray(ctrl_img).save(out_ctrl / f"{r['id']}.png")
                Image.fromarray(ctrl.astype(np.uint8) * 255).save(out_ctrl_mask / f"{r['id']}.png")
                irec["ctrl_px"] = int(ctrl.sum())
        img_log.append(irec)

        # 라벨 박스와 겹치지 않는 표시 영역에서 찾은 점 = 라벨이 빠진 점
        lab_boxes = [rec["box"] for rec in records if rec["source"] == "label"]
        for k, rec in enumerate(records):
            x0, y0, x1, y1 = rec["box"]
            covered = any(x0 < bx1 and bx0 < x1 and y0 < by1 and by0 < y1 for bx0, by0, bx1, by1 in lab_boxes)
            log.append({"id": r["id"], "machine": r["machine"], "region": k, "source": rec["source"],
                        "x0": x0, "y0": y0, "x1": x1, "y1": y1, "sigma": rec["sigma"], "peak": rec["peak"],
                        "found": int(rec["found"]), "dot_px": rec["dot_px"],
                        "unlabeled_dot": int(rec["source"] == "marker" and rec["found"] and not covered),
                        "dot_after": rec["dot_after"], "context": rec["context"],
                        "residual_found": int(rec["residual_found"]), "masked_px_image": int(dots.sum())})
        if r["id"] in pick and dots.any():
            ys, xs = np.where(dots)
            k = int(np.argmin(xs + ys * w))
            samples.append({"id": r["id"], "rgb": rgb, "clean": clean, "normal": normal, "dots": dots,
                            "center": (boxes[0][0], boxes[0][1]) if boxes else (xs[k], ys[k])})

    with open(work / "reports" / "normal_log.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(log[0]))
        wr.writeheader()
        wr.writerows(log)
    with open(work / "reports" / "normal_images.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(img_log[0]))
        wr.writeheader()
        wr.writerows(img_log)
    samples.sort(key=lambda s: s["id"])
    compare_figure(samples, work / "reports" / "normal_compare.png")

    lab = [x for x in log if x["source"] == "label"]
    mk = [x for x in log if x["source"] == "marker"]
    found = [x for x in log if x["found"]]
    print(f"정상 영상 {len(targets)}장 생성 -> {out_img}")
    print(f"라벨 영역 {len(lab)}개 중 점 검출 {sum(x['found'] for x in lab)}개, "
          f"표시 영역 {len(mk)}개 중 점 검출 {sum(x['found'] for x in mk)}개")
    print(f"라벨이 빠진 점(표시 영역에서만 검출) {sum(x['unlabeled_dot'] for x in log)}개")
    dp = [x["dot_px"] for x in log if x["found"]]
    print(f"점 마스크(넓히기 전) 픽셀: 중앙값 {np.median(dp):.0f}, 95% {np.percentile(dp, 95):.0f}, 최대 {max(dp)}")
    if found:
        print(f"점 대비: 최소 {min(x['peak'] for x in found):.0f} 단계, "
              f"{min(x['peak'] / x['sigma'] for x in found):.1f}σ / 점 픽셀 중앙값 "
              f"{np.median([x['dot_px'] for x in found]):.0f}")
    fl = [x for x in log if x["found"]]
    print(f"점 자리 블랙햇: 지우기 전 중앙값 {np.median([x['peak'] for x in fl]):.0f} -> 후 "
          f"{np.median([x['dot_after'] for x in fl]):.0f} (영역 원래 구조 중앙값 {np.median([x['context'] for x in fl]):.0f})")
    print(f"재검사에서 점이 남은 것으로 판정된 영역 {sum(x['residual_found'] for x in log)}개 "
          f"(점 자리 >= {DOT_MIN_LEVEL} 이고 영역 원래 구조보다 어두움)")
    miss = [x for x in lab if not x["found"]]
    for x in miss[:10]:
        print(f"  [점 미검출] {x['id']} 영역 {x['region']} 대비 {x['peak']} ({x['peak'] / x['sigma']:.1f}σ)")
    rej = [x for x in img_log if not x["accepted"]]
    print(f"전역 게이트(scan_dots): 검출이 있던 영상 {sum(x['scan_hits'] > 0 for x in img_log)}장 중 "
          f"지운 자리·새 흔적으로 판정 {len(rej)}장 → 통과 {len(img_log) - len(rej)}/{len(img_log)}장")
    for x in rej[:15]:
        print(f"  [게이트 제외] {x['id']} {x['split']} 남은 점 {x['gate_dots']}개 (최대 반응 {x['gate_max']})")
    if args.splits:
        for sp in ("train", "val", "test"):
            sub = [x for x in img_log if x["split"] == sp]
            print(f"  {sp:5s} {len(sub)}장 중 통과 {sum(x['accepted'] for x in sub)}장, "
                  f"대조군 {sum(x['ctrl_px'] > 0 for x in sub)}장")


if __name__ == "__main__":
    main()
