"""원본 BMP에 박힌 장비 색상 표시(사각형)를 제거한다.

원본 BMP는 팔레트 이미지로, 영상 픽셀은 R=G=B인 순수 회색이고 장비 표시는 5가지 원색
(빨강·파랑·노랑·자홍·초록)이다. 따라서 'R=G=B가 아닌 픽셀'이 곧 표시 마스크이며 임계값이 필요 없다.
표시 픽셀의 원래 회색값은 원본에 남아 있지 않으므로 주변 픽셀로 채운다.

방법
- directional: 선에 수직 방향으로 양옆 4px에 2차식을 맞춰 밝기 추세를 이음 (기본, 권장)
- telea   : OpenCV Telea 인페인팅 (radius 3)
- normfill: 마스크 밖 픽셀만 사용한 5x5 정규화 평균으로 채움 (채워질 때까지 반복)
공통 절차: 표시를 제외한 평활로 저주파(밝기 추세)를 추정해 위 방법으로 채운 뒤, 고주파 잔차(노이즈)는
분리형 AR(1) 공분산을 이미지별로 추정해 크리깅 + 조건부 시뮬레이션으로 채운다 (--no-noise: 크리깅 예측만).
1·2호기 노이즈는 이웃 픽셀 상관이 0.6~0.7로 커서, 백색잡음이나 다른 위치의 노이즈를 붙이면
두께 2px 선 경계에서 결이 끊겨 점선 흔적이 보이기 때문이다.

출력
- work/images_clean/<method>/<id>.png  (8bit 그레이, 무손실)
- work/reports/preprocess_log.csv       이미지별 표시 픽셀 수·연결요소 수·라벨 결함부 침범 여부
- work/reports/marker_removal_compare.png  제거 전후 확대 비교

사용: python src/02_preprocess.py [--work work] [--methods directional telea normfill]
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CORE_RADIUS = 2  # 라벨 중심에서 이 반경(px) 안은 이물 점 영역으로 간주


def load(path):
    """(회색 영상, 표시 마스크, RGB 원본)을 반환."""
    rgb = np.array(Image.open(path).convert("RGB"))
    mask = ~((rgb[..., 0] == rgb[..., 1]) & (rgb[..., 1] == rgb[..., 2]))
    gray = rgb[..., 0].copy()
    gray[mask] = 0
    return gray, mask, rgb


def fill_telea(img, mask):
    u8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return cv2.inpaint(u8, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA).astype(np.float32)


def fill_normfill(img, mask):
    out = img.astype(np.float32).copy()
    todo = mask.copy()
    while todo.any():
        valid = (~todo).astype(np.float32)
        num = cv2.boxFilter(out * valid, -1, (5, 5), normalize=False)
        den = cv2.boxFilter(valid, -1, (5, 5), normalize=False)
        ok = todo & (den > 0)
        out[ok] = num[ok] / den[ok]
        todo &= ~ok
    return out


def _runs_interp(g, mask):
    """행 방향으로 마스크 구간(run)마다 양 끝 바로 바깥 픽셀을 선형 보간한 값과 구간 길이."""
    h, w = mask.shape
    val = np.full((h, w), np.nan, np.float32)
    length = np.full((h, w), np.inf, np.float32)
    for y in np.where(mask.any(1))[0]:
        d = np.diff(np.r_[0, mask[y].astype(np.int8), 0])
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1):
            if a == 0 or b == w - 1:
                continue  # 영상 가장자리에 닿은 구간은 한쪽 끝이 없음
            n = b - a + 1
            t = np.arange(1, n + 1, dtype=np.float32) / (n + 1)
            val[y, a:b + 1] = g[y, a - 1] * (1 - t) + g[y, b + 1] * t
            length[y, a:b + 1] = n
    return val, length


def fill_directional(img, mask, max_run=6):
    """표시는 두께 2px의 가로·세로 직선이므로, 선에 수직인 방향(마스크 구간이 짧은 방향)으로
    양옆 픽셀을 선형 보간한다. 선을 가로지르는 제품 경계가 흐려지지 않는다.
    사각형 모서리처럼 양방향 모두 구간이 긴 픽셀만 Telea로 채운다."""
    g = img.astype(np.float32)
    hv, hl = _runs_interp(g, mask)
    vv, vl = _runs_interp(g.T, mask.T)
    vv, vl = vv.T, vl.T
    val = np.where(vl < hl, vv, hv)
    ok = mask & (np.minimum(hl, vl) <= max_run) & np.isfinite(val)
    out = fill_telea(g, mask)
    out[ok] = val[ok]
    return out


def _quad_runs(g, mask, k, max_run):
    """행 방향 마스크 구간마다 양옆 k px(표시 제외)에 2차식을 최소제곱으로 맞춘다.
    반환: 구간 픽셀의 추세값·구간 길이, 그리고 맞춤에 쓴 관측 픽셀의 추세값(합, 개수)."""
    h, w = mask.shape
    val = np.full((h, w), np.nan, np.float32)
    length = np.full((h, w), np.inf, np.float32)
    obs_sum = np.zeros((h, w), np.float32)
    obs_cnt = np.zeros((h, w), np.float32)
    for y in np.where(mask.any(1))[0]:
        row, mrow = g[y], mask[y]
        d = np.diff(np.r_[0, mrow.astype(np.int8), 0])
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1):
            n = b - a + 1
            if n > max_run:
                continue
            left = [x for x in range(a - 1, max(a - 1 - k, -1), -1)]
            right = [x for x in range(b + 1, min(b + 1 + k, w))]
            left = left[:next((i for i, x in enumerate(left) if mrow[x]), len(left))]
            right = right[:next((i for i, x in enumerate(right) if mrow[x]), len(right))]
            if len(left) < 2 or len(right) < 2:
                continue
            xs = np.array(left + right, np.float32)
            deg = 2 if min(len(left), len(right)) >= 3 else 1
            coef = np.polyfit(xs - a, row[xs.astype(int)], deg)
            val[y, a:b + 1] = np.polyval(coef, np.arange(n, dtype=np.float32))
            length[y, a:b + 1] = n
            xi = xs.astype(int)
            obs_sum[y, xi] += np.polyval(coef, xs - a)
            obs_cnt[y, xi] += 1
    return val, length, obs_sum, obs_cnt


def _directional_trend(g, mask, k=4, max_run=6):
    """표시 선에 수직인 방향(구간이 짧은 방향)으로 양옆 k px에 2차식을 맞춰 선 아래 밝기 추세를 추정.
    표시는 주로 제품의 어두운 띠 경계 위에 있어 선으로 갈수록 어두워지는 V자 골이 있는데,
    양옆 1px 선형 보간은 골 바닥보다 밝게 채워 옅은 밝은 선이 남는다. 2차식은 이 휘어짐을 잇는다.
    반환: 추세 맵(표시·맞춤 관측 픽셀에서 정의, 나머지 NaN)"""
    hv, hl, hs, hc = _quad_runs(g, mask, k, max_run)
    vv, vl, vs, vc = (a.T for a in _quad_runs(g.T, mask.T, k, max_run))
    use_v = vl < hl
    trend = np.full(g.shape, np.nan, np.float32)
    trend[mask] = np.where(use_v, vv, hv)[mask]
    # 관측 픽셀: 실제로 채택된 방향의 맞춤값만 평균
    used_h = mask & ~use_v & np.isfinite(hv)
    used_v = mask & use_v & np.isfinite(vv)
    s_h, c_h = _quad_runs(g, used_h, k, max_run)[2:]
    s_v, c_v = (a.T for a in _quad_runs(g.T, used_v.T, k, max_run)[2:])
    ssum, cnt = s_h + s_v, c_h + c_v
    obs = (cnt > 0) & ~mask
    trend[obs] = ssum[obs] / cnt[obs]
    return trend


METHODS = {"directional": fill_directional, "telea": fill_telea, "normfill": fill_normfill}
LOWPASS_SIGMA = 1.5


def _lowpass_excluding(g, mask, sigma=LOWPASS_SIGMA):
    """마스크 픽셀을 제외한 정규화 가우시안 평활. 마스크 위치 값은 주변에서만 추정된다."""
    w = (~mask).astype(np.float32)
    num = cv2.GaussianBlur(g * w, (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), g)


def _robust_std(x):
    # 제품 경계 같은 구조에 덜 민감하도록 MAD 기반 표준편차 사용
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if x.size else 0.0


def _ring(mask, lo, hi):
    """마스크 바깥으로 거리 lo~hi(px) 떨어진 픽셀."""
    d = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_C, 3)
    return (d >= lo) & (d <= hi)


def _noise_params(resid, valid):
    """잔차의 가로·세로 이웃 상관(ρx, ρy). 노이즈를 분리형 AR(1) 공분산
    C(dy, dx) = σ²·ρy^|dy|·ρx^|dx| 로 모델링한다 (실측 대각 상관 ≈ ρx·ρy로 잘 맞음)."""
    rho = []
    for a, b, m in ((resid[:, :-1], resid[:, 1:], valid[:, :-1] & valid[:, 1:]),
                    (resid[:-1], resid[1:], valid[:-1] & valid[1:])):
        c = np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 50 else 0.0
        rho.append(float(np.clip(np.nan_to_num(c), 0.0, 0.95)))
    return rho[0], rho[1]


def _cov(py, px, qy, qx, sigma, rx, ry):
    return sigma ** 2 * ry ** np.abs(py[:, None] - qy[None, :]) * rx ** np.abs(px[:, None] - qx[None, :])


def _conditional_noise(resid, mask, rng, invalid=None, ring_px=2, outlier_k=4.0):
    """표시(연결요소)마다 크리깅 + 조건부 시뮬레이션으로 잔차(노이즈)를 채운다.
    채운 값 = 주변 관측으로부터의 크리깅 예측 + (무조건 표본 - 그 표본의 크리깅 예측).
    결과는 주변 실제 노이즈와 경계에서 자연스럽게 이어지면서 같은 세기·상관 구조를 가진다.
    관측은 표시 바깥 ring_px 이내만 사용해 이물 점(표시에서 3px 이상 떨어짐)이 섞이지 않게 한다.
    invalid: 관측으로 쓰지 않을 픽셀(표시 + 장비 화면 테두리)."""
    h, w = mask.shape
    out = np.zeros((h, w), np.float32)
    invalid = mask if invalid is None else invalid
    valid = ~cv2.dilate(invalid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    rx, ry = _noise_params(resid, valid)
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    for k in range(1, n):
        comp = lab == k
        obs = _ring(comp, 1, ring_px) & ~invalid
        if obs.sum() < 3:
            continue
        my, mx = np.where(comp)
        oy, ox = np.where(obs)
        sigma = max(_robust_std(resid[obs]), 1e-3)
        ho = np.clip(resid[oy, ox], -outlier_k * sigma, outlier_k * sigma)
        coo = _cov(oy, ox, oy, ox, sigma, rx, ry) + np.eye(len(oy)) * 1e-4 * sigma ** 2
        cmo = _cov(my, mx, oy, ox, sigma, rx, ry)
        wts = np.linalg.solve(coo, cmo.T).T  # 크리깅 가중치
        ay, ax = np.r_[my, oy], np.r_[mx, ox]
        call = _cov(ay, ax, ay, ax, sigma, rx, ry) + np.eye(len(ay)) * 1e-4 * sigma ** 2
        z = np.linalg.cholesky(call) @ rng.standard_normal(len(ay))
        zm, zo = z[:len(my)], z[len(my):]
        out[my, mx] = wts @ ho + (zm - wts @ zo)
    return out


def _frame_mask(g, mask, depth=3):
    """장비 화면 테두리: 영상 가장자리 depth px 이내에서 한 줄 전체가 단일 값인 행/열.
    영상이 아니므로 채움 추정에 쓰지 않는다 (값은 그대로 둠)."""
    frame = np.zeros_like(mask)
    h, w = mask.shape
    lines = [(lambda d: (d, slice(None))), (lambda d: (h - 1 - d, slice(None))),
             (lambda d: (slice(None), d)), (lambda d: (slice(None), w - 1 - d))]
    for line in lines:
        for d in range(depth):
            idx = line(d)
            vals = g[idx][~mask[idx]]
            if len(vals) < 0.5 * g[idx].size or np.ptp(vals) != 0:
                break
            frame[idx] = True
    return frame & ~mask


def remove_markers(gray, mask, method="directional", seed=0, noise=True):
    """표시 제거: (1) 밝기 추세 추정 — directional은 선 수직 방향 2차식, 그 외는 표시 제외 평활 후
    방법별 채움 → (2) 추세를 뺀 잔차(노이즈)를 크리깅 + 조건부 시뮬레이션으로 채움 →
    (3) 노이즈 없는 평평한 곳은 이웃 최빈값으로 → (4) 원본에 있는 밝기 단계로 맞춤.
    표시 밖 픽셀은 원본 그대로. 장비 화면 테두리는 추정에서 제외."""
    if not mask.any():
        return gray.copy()
    g = gray.astype(np.float32)
    inv = mask | _frame_mask(gray, mask)
    low = _lowpass_excluding(g, inv)
    trend = low.copy()
    trend[inv] = METHODS[method](low, inv)[inv]
    if method == "directional":
        q = _directional_trend(g, inv)
        ok = np.isfinite(q)
        trend[ok] = q[ok]  # 2차식이 정의된 곳(대부분)은 대체, 모서리 등은 평활+Telea 유지
    resid = np.where(inv, 0, g - trend)
    rng = np.random.default_rng(seed) if noise else _ZeroRng()  # noise=False: 크리깅 예측만
    out = g.copy()
    out[mask] = (trend + _conditional_noise(resid, mask, rng, invalid=inv))[mask]
    _fill_flat_pixels(out, g, mask, inv)
    return _snap_to_levels(out, g[~inv], mask)


FLAT_RANGE = 2  # 이웃 값 범위(최대-최소)가 이하이면 노이즈 없는 평평한 곳(포화 배경, 화면 아이콘 주변 등)


def _fill_flat_pixels(out, g, mask, inv, r=2):
    """노이즈가 없는 평평한 곳에서는 ±1 차이도 흔적이 되므로, 이웃(5x5)의 유효 픽셀 값 범위가
    FLAT_RANGE 이하인 표시 픽셀은 그 이웃의 최빈값으로 채운다 (동률이면 현재 채운 값에 가까운 쪽)."""
    for y, x in zip(*np.where(mask)):
        sl = (slice(max(y - r, 0), y + r + 1), slice(max(x - r, 0), x + r + 1))
        vals = g[sl][~inv[sl]]
        if vals.size == 0 or np.ptp(vals) > FLAT_RANGE:
            continue
        v, c = np.unique(vals, return_counts=True)
        top = v[c == c.max()]
        out[y, x] = top[np.argmin(np.abs(top - out[y, x]))]


def _snap_to_levels(out, observed, mask):
    """채운 값을 원본 이미지에 실제로 존재하는 밝기 단계 중 가장 가까운 값으로 맞춘다
    (포화 부근 등 일부 단계만 쓰이는 구간에서 '원본에 없는 값'이 단서가 되지 않도록)."""
    levels = np.unique(observed).astype(np.float32)
    v = np.clip(out[mask], levels[0], levels[-1])
    i = np.clip(np.searchsorted(levels, v), 1, len(levels) - 1)
    lo, hi = levels[i - 1], levels[i]
    res = out.copy()
    res[mask] = np.where(v - lo <= hi - v, lo, hi)
    return np.clip(np.rint(res), 0, 255).astype(np.uint8)


class _ZeroRng:
    """조건부 평균만 원할 때 쓰는 가짜 난수 생성기 (표본 = 0)."""
    def standard_normal(self, n):
        return np.zeros(n)


def _highpass(img):
    img = img.astype(np.float32)
    return img - cv2.GaussianBlur(img, (0, 0), 1.5)


def _lag1_corr(hp, m):
    """마스크 m 안에서 가로·세로 이웃 픽셀 간 고주파 상관의 평균 (노이즈 결 비교용)."""
    cs = []
    for a, b, mm in ((hp[:, :-1], hp[:, 1:], m[:, :-1] & m[:, 1:]), (hp[:-1], hp[1:], m[:-1] & m[1:])):
        if mm.sum() > 10:
            cs.append(np.corrcoef(a[mm], b[mm])[0, 1])
    return float(np.mean(cs)) if cs else np.nan


def visibility(clean, mask):
    """제거 흔적 지표 (1.0/0에 가까울수록 주변과 구분 불가).
    noise: 채운 영역/주변(1~4px) 고주파 노이즈(MAD) 비
    edge : 채운 영역/바깥 평행 띠(3~4px) 평균 |고주파| 비 — 선 모양 흔적이 남으면 커진다
    corr : 채운 영역 이웃 상관 - 주변 이웃 상관 (노이즈 결 차이, 0이 이상적)"""
    hp = _highpass(clean)
    ring = _ring(mask, 1, 4)
    if _robust_std(hp[ring]) < 0.5:  # 노이즈 없는 평평한 배경: 비율 지표가 의미 없음
        return np.nan, np.nan, np.nan
    noise = _robust_std(hp[mask]) / max(_robust_std(hp[ring]), 1e-6)
    edge = float(np.abs(hp[mask]).mean() / max(np.abs(hp[_ring(mask, 3, 4)]).mean(), 1e-6))
    corr = _lag1_corr(hp, mask) - _lag1_corr(hp, ring)
    return round(noise, 3), round(edge, 3), round(corr, 3)


def read_labels(path, w, h):
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text().splitlines():
        if line.strip():
            _, x, y, bw, bh = map(float, line.split())
            boxes.append((x * w, y * h, bw * w, bh * h))
    return boxes


def crop(img, cx, cy, r):
    h, w = img.shape[:2]
    pad = [(r, r), (r, r)] + ([(0, 0)] if img.ndim == 3 else [])
    p = np.pad(img, pad, mode="edge")
    cx, cy = int(round(cx)) + r, int(round(cy)) + r
    return p[cy - r:cy + r, cx - r:cx + r]


def compare_figure(samples, out_path, methods, r=24, zoom=6):
    """행: 샘플, 열: 원본(RGB) | 마스크 | 방법별 결과. 라벨 박스는 녹색 얇은 선으로 표시."""
    cols = ["raw", "mask"] + methods
    tile = 2 * r * zoom
    head = 22
    canvas = np.full((head + len(samples) * (tile + 18), len(cols) * (tile + 6), 3), 255, np.uint8)
    for j, c in enumerate(cols):
        cv2.putText(canvas, c, (j * (tile + 6) + 4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for i, s in enumerate(samples):
        cx, cy, bw, bh = s["box"]
        panels = [crop(s["rgb"], cx, cy, r),
                  cv2.cvtColor((crop(s["mask"].astype(np.uint8), cx, cy, r) * 255), cv2.COLOR_GRAY2RGB)]
        panels += [cv2.cvtColor(crop(s["clean"][m], cx, cy, r), cv2.COLOR_GRAY2RGB) for m in methods]
        y0 = head + i * (tile + 18)
        for j, p in enumerate(panels):
            big = cv2.resize(p, (tile, tile), interpolation=cv2.INTER_NEAREST)
            if j != 1 and bw > 0:  # 라벨 박스(TXT)를 녹색 1px 선으로 표시
                x0b, y0b = int((r - bw / 2) * zoom), int((r - bh / 2) * zoom)
                x1b, y1b = int((r + bw / 2) * zoom), int((r + bh / 2) * zoom)
                cv2.rectangle(big, (x0b, y0b), (x1b, y1b), (0, 200, 0), 1)
            x0 = j * (tile + 6)
            canvas[y0:y0 + tile, x0:x0 + tile] = big
        cv2.putText(canvas, s["id"], (4, y0 + tile + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1, cv2.LINE_AA)
    Image.fromarray(canvas).save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "work")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--n-compare", type=int, default=6)
    ap.add_argument("--compare-ids", nargs="*", default=["m2_002_20200629_163711_8"],
                    help="비교 그림에 반드시 포함할 이미지 id")
    ap.add_argument("--no-noise", action="store_true", help="채운 영역 노이즈 보정 생략")
    args = ap.parse_args()
    work = args.work.resolve()

    with open(work / "index.csv", encoding="utf-8-sig") as f:
        index = list(csv.DictReader(f))
    for m in args.methods:
        (work / "images_clean" / m).mkdir(parents=True, exist_ok=True)
    (work / "reports").mkdir(parents=True, exist_ok=True)

    # 비교 그림용 샘플: 호기별로 라벨 있는 이미지를 고르게
    rng = np.random.default_rng(0)
    pick = set()
    per_machine = max(1, args.n_compare // 3)
    for mach in ("1", "2", "3"):
        cands = [r["id"] for r in index if r["machine"] == mach and r["n_boxes_official"]]
        pick.update(rng.choice(cands, size=min(per_machine, len(cands)), replace=False).tolist())
    pick.update(args.compare_ids)

    log, samples = [], []
    for r in index:
        gray, mask, rgb = load(work / "images_raw" / f"{r['id']}.bmp")
        seed = int(r["md5"][:8], 16)  # 이미지별 고정 시드로 재현성 확보
        clean = {m: remove_markers(gray, mask, m, seed, noise=not args.no_noise) for m in args.methods}
        for m, img in clean.items():
            Image.fromarray(img).save(work / "images_clean" / m / f"{r['id']}.png")

        n_comp = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1
        h, w = mask.shape
        boxes = read_labels(work / "labels" / "official" / f"{r['id']}.txt", w, h)
        # 라벨 중심(이물 점) 근처가 표시에 덮였는지: 덮였다면 채움값이 점을 훼손할 수 있음
        dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3) if mask.any() else None
        core_hits, min_dist = 0, ""
        if boxes and dist is not None:
            ds = [float(dist[min(int(cy), h - 1), min(int(cx), w - 1)]) for cx, cy, _, _ in boxes]
            core_hits = sum(d <= CORE_RADIUS for d in ds)
            min_dist = round(min(ds), 2)
        tex = {}
        if mask.any():
            for m, img in clean.items():
                tex[f"noise_ratio_{m}"], tex[f"edge_ratio_{m}"], tex[f"corr_diff_{m}"] = visibility(img, mask)
        log.append({"id": r["id"], "machine": r["machine"], "marker_px": int(mask.sum()), **tex,
                    "marker_components": n_comp, "n_boxes_official": len(boxes),
                    "min_center_to_marker_px": min_dist, "boxes_core_touched": core_hits})
        if r["id"] in pick:
            if boxes:
                box = boxes[0]
            else:  # 라벨 없는 이미지는 첫 표시의 중심을 보여주고 박스는 그리지 않음
                ys, xs = np.where(mask)
                box = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, 0, 0)
            samples.append({"id": r["id"], "rgb": rgb, "mask": mask, "clean": clean, "box": box})

    with open(work / "reports" / "preprocess_log.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(log[0]))
        wr.writeheader()
        wr.writerows(log)
    samples.sort(key=lambda s: s["id"])
    compare_figure(samples, work / "reports" / "marker_removal_compare.png", args.methods)

    labeled = [x for x in log if x["n_boxes_official"]]
    dists = np.array([x["min_center_to_marker_px"] for x in labeled if x["min_center_to_marker_px"] != ""])
    print(f"처리 {len(log)}장, 방법 {args.methods}")
    print(f"표시가 있는 이미지 {sum(x['marker_px'] > 0 for x in log)}장, 이미지당 표시 픽셀 중앙값 "
          f"{int(np.median([x['marker_px'] for x in log]))}")
    print(f"라벨 이미지 {len(labeled)}장: 라벨 중심~가장 가까운 표시 픽셀 거리 최소 {dists.min():.1f}px, "
          f"중앙값 {np.median(dists):.1f}px")
    for m in args.methods:
        nr = [x[f"noise_ratio_{m}"] for x in log if not np.isnan(x.get(f"noise_ratio_{m}", np.nan))]
        er = [x[f"edge_ratio_{m}"] for x in log if not np.isnan(x.get(f"edge_ratio_{m}", np.nan))]
        cd = [x[f"corr_diff_{m}"] for x in log if f"corr_diff_{m}" in x and not np.isnan(x[f"corr_diff_{m}"])]
        print(f"[{m}] 노이즈 비 {np.median(nr):.2f}, 흔적(edge) 비 {np.median(er):.2f} (상위5% {np.percentile(er, 95):.2f}), "
              f"노이즈 결 차이 {np.median(cd):+.2f}  (비는 1.0, 차이는 0에 가까울수록 구분 불가)")
    print(f"이물 점 영역(중심 {CORE_RADIUS}px 이내)이 표시에 덮인 박스 {sum(x['boxes_core_touched'] for x in labeled)}개")


if __name__ == "__main__":
    main()
