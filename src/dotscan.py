"""트랙 1(Colab 파이프라인, Drive kamp-xray/src/05_make_dataset.py)의 점 탐지기 scan_dots 이식본.

라벨 감사와 가상 양품 품질 게이트에 쓰인 것과 같은 규칙을 로컬에서 재사용하기 위해
원본 함수를 수정 없이 그대로 옮겼다 (원본: track1/05_make_dataset.py).
  (a) 뭉친 점: 블랙햇(5px) >= max(10, 4.5σ), 면적 <= 20px, 가로세로비 <= 2.2
  (b) 1~2픽셀 점: 5x5 중앙값 - 픽셀 >= max(20, 11σ)
  (c) 등방성, (d) 막대 안(주변 - 몸통 <= -15), (e) 제품 가장자리 9px 제외
반환: [(반응값, x, y), ...]
"""
import cv2
import numpy as np


def _blackhat(g, k=5):
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(cv2.GaussianBlur(g, (3, 3), 0), cv2.MORPH_BLACKHAT, ker).astype(np.float32)

def _compact_blobs(resp, region, thr, max_area=20, max_elong=2.2, r_shape=6):
    """국소 최댓값마다 최고점의 50% 이상 연결 영역으로 모양 판정 → 작고 둥근 것만 [(값, (x,y))]"""
    H, W = resp.shape
    loc = (resp == cv2.dilate(resp, np.ones((3, 3), np.uint8))) & (resp >= thr) & region
    ys, xs = np.nonzero(loc)
    out, used = [], np.zeros((H, W), bool)
    for y, x in sorted(zip(ys, xs), key=lambda p: -resp[p[0], p[1]]):
        if used[y, x]:
            continue
        p = float(resp[y, x])
        y1, y2, x1, x2 = max(0, y - r_shape), min(H, y + r_shape + 1), max(0, x - r_shape), min(W, x + r_shape + 1)
        sub = resp[y1:y2, x1:x2]
        yy, xx = np.mgrid[y1:y2, x1:x2]
        n, lab = cv2.connectedComponents(((sub >= 0.5 * p) & (np.hypot(xx - x, yy - y) <= r_shape)).astype(np.uint8))
        comp = lab == lab[y - y1, x - x1]
        used[y1:y2, x1:x2] |= comp
        cy_, cx_ = np.nonzero(comp)
        w, h = cx_.max() - cx_.min() + 1, cy_.max() - cy_.min() + 1
        if comp.sum() <= max_area and max(w, h) / min(w, h) <= max_elong:
            out.append((p, (float(x), float(y))))
    return out

def _isotropic(g, x, y, resp, r=4, frac=0.8):
    """진짜 점은 사방(16방향)이 모두 더 밝음 / 막대 모서리·경계는 한쪽이 어둡게 이어짐"""
    gb = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
    H, W = g.shape
    xi, yi = int(round(x)), int(round(y))
    c = gb[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2].min()
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    px = np.clip(np.round(x + r * np.cos(ang)).astype(int), 0, W - 1)
    py = np.clip(np.round(y + r * np.sin(ang)).astype(int), 0, H - 1)
    return float(np.mean(gb[py, px] - c >= 0.5 * resp)) >= frac

def _product_mask(g):
    bg = np.median(np.concatenate([g[:8].ravel(), g[-8:].ravel()]))
    m = (g < bg - 25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m.astype(bool)
    return lab == (1 + np.argmax(st[1:, cv2.CC_STAT_AREA]))

def _on_bar(med, body, x, y, margin=15.0, r1=5, r2=8):
    """점 주변(반경 5~8px) 밝기가 제품 몸통보다 margin 이상 어두워야 '막대 안'으로 인정.
    진짜 점: 주변-몸통 약 -21~-37 / 막대 사이 틈 끝: 약 -5 / 제품 가장자리: 0 이상"""
    H, W = med.shape
    xi, yi = int(round(x)), int(round(y))
    y1, y2, x1, x2 = max(0, yi - r2), min(H, yi + r2 + 1), max(0, xi - r2), min(W, xi + r2 + 1)
    yy, xx = np.mgrid[y1:y2, x1:x2]
    d = np.hypot(xx - x, yy - y)
    return float(np.median(med[y1:y2, x1:x2][(d >= r1) & (d <= r2)])) - body <= -margin

def _pixel_dots(g, pm, med, body, sigma, k=11.0, min_pd=20.0, r=2, frac=0.8):
    """1~2픽셀 점 (흐림 처리하면 사라지는 아주 작은 점) 전용 탐지.
    흐림 없이 '5x5 중앙값 - 픽셀값' >= max(20, 11σ), 3x3 최솟값, 사방(r=2)이 더 밝고, 막대 안.
    기준: 1·2호기(σ≈1.5) 20 / 3호기(σ≈3) ≈33
    실측: 1·2호기 남은 점 28~37, 원본 점 30~56 / 노이즈·경계 9~18 / 3호기 외톨이 노이즈 픽셀 24~29"""
    H, W = g.shape
    gf = g.astype(np.float32)
    pd_ = med - gf
    t = max(min_pd, k * sigma)
    locmin = gf == cv2.erode(gf, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero((pd_ >= t) & locmin & pm)
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    out = []
    for y, x in zip(ys, xs):
        v = float(pd_[y, x])
        px = np.clip(np.round(x + r * np.cos(ang)).astype(int), 0, W - 1)
        py = np.clip(np.round(y + r * np.sin(ang)).astype(int), 0, H - 1)
        if np.mean(gf[py, px] - gf[y, x] >= 0.5 * v) >= frac and _on_bar(med, body, x, y):
            out.append((v, float(x), float(y)))
    return out

def scan_dots(g, thr=10.0, k_noise=4.5, erode=9):
    """(1) 뭉친 점: 블랙햇 반응 >= max(thr, k_noise x 노이즈 σ) (1·2호기 10, 3호기 ≈13.4)
    (2) 1~2픽셀 점: _pixel_dots. 두 경로 모두 '막대 안' 조건 적용"""
    pm = _product_mask(g)
    body = float(np.median(g[pm])) if pm.any() else float(np.median(g))
    med = cv2.medianBlur(g, 5).astype(np.float32)
    pme = cv2.erode(pm.astype(np.uint8), np.ones((erode, erode), np.uint8)).astype(bool)
    if pme.any():
        resid = (g.astype(np.float32) - med)[pme]
        sigma = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    else:
        sigma = 0.0
    t = max(thr, k_noise * sigma)
    blobs = [(v, x, y) for v, (x, y) in _compact_blobs(_blackhat(g), pme, t)
             if _isotropic(g, x, y, v) and _on_bar(med, body, x, y)]
    # 1~2픽셀 점 추가 (이미 잡힌 점과 3px 이내면 중복으로 보고 제외)
    for v, x, y in _pixel_dots(g, pme, med, body, sigma):
        if all(np.hypot(x - bx, y - by) > 3 for _, bx, by in blobs):
            blobs.append((v, x, y))
    return blobs

