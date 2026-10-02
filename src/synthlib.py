"""X선 곱셈 합성기 부품 (문서 7 4.1절, 문서 8).

합성 영상 = 배경 × T,   T = PSF * 화소평균[ exp(−μ · 두께) ]
- 두께 지도는 계열별 모양 생성기가 만든다 (최댓값 1로 정규화, 4배 세분 격자).
- 화소 안에서 투과율을 평균한 뒤(검출기 적분) 호기별 PSF(가우시안)로 번지게 한다.
- 대비는 **완성된 T의 최솟값 기준 μ·두께 = −ln(min T)** 로 지정한다. 08a 실측과 같은 정의다.
  작은 점은 번짐 때문에 μ가 줄어들므로 이분 탐색으로 목표값을 맞춘다.
- 노이즈는 더하지 않는다 (배경에 이미 있음).

계열 코드: D 점, L 선, B 덩어리, F 파편, C 군집, T 저대비, G 기하 부품(시험 전용)
"""
import math

import cv2
import numpy as np

import dotscan

SS = 4                                  # 세분 배수
PSF_SIGMA = {1: 0.3, 2: 0.3, 3: 0.45}   # 호기별 번짐 σ (px). 08b 조정(train 40%)으로 확정, 문서 8 10절
MIN_BOX = {1: 10, 2: 10, 3: 12}         # 실제 라벨 박스 중앙값과 맞춘 최소 박스 (px)
BOX_PAD = 3
FOOT_REL = 0.02                         # 1 − T 가 이 값 이상이면 이물 자리(마스크)로 본다

# 문서 8 9.3절 확정 범위: 크기(px), 대비(μ·두께 = −ln min T)
SPEC = {
    "D": dict(size=(1.5, 4.0), mu=(0.4, 1.0)),
    "L": dict(size=(15, 80), width=(1.0, 3.0), mu=(0.3, 1.0)),
    "B": dict(size=(6, 20), mu=(0.3, 1.2)),
    "F": dict(size=(4, 15), mu=(0.4, 1.2)),
    "C": dict(size=(8, 20), dot=(1.5, 3.0), n=(3, 10), mu=(0.4, 1.0)),
    "T": dict(size=(6, 20), mu=(0.05, 0.3)),
    "G": dict(size=(8, 20), ring=(2.0, 4.0), mu=(0.5, 1.2)),
}
TRAIN_FAMILIES = ("D", "L", "B", "F", "C", "T")
DIFFICULTY = (("easy", 0.3), ("medium", 0.5), ("hard", 0.2))   # 대비 구간 상/중/하 1/3


# ───────────────────────────── 모양 생성기: (X, Y) 세분 격자 좌표(물체 중심 기준, px) → 두께 0~1
def _rot(X, Y, th):
    c, s = math.cos(th), math.sin(th)
    return c * X + s * Y, -s * X + c * Y


def cap(X, Y, a, b, th=0.0):
    """타원 구면 캡: 가운데 두껍고 가장자리 얇음"""
    x, y = _rot(X, Y, th)
    return np.sqrt(np.clip(1 - (x / a) ** 2 - (y / b) ** 2, 0, None))


def shape_D(X, Y, p):
    return cap(X, Y, p["d"] / 2 * math.sqrt(p["e"]), p["d"] / 2 / math.sqrt(p["e"]), p["th"])


def _bezier(p, n=240):
    t = np.linspace(0, 1, n)[:, None]
    P = [np.array(q, float) for q in p["ctrl"]]
    return ((1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3])


def _dist_polyline(X, Y, pts):
    """격자 점에서 꺾은선까지 최단 거리 (선분 묶음 단위로 벡터화)"""
    P = np.stack([X.ravel(), Y.ravel()], 1).astype(np.float32)
    A, V = pts[:-1].astype(np.float32), (pts[1:] - pts[:-1]).astype(np.float32)
    d = np.full(len(P), np.inf, np.float32)
    for i in range(0, len(A), 16):
        a, v = A[i:i + 16], V[i:i + 16]
        L2 = (v ** 2).sum(1) + 1e-12
        rel = P[:, None, :] - a[None]
        t = np.clip((rel * v[None]).sum(2) / L2[None], 0, 1)
        d = np.minimum(d, np.hypot(rel[..., 0] - t * v[None, :, 0], rel[..., 1] - t * v[None, :, 1]).min(1))
    return d.reshape(X.shape)


def shape_L(X, Y, p):
    d = _dist_polyline(X, Y, _bezier(p, 120))
    return np.sqrt(np.clip(1 - (d / (p["w"] / 2)) ** 2, 0, None))


def _radial_blob(X, Y, p):
    """불규칙 경계 덩어리: 반지름이 각도에 따라 저주파로 흔들림 → 정규화 반경 ρ"""
    x, y = _rot(X, Y, p["th"])
    x = x / math.sqrt(p["e"])
    y = y * math.sqrt(p["e"])
    phi = np.arctan2(y, x)
    r = np.full(X.shape, 1.0)
    for k, (amp, ph) in enumerate(p["harm"], start=2):
        r = r + amp * np.cos(k * phi + ph)
    return np.hypot(x, y) / (p["R"] * r)


def shape_B(X, Y, p):
    return np.sqrt(np.clip(1 - _radial_blob(X, Y, p) ** 2, 0, None))


def _smooth_field(shape, scale, rng):
    """부드러운 무작위 장 (0~1): 가우시안으로 흐린 잡음"""
    f = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), scale)
    f = (f - f.min()) / (f.max() - f.min() + 1e-9)
    return f


def shape_T(X, Y, p):
    dome = np.sqrt(np.clip(1 - _radial_blob(X, Y, p) ** 2, 0, None))
    tex = _smooth_field(X.shape, p["tex_scale"] * SS, np.random.default_rng(p["tex_seed"]))
    return dome * (0.5 + 0.5 * tex)


def _poly_inside(X, Y, verts):
    """세분 격자에서 다각형 내부 (짝홀 규칙)"""
    inside = np.zeros(X.shape, bool)
    n = len(verts)
    for i in range(n):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % n]
        cond = ((y1 > Y) != (y2 > Y)) & (X < (x2 - x1) * (Y - y1) / (y2 - y1 + 1e-12) + x1)
        inside ^= cond
    return inside


def shape_F(X, Y, p):
    """날카로운 다각형 판: 두께는 거의 일정(한쪽으로 약간 기울기)"""
    inside = _poly_inside(X, Y, p["verts"])
    gx, gy = math.cos(p["gdir"]), math.sin(p["gdir"])
    ramp = 1 - p["gamt"] * (0.5 + 0.5 * np.tanh((gx * X + gy * Y) / (p["size"] / 2 + 1e-6)))
    return inside * ramp


def shape_C(X, Y, p):
    t = np.zeros(X.shape)
    for (cx, cy, d) in p["dots"]:
        t = np.maximum(t, cap(X - cx, Y - cy, d / 2, d / 2))
    return t


def shape_G(X, Y, p):
    x, y = _rot(X, Y, p["th"])
    if p["kind"] == "washer":
        r = np.hypot(x, y)
        outer = r <= p["Ro"]
    else:   # 육각 너트: 바깥 육각형 (꼭짓점 반지름 Ro)
        ang = np.arctan2(y, x) % (math.pi / 3) - math.pi / 6
        r_hex = p["Ro"] * math.cos(math.pi / 6) / np.cos(ang)
        outer = np.hypot(x, y) <= r_hex
    hole = np.hypot(x, y) <= p["Ri"]
    return (outer & ~hole).astype(float)


SHAPES = dict(D=shape_D, L=shape_L, B=shape_B, F=shape_F, C=shape_C, T=shape_T, G=shape_G)


# ───────────────────────────── 파라미터 뽑기
def _u(rng, lo, hi):
    return float(rng.uniform(lo, hi))


def sample_mu(rng, fam, difficulty=None, extrap=None):
    lo, hi = SPEC[fam]["mu"]
    if extrap == "mu_low":
        return _u(rng, 0.3 * lo, 0.6 * lo), "extrap"
    if extrap == "mu_high":
        return _u(rng, 1.5 * hi, 2.0 * hi), "extrap"
    if difficulty is None:
        difficulty = rng.choice([d for d, _ in DIFFICULTY], p=[w for _, w in DIFFICULTY])
    k = {"hard": 0, "medium": 1, "easy": 2}[difficulty]
    third = (hi - lo) / 3
    return _u(rng, lo + k * third, lo + (k + 1) * third), difficulty


def sample_shape(rng, fam, scale=1.0, size_range=None):
    """계열 모양 파라미터. scale 은 크기 배수, size_range 를 주면 크기를 그 범위에서 뽑는다 (외삽용)."""
    s = SPEC[fam]
    lo, hi = size_range or s["size"]
    th = _u(rng, 0, math.pi)
    if fam == "D":
        d = _u(rng, lo, hi) * scale
        return dict(d=d, e=_u(rng, 1.0, 1.4), th=th, size=d)
    if fam == "L":
        L = _u(rng, lo, hi) * scale
        w = _u(rng, *s["width"])
        bend = _u(rng, 0, 0.35) * L   # 0 = 곧은 선
        c, sn = math.cos(th), math.sin(th)
        loc = [(-L / 2, 0), (-L / 6, _u(rng, -bend, bend)), (L / 6, _u(rng, -bend, bend)), (L / 2, 0)]
        ctrl = [(c * x - sn * y, sn * x + c * y) for x, y in loc]
        return dict(ctrl=ctrl, w=w, L=L, bend=bend, size=L)
    if fam in ("B", "T"):
        D = _u(rng, lo, hi) * scale
        harm = [(float(rng.uniform(0, 0.12)), float(rng.uniform(0, 2 * math.pi))) for _ in range(4)]
        p = dict(R=D / 2, e=_u(rng, 1.0, 1.6), th=th, harm=harm, size=D)
        if fam == "T":
            p.update(tex_scale=_u(rng, 1.0, 3.0), tex_seed=int(rng.integers(1 << 30)))
        return p
    if fam == "F":
        S = _u(rng, lo, hi) * scale
        n = int(rng.integers(3, 8))
        ang = np.sort(rng.uniform(0, 2 * math.pi, n))
        rad = rng.uniform(0.35, 1.0, n) * S / 2
        verts = [(float(r * math.cos(a)), float(r * math.sin(a))) for r, a in zip(rad, ang)]
        return dict(verts=verts, gdir=th, gamt=_u(rng, 0, 0.4), size=S)
    if fam == "C":
        S = _u(rng, lo, hi) * scale
        n = int(rng.integers(s["n"][0], s["n"][1] + 1))
        dots = []
        for _ in range(n):
            r, a = S / 2 * math.sqrt(rng.uniform(0, 1)), rng.uniform(0, 2 * math.pi)
            dots.append((float(r * math.cos(a)), float(r * math.sin(a)), _u(rng, *s["dot"]) * min(scale, 1.5)))
        return dict(dots=dots, size=S)
    if fam == "G":
        Do = _u(rng, lo, hi) * scale
        ring = min(_u(rng, *s["ring"]), Do / 2 - 1)
        return dict(kind=str(rng.choice(["washer", "nut"])), Ro=Do / 2, Ri=Do / 2 - ring, th=th, size=Do)
    raise ValueError(fam)


def extent(fam, p):
    """두께 지도를 그릴 캔버스 반경 (px)"""
    if fam == "L":
        return int(math.ceil(max(abs(v) for q in p["ctrl"] for v in q) + p["w"] + 4))
    if fam == "C":
        return int(math.ceil(max(max(abs(x), abs(y)) + d for x, y, d in p["dots"]) + 4))
    if fam == "F":
        return int(math.ceil(max(max(abs(x), abs(y)) for x, y in p["verts"]) + 4))
    if fam in ("B", "T"):
        return int(math.ceil(p["R"] * math.sqrt(p["e"]) * 1.5 + 4))
    if fam == "G":
        return int(math.ceil(p["Ro"] + 4))
    return int(math.ceil(p["d"] + 4))


# ───────────────────────────── 렌더링
def thickness(fam, p, fx=0.0, fy=0.0, R=None):
    """세분 격자 두께 지도 (한 번만 계산해 μ 탐색에 재사용)"""
    R = R or extent(fam, p)
    n = 2 * R + 1
    c = (np.arange(n * SS) + 0.5) / SS - (R + 0.5)
    X, Y = np.meshgrid(c - fx, c - fy)
    return SHAPES[fam](X, Y, p)


def t_to_T(t, mu_pre, psf):
    n = t.shape[0] // SS
    T = np.exp(-mu_pre * t).reshape(n, SS, n, SS).mean(axis=(1, 3))
    if psf > 0:
        T = 1 - cv2.GaussianBlur((1 - T).astype(np.float32), (0, 0), psf, borderType=cv2.BORDER_CONSTANT)
    return T.astype(np.float32)


def transmittance(fam, p, mu_pre, fx=0.0, fy=0.0, psf=0.5, R=None):
    """캔버스 (2R+1)² 의 투과율 T (PSF 적용 후). fx, fy = 캔버스 중심 화소 안 소수 위치."""
    return t_to_T(thickness(fam, p, fx, fy, R), mu_pre, psf)


def render_target(fam, p, mu_target, fx=0.0, fy=0.0, psf=0.5):
    """완성된 T의 −ln(min T) 가 mu_target 이 되도록 μ(번짐 전)를 이분 탐색."""
    t = thickness(fam, p, fx, fy)
    if t.max() <= 0:
        return np.ones((t.shape[0] // SS,) * 2, np.float32), 0.0
    lo, hi = 0.0, 50.0
    for _ in range(40):
        mid = (lo + hi) / 2
        m = -math.log(max(float(t_to_T(t, mid, psf).min()), 1e-6))
        lo, hi = (mid, hi) if m < mu_target else (lo, mid)
        if abs(m - mu_target) < 1e-3:
            break
    mu_pre = (lo + hi) / 2
    return t_to_T(t, mu_pre, psf), mu_pre


NOISE_MODEL = "const"     # 08b 조정(train 40%)으로 확정, 문서 8 10절


def apply(bg, T, cx, cy, sigma=0.0, rng=None, noise=None):
    """배경 bg(uint8)의 정수 중심 (cx, cy)에 투과율 캔버스를 곱한다. 새 영상과 이물 마스크 반환.

    곱하면 배경에 있던 노이즈도 T배로 줄어 이물 안쪽이 실제보다 매끈해진다. 줄어든 만큼만 되돌린다.
      const   : 노이즈 σ 일정 가정 → 더할 분산 σ²(1 − T²)
      poisson : 노이즈 분산 ∝ 밝기 가정 → 더할 분산 σ²(T − T²)
    sigma = 배경 영상 노이즈 σ (08a noise_sigma). 0 이면 더하지 않음."""
    noise = NOISE_MODEL if noise is None else noise
    H, W = bg.shape
    R = T.shape[0] // 2
    y0, y1, x0, x1 = cy - R, cy + R + 1, cx - R, cx + R + 1
    ty0, tx0 = max(0, -y0), max(0, -x0)
    ty1, tx1 = T.shape[0] - max(0, y1 - H), T.shape[1] - max(0, x1 - W)
    out = bg.astype(np.float32).copy()
    sl = np.s_[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
    Tc = T[ty0:ty1, tx0:tx1]
    out[sl] *= Tc
    if sigma > 0 and noise in ("const", "poisson"):
        rng = rng or np.random.default_rng()
        var = sigma ** 2 * ((1 - Tc ** 2) if noise == "const" else (Tc - Tc ** 2))
        out[sl] += rng.standard_normal(Tc.shape).astype(np.float32) * np.sqrt(np.clip(var, 0, None))
    mask = np.zeros((H, W), bool)
    mask[sl] = (1 - Tc) >= FOOT_REL
    return np.clip(np.round(out), 0, 255).astype(np.uint8), mask


def yolo_box(mask, machine):
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    x0, x1, y0, y1 = xs.min() - BOX_PAD, xs.max() + 1 + BOX_PAD, ys.min() - BOX_PAD, ys.max() + 1 + BOX_PAD
    m = MIN_BOX[machine]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = max(x1 - x0, m), max(y1 - y0, m)
    x0, x1 = max(cx - w / 2, 0), min(cx + w / 2, W)
    y0, y1 = max(cy - h / 2, 0), min(cy + h / 2, H)
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


# ───────────────────────────── 배경 영역 (위치 축)
def regions(ok, erased=None):
    """제품, 막대, 가장자리, 공기(배경), 원래 점 자리 마스크."""
    pm = dotscan._product_mask(ok)
    med = cv2.medianBlur(ok, 5).astype(np.float32)
    body = float(np.median(ok[pm])) if pm.any() else float(np.median(ok))
    bar = pm & (med <= body - 15)
    bar = cv2.morphologyEx(bar.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    e3 = cv2.erode(pm.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    e12 = cv2.erode(pm.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    edge = e3 & ~e12 & ~bar
    air = ~cv2.dilate(pm.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    air[:12], air[-12:], air[:, :12], air[:, -12:] = False, False, False, False
    reg = dict(product=pm, bar=bar, edge=edge, air=air)
    if erased is not None and erased.any():
        n, lab, st, cen = cv2.connectedComponentsWithStats((erased > 0).astype(np.uint8))
        reg["bar_end_pts"] = [(int(round(x)), int(round(y))) for x, y in cen[1:]]
        near = np.zeros(pm.shape, np.uint8)
        for x, y in reg["bar_end_pts"]:
            cv2.circle(near, (x, y), 12, 1, -1)
        reg["bar_body"] = bar & ~near.astype(bool)
    else:
        reg["bar_end_pts"] = []
        reg["bar_body"] = bar
    return reg
