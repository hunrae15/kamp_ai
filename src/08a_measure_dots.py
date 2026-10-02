"""합성기 제작 전 실측: train 실제 점의 크기·대비·번짐(PSF)·투과율 + 합성 검증 기준 자료(실제 A vs B 자연 편차).

핵심 아이디어: train 불량 영상(<id>.png)과 같은 영상에서 점만 지운 가상 양품(<id>_ok.png)이 있다.
  투과율 T = 불량 / 양품  (X선은 곱셈으로 약해지므로 점 자리의 T < 1, 점 밖은 약 1)
  깊이   d = 양품 - 불량  (밝기 단계)
train만 쓴다(문서 7 7절 누수 규칙). val·test·실제 선 이물(215738_0)은 읽지 않는다.

출력: runs/measure_dots/
  dots.csv          점별 측정값
  images.csv        이미지별 노이즈 σ, B0 반응
  baseline.json     검증 기준 자료 (A vs B 자연 편차, B0 탐지율·양품 반응률)
  summary.md        요약 표
  profiles.png      호기별 평균 투과율 단면 (A/B 겹침)
  patches.png       점 패치 예시

사용: python src/08a_measure_dots.py [--yolo data/yolo] [--splits 20] [--no-cnn]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import ks_2samp, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import dotscan  # noqa: E402

PATCH = 7            # 측정 창 반경 (15x15)
R_BINS = np.arange(0, 7.01, 0.5)  # 단면 반경 구간
MATCH_PX = 5.0       # 06_evaluate 와 같은 맞춤 기준
SEED = 0


def gauss2d(xy, a, x0, y0, sx, sy):
    x, y = xy
    return a * np.exp(-((x - x0) ** 2 / (2 * sx ** 2) + (y - y0) ** 2 / (2 * sy ** 2)))


def noise_sigma(g):
    """dotscan.scan_dots 와 같은 방식의 노이즈 σ (제품 안쪽, 5x5 중앙값 잔차 MAD)."""
    pm = dotscan._product_mask(g)
    pme = cv2.erode(pm.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    if not pme.any():
        return float("nan")
    r = (g.astype(np.float32) - cv2.medianBlur(g, 5).astype(np.float32))[pme]
    return 1.4826 * float(np.median(np.abs(r - np.median(r))))


def read_boxes(lbl, w, h):
    out = []
    if lbl.exists():
        for line in lbl.read_text(encoding="utf-8").split("\n"):
            p = line.split()
            if len(p) == 5:
                out.append((float(p[1]) * w, float(p[2]) * h, float(p[3]) * w, float(p[4]) * h))
    return out


def measure_dot(g, ok, bh5, box):
    """박스 안 가장 깊은 곳을 중심으로 15x15 창에서 측정. 창이 영상 밖으로 나가면 None."""
    H, W = g.shape
    cx, cy, bw, bh = box
    x0, x1 = int(max(cx - bw / 2 - 2, 0)), int(min(cx + bw / 2 + 2, W))
    y0, y1 = int(max(cy - bh / 2 - 2, 0)), int(min(cy + bh / 2 + 2, H))
    d_full = ok.astype(np.float32) - g.astype(np.float32)
    sub = cv2.GaussianBlur(d_full, (3, 3), 0)[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    py, px = np.unravel_index(sub.argmax(), sub.shape)
    px, py = px + x0, py + y0
    if not (PATCH <= px < W - PATCH and PATCH <= py < H - PATCH):
        return None
    sl = np.s_[py - PATCH:py + PATCH + 1, px - PATCH:px + PATCH + 1]
    d = d_full[sl]
    okp = np.maximum(ok[sl].astype(np.float32), 1.0)
    T = g[sl].astype(np.float32) / okp
    yy, xx = np.mgrid[-PATCH:PATCH + 1, -PATCH:PATCH + 1].astype(np.float32)

    # 2D 가우시안 맞춤 → 번짐(PSF) 폭과 길쭉함
    try:
        p, _ = curve_fit(gauss2d, (xx.ravel(), yy.ravel()), d.ravel(),
                         p0=(max(d.max(), 1), 0, 0, 1.2, 1.2),
                         bounds=([0, -3, -3, 0.3, 0.3], [255, 3, 3, 6, 6]), maxfev=4000)
        a, fx, fy, sx, sy = p
        resid = d - gauss2d((xx, yy), *p)
        fit_r2 = 1 - float(np.var(resid)) / max(float(np.var(d)), 1e-6)
    except RuntimeError:
        return None

    # 반값 면적 (깊이가 최대의 50% 이상인 연결 영역)
    dm = cv2.GaussianBlur(d, (3, 3), 0)
    half = (dm >= 0.5 * dm[PATCH, PATCH]).astype(np.uint8)
    _, lab = cv2.connectedComponents(half, connectivity=8)
    half_area = int((lab == lab[PATCH, PATCH]).sum()) if lab[PATCH, PATCH] else 0

    # 투과율 반경 단면 (맞춤 중심 기준)
    r = np.hypot(xx - fx, yy - fy)
    prof = [float(T[(r >= lo) & (r < lo + 0.5)].mean()) if ((r >= lo) & (r < lo + 0.5)).any() else np.nan
            for lo in R_BINS[:-1]]
    ring = (r >= 5) & (r <= 7)
    bg = float(np.median(ok[sl][ring]))
    t_min = float(np.min(T[PATCH - 1:PATCH + 2, PATCH - 1:PATCH + 2]))  # 흐리지 않은 중심 3x3 최솟값
    return dict(
        x=px, y=py, depth=float(d[PATCH, PATCH]), fit_amp=float(a), bg=bg,
        t_min=t_min, mu_t=float(-np.log(max(t_min, 1e-3))),
        sigma_x=float(sx), sigma_y=float(sy), sigma=float(np.sqrt(sx * sy)),
        elong=float(max(sx, sy) / min(sx, sy)), fwhm=float(2.3548 * np.sqrt(sx * sy)),
        half_area=half_area, eq_diam=float(2 * np.sqrt(half_area / np.pi)), fit_r2=fit_r2,
        blackhat5=float(bh5[py - 2:py + 3, px - 2:px + 3].max()),
        box_w=bw, box_h=bh,
        prof=prof, patch=(g[sl].astype(np.float32) - bg),
    )


def b0_match(dets, gts):
    """그리디 1:1, 5px. 반환: 맞춘 정답 수"""
    used, hit = set(), 0
    for gx, gy in gts:
        best, bj = MATCH_PX + 1e-6, None
        for j, (_, x, y) in enumerate(dets):
            if j not in used and np.hypot(x - gx, y - gy) <= best:
                best, bj = np.hypot(x - gx, y - gy), j
        if bj is not None:
            used.add(bj)
            hit += 1
    return hit


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def cnn_auroc(xa, xb, seed=0, folds=5, epochs=25):
    """작은 CNN으로 두 묶음 패치를 구분 → 교차검증 AUROC. 실제 A vs 실제 B 는 0.5 근처여야 정상."""
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = np.concatenate([xa, xb]).astype(np.float32)
    X = (X - X.mean(axis=(1, 2), keepdims=True)) / (X.std(axis=(1, 2), keepdims=True) + 1e-3)
    y = np.r_[np.zeros(len(xa)), np.ones(len(xb))].astype(np.float32)
    idx = rng.permutation(len(X))
    scores = np.zeros(len(X), np.float32)
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                            nn.MaxPool2d(2), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
                            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1))
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        Xt, yt = torch.from_numpy(X[tr, None]), torch.from_numpy(y[tr])
        for _ in range(epochs):
            perm = torch.randperm(len(tr))
            for i in range(0, len(tr), 128):
                b = perm[i:i + 128]
                xb_ = Xt[b]
                if torch.rand(1) < 0.5:
                    xb_ = xb_.flip(3)
                loss = nn.functional.binary_cross_entropy_with_logits(net(xb_).squeeze(1), yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            scores[te] = net(torch.from_numpy(X[te, None])).squeeze(1).numpy()
    return float(roc_auc_score(y, scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default=str(ROOT / "data/yolo"))
    ap.add_argument("--meta", default=str(ROOT / "data/meta"))
    ap.add_argument("--out", default=str(ROOT / "runs/measure_dots"))
    ap.add_argument("--splits", type=int, default=20, help="A/B 무작위 분할 반복 수")
    ap.add_argument("--no-cnn", action="store_true")
    a = ap.parse_args()
    yolo, out = Path(a.yolo), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = {}
    with open(Path(a.meta) / "splits.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            meta[r["id"]] = r
    ids = [i for i, r in meta.items() if r["split"] == "train"]
    assert "m2_002_20200915_215738_0" not in ids  # 실제 선 이물은 val. 여기서 쓰면 안 된다

    dots, imgs = [], []
    for n, iid in enumerate(sorted(ids)):
        ip = yolo / "images/train" / f"{iid}.png"
        okp = yolo / "images/train" / f"{iid}_ok.png"
        g = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        H, W = g.shape
        boxes = read_boxes(yolo / "labels/train" / f"{iid}.txt", W, H)
        dets = dotscan.scan_dots(g)
        hit = b0_match(dets, [(b[0], b[1]) for b in boxes])
        rec = dict(id=iid, machine=int(meta[iid]["machine"]), w=W, h=H, sigma=noise_sigma(g),
                   n_gt=len(boxes), b0_hit=hit, has_ok=int(okp.exists()), ok_det=-1, ok_det_on_mask=-1)
        if okp.exists():
            ok = cv2.imread(str(okp), cv2.IMREAD_GRAYSCALE)
            od = dotscan.scan_dots(ok)
            m = cv2.imread(str(Path(a.meta) / "normal_masks" / f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
            near = cv2.dilate((m > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) if m is not None else None
            rec["ok_det"] = int(len(od) > 0)
            rec["ok_det_on_mask"] = int(near is not None and any(near[int(round(y)), int(round(x))] for _, x, y in od))
            bh5 = dotscan._blackhat(g)
            for k, b in enumerate(boxes):
                md = measure_dot(g, ok, bh5, b)
                if md is None:
                    continue
                md.update(id=iid, box=k, machine=rec["machine"], piece=meta[iid]["piece_type"],
                          label_src=meta[iid]["label_src"])
                dots.append(md)
        imgs.append(rec)
        if (n + 1) % 300 == 0:
            print(f"  {n + 1}/{len(ids)}")

    # ── 저장
    cols = ["id", "box", "machine", "piece", "label_src", "x", "y", "bg", "depth", "fit_amp", "t_min", "mu_t",
            "sigma_x", "sigma_y", "sigma", "elong", "fwhm", "half_area", "eq_diam", "fit_r2", "blackhat5", "box_w", "box_h"]
    with open(out / "dots.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols + [f"T_r{r:.1f}" for r in R_BINS[:-1]])
        for d in dots:
            w.writerow([round(d[c], 4) if isinstance(d[c], float) else d[c] for c in cols] + [round(v, 4) for v in d["prof"]])
    with open(out / "images.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(imgs[0]))
        w.writeheader()
        w.writerows(imgs)

    good = [d for d in dots if d["fit_r2"] >= 0.5]
    print(f"측정 점 {len(dots)}개 (맞춤 R² >= 0.5: {len(good)}개)")
    arr = lambda k, ds=good: np.array([d[k] for d in ds], float)
    mach = arr("machine")

    # ── 분포 요약 (호기별)
    def q(v):
        return dict(n=int(len(v)), p5=float(np.percentile(v, 5)), p50=float(np.median(v)), p95=float(np.percentile(v, 95)),
                    min=float(v.min()), max=float(v.max()))
    groups = {"1·2호기": (mach == 1) | (mach == 2), "3호기": mach == 3, "전체": np.ones(len(good), bool)}
    keys = ["eq_diam", "half_area", "sigma", "fwhm", "elong", "depth", "t_min", "mu_t", "blackhat5", "bg"]
    dist = {gname: {k: q(arr(k)[gm]) for k in keys} for gname, gm in groups.items()}
    noise = {}
    for gname, ms in [("1·2호기", (1, 2)), ("3호기", (3,))]:
        s = np.array([r["sigma"] for r in imgs if r["machine"] in ms])
        noise[gname] = float(np.median(s))
    sizes = sorted({(r["machine"], r["w"], r["h"]) for r in imgs})

    # 곱셈 모델 확인: 깊이 d가 배경 밝기에 비례하고(T 일정) 있는가
    phys = {}
    for gname, gm in groups.items():
        rho_d, _ = spearmanr(arr("bg")[gm], arr("depth")[gm])
        rho_t, _ = spearmanr(arr("bg")[gm], arr("t_min")[gm])
        k = float(np.polyfit(np.log(arr("bg")[gm]), np.log(np.maximum(arr("depth")[gm], 1)), 1)[0])
        phys[gname] = dict(rho_bg_depth=float(rho_d), rho_bg_tmin=float(rho_t), slope_k=k,
                           bg_p5=float(np.percentile(arr("bg")[gm], 5)), bg_p95=float(np.percentile(arr("bg")[gm], 95)))

    # ── A vs B 자연 편차 (이미지 단위 무작위 반분, 반복)
    rng = np.random.default_rng(SEED)
    img_ids = sorted({d["id"] for d in good})
    P = np.array([d["prof"] for d in good])
    Pn = (1 - P) / np.maximum(1 - P[:, :1], 1e-3)  # 중심 깊이로 정규화한 모양
    ab = {"profile_maxdiff": [], "shape_maxdiff": [], "ks_blackhat5": [], "ks_fwhm": [], "ks_tmin": []}
    for _ in range(a.splits):
        A = set(rng.choice(img_ids, len(img_ids) // 2, replace=False))
        ma = np.array([d["id"] in A for d in good])
        ab["profile_maxdiff"].append(float(np.nanmax(np.abs(np.nanmean(P[ma], 0) - np.nanmean(P[~ma], 0)))))
        ab["shape_maxdiff"].append(float(np.nanmax(np.abs(np.nanmean(Pn[ma], 0) - np.nanmean(Pn[~ma], 0)))))
        for k, col in [("ks_blackhat5", "blackhat5"), ("ks_fwhm", "fwhm"), ("ks_tmin", "t_min")]:
            ab[k].append(float(ks_2samp(arr(col)[ma], arr(col)[~ma]).statistic))
    ab_sum = {k: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95))) for k, v in ab.items()}

    cnn = None
    if not a.no_cnn:
        A = set(np.random.default_rng(SEED + 1).choice(img_ids, len(img_ids) // 2, replace=False))
        pa = np.array([d["patch"] for d in good if d["id"] in A])
        pb = np.array([d["patch"] for d in good if d["id"] not in A])
        cnn = [cnn_auroc(pa, pb, seed=s) for s in range(3)]
        print("CNN A vs B AUROC:", [round(c, 3) for c in cnn])

    # ── B0 기준 (③ 탐지율, ⑤ 양품 반응률), train
    n_gt = sum(r["n_gt"] for r in imgs)
    n_hit = sum(r["b0_hit"] for r in imgs)
    oks = [r for r in imgs if r["has_ok"]]
    n_okdet = sum(r["ok_det"] for r in oks)
    n_okmask = sum(r["ok_det_on_mask"] for r in oks)
    b0 = dict(recall=n_hit / n_gt, recall_k=n_hit, recall_n=n_gt, recall_ci=wilson(n_hit, n_gt),
              ok_fpr=n_okdet / len(oks), ok_fpr_k=n_okdet, ok_n=len(oks), ok_fpr_ci=wilson(n_okdet, len(oks)),
              ok_on_mask=n_okmask / len(oks), ok_on_mask_k=n_okmask)

    base = dict(n_dots=len(dots), n_good=len(good), dist=dist, noise_sigma=noise, image_sizes=sizes,
                physics=phys, ab=ab_sum, cnn_ab_auroc=cnn, b0=b0)
    (out / "baseline.json").write_text(json.dumps(base, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # ── 그림
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fn in ["AppleGothic", "Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic"]:
        if any(fn == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fn
            break
    plt.rcParams["axes.unicode_minus"] = False
    rc = R_BINS[:-1] + 0.25
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    A = set(np.random.default_rng(SEED).choice(img_ids, len(img_ids) // 2, replace=False))
    for ax, (gname, gm) in zip(axs, list(groups.items())[:2]):
        for lab_, sel, st in [("A", np.array([d["id"] in A for d in good]), "-"), ("B", np.array([d["id"] not in A for d in good]), "--")]:
            m_ = gm & sel
            mu, sd = np.nanmean(P[m_], 0), np.nanstd(P[m_], 0)
            ax.plot(rc, mu, st, label=f"{lab_} (n={m_.sum()})")
            ax.fill_between(rc, mu - sd, mu + sd, alpha=0.12)
        ax.set_title(f"{gname} 실제 점 투과율 단면")
        ax.set_xlabel("중심에서 거리 (px)")
        ax.set_ylabel("투과율 T = 불량 / 양품")
        ax.axhline(1, color="gray", lw=0.6)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "profiles.png", dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(3, 12, figsize=(12, 3.3))
    for row, (gname, ms) in enumerate([("1호기", 1), ("2호기", 2), ("3호기", 3)]):
        ds = [d for d in good if d["machine"] == ms]
        pick = np.random.default_rng(row).choice(len(ds), min(12, len(ds)), replace=False)
        for c, i in enumerate(pick):
            axs[row, c].imshow(ds[i]["patch"], cmap="gray", vmin=-60, vmax=10)
            axs[row, c].axis("off")
        axs[row, 0].set_title(gname, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / "patches.png", dpi=130)
    plt.close(fig)

    # ── 요약 md
    L = ["# train 실제 점 실측 결과", "",
         f"- 측정 점: {len(dots)}개 (가우시안 맞춤 R² ≥ 0.5: {len(good)}개를 요약에 사용), train 이미지 {len(imgs)}장",
         f"- 영상 크기(호기, 가로, 세로): {sizes}",
         f"- 노이즈 σ 중앙값: " + ", ".join(f"{k} {v:.2f}" for k, v in noise.items()), "",
         "## 1. 크기·대비·번짐 분포 (p5 / 중앙값 / p95)", "",
         "| 항목 | 1·2호기 | 3호기 | 전체 |", "|---|---|---|---|"]
    names = dict(eq_diam="등가 지름 (반값 면적 기준, px)", fwhm="가우시안 FWHM (px, 화소 격자라 과소)", sigma="번짐 σ (px, 가우시안)", elong="길쭉함 (장축/단축)",
                 half_area="반값 면적 (px²)", depth="중심 깊이 = 양품 − 불량 (밝기 단계)", t_min="중심 투과율 T",
                 mu_t="μ·두께 = −ln T", blackhat5="블랙햇 5px (scan_dots 대비)", bg="배경 밝기")
    for k in keys:
        L.append(f"| {names[k]} | " + " | ".join(
            f"{dist[g][k]['p5']:.2f} / **{dist[g][k]['p50']:.2f}** / {dist[g][k]['p95']:.2f}" for g in groups) + " |")
    L += ["", "## 2. X선 곱셈 모델 확인 (배경 밝기와의 순위 상관)", "",
          "깊이 ∝ 배경^k 로 맞춘 기울기 k: **k≈1 이면 곱셈(투과율 일정)**, k≈0 이면 덧셈(깊이 일정).", "",
          "| 묶음 | k | 배경 범위 (p5~p95) | 배경 vs 깊이 ρ | 배경 vs T ρ |", "|---|---|---|---|---|"]
    for g, v in phys.items():
        L.append(f"| {g} | **{v['slope_k']:.2f}** | {v['bg_p5']:.0f}~{v['bg_p95']:.0f} | {v['rho_bg_depth']:.2f} | {v['rho_bg_tmin']:.2f} |")
    L += ["", f"## 3. 검증 기준 자료: 실제 A vs 실제 B 자연 편차 (이미지 단위 반분 {a.splits}회)", "",
          "| 검증 | 지표 | 중앙값 | 95퍼센타일 |", "|---|---|---|---|",
          f"| ① 밝기 단면 | 평균 투과율 단면 최대 차이 | {ab_sum['profile_maxdiff']['median']:.4f} | {ab_sum['profile_maxdiff']['p95']:.4f} |",
          f"| ① 밝기 단면 (모양) | 중심 깊이로 정규화한 단면 최대 차이 | {ab_sum['shape_maxdiff']['median']:.4f} | {ab_sum['shape_maxdiff']['p95']:.4f} |",
          f"| ② 대비 분포 | KS 통계량 (블랙햇 5px) | {ab_sum['ks_blackhat5']['median']:.4f} | {ab_sum['ks_blackhat5']['p95']:.4f} |",
          f"| ② 대비 분포 | KS 통계량 (중심 투과율 T) | {ab_sum['ks_tmin']['median']:.4f} | {ab_sum['ks_tmin']['p95']:.4f} |",
          f"| (참고) 크기 분포 | KS 통계량 (FWHM) | {ab_sum['ks_fwhm']['median']:.4f} | {ab_sum['ks_fwhm']['p95']:.4f} |"]
    if cnn:
        L.append(f"| ④ 구분 분류기 | 작은 CNN 5겹 교차검증 AUROC (시드 3개) | {np.median(cnn):.3f} | 범위 {min(cnn):.3f}~{max(cnn):.3f} |")
    lo, hi = b0["recall_ci"]
    flo, fhi = b0["ok_fpr_ci"]
    L += ["", "## 4. B0(scan_dots) 기준 (train)", "",
          f"- ③ 실제 점 탐지율: {b0['recall_k']}/{b0['recall_n']} = {100 * b0['recall']:.2f}% [95% CI {100 * lo:.1f}, {100 * hi:.1f}]",
          f"- ⑤ 가상 양품 반응률(이미지에 검출 1개 이상): {b0['ok_fpr_k']}/{b0['ok_n']} = {100 * b0['ok_fpr']:.2f}% [95% CI {100 * flo:.1f}, {100 * fhi:.1f}]",
          f"  - 그중 점 지운 자리(3px 안): {b0['ok_on_mask_k']}/{b0['ok_n']} = {100 * b0['ok_on_mask']:.2f}%", ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
