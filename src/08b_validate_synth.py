"""합성기 검증 (문서 7 4.2절, 기준값은 문서 8 9.4절 · 2026-09-29 확정).

절차 (train만 사용)
1) train 실제 점마다 D 생성기(타원 구면 캡 + 호기별 PSF)를 투과율 패치에 맞춘다 → 점별 (지름, 길쭉함, 각도, μ, 소수 위치)
2) 그 파라미터로 같은 영상의 가상 양품 위, 원래 자리에 합성 점을 곱해 넣는다 = "합성판 불량 영상"
3) 이미지 단위로 A·B 반분: 실제 A vs 합성 B 를 비교한다 (기준 자료가 실제 A vs 실제 B 이므로 같은 규모·조건)
   ① 평균 투과율 단면 최대 차이, 중심 깊이로 정규화한 단면 최대 차이
   ② KS 통계량 (블랙햇 5px, 중심 투과율)
   ③ B0(scan_dots) 합성 점 탐지율 (전체 합성 점)
   ④ 작은 CNN 구분 AUROC (실제 A 패치 vs 합성 B 패치, 08a 와 같은 분류기)
   ⑤ 합성 흔적: μ=0 합성은 배경 × 1 이라 원본과 같은 영상 → B0 반응 차이 확인
출력: runs/validate_synth/ (report.md, fit.csv, 그림)

사용: python src/08b_validate_synth.py [--psf12 0.5 --psf3 0.65]
"""
import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import dotscan  # noqa: E402
import synthlib as sl  # noqa: E402

_spec = importlib.util.spec_from_file_location("m08a", Path(__file__).with_name("08a_measure_dots.py"))
m08a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m08a)

CRIT = dict(profile=0.01, shape=0.03, ks_bh=0.055, ks_t=0.09, b0_min=0.979, auroc=0.60, null=0.01)
P = m08a.PATCH
FIT_R = 5   # 맞춤 캔버스 반경 (11x11)


def model_T(params, psf):
    fx, fy, d, e, th, mu = params
    p = dict(d=d, e=e, th=th, size=d)
    return sl.transmittance("D", p, mu, fx, fy, psf, R=FIT_R)


def fit_dot(Treal, psf):
    """실제 투과율 패치(11x11, 중심 = 가장 깊은 화소)에 D 생성기 맞춤"""
    best = None
    for th0 in (0.0, math.pi / 2):
        x0 = np.array([0.0, 0.0, 2.5, 1.1, th0, 1.5])
        r = least_squares(lambda q: (model_T(q, psf) - Treal).ravel(), x0,
                          bounds=([-1.5, -1.5, 0.6, 1.0, -math.pi, 0.05], [1.5, 1.5, 6.0, 2.5, math.pi, 8.0]),
                          diff_step=0.02, max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(best.cost)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default=str(ROOT / "data/yolo"))
    ap.add_argument("--meas", default=str(ROOT / "runs/measure_dots/dots.csv"))
    ap.add_argument("--out", default=str(ROOT / "runs/validate_synth"))
    ap.add_argument("--psf12", type=float, default=sl.PSF_SIGMA[1])
    ap.add_argument("--psf3", type=float, default=sl.PSF_SIGMA[3])
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--noise", default=sl.NOISE_MODEL, choices=["none", "const", "poisson"])
    ap.add_argument("--subset", default="verify", choices=["tune", "verify", "all"],
                    help="tune = train 이미지 40%% (조정용), verify = 나머지 60%% (최종 판정)")
    ap.add_argument("--cnn-seeds", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    imgdir = Path(a.yolo) / "images/train"
    psf = {1: a.psf12, 2: a.psf12, 3: a.psf3}

    rows = list(csv.DictReader(open(a.meas, encoding="utf-8")))
    rows = [r for r in rows if float(r["fit_r2"]) >= 0.5]
    import zlib
    part = lambda iid: "tune" if zlib.crc32(iid.encode()) % 5 < 2 else "verify"
    rows = [r for r in rows if a.subset == "all" or part(r["id"]) == a.subset]
    by_img = {}
    for r in rows:
        by_img.setdefault(r["id"], []).append(r)

    fits, real_m, syn_m = [], [], []
    b0_hit = b0_n = 0
    null_diff = 0
    for n, (iid, rs) in enumerate(sorted(by_img.items())):
        g = cv2.imread(str(imgdir / f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
        ok = cv2.imread(str(imgdir / f"{iid}_ok.png"), cv2.IMREAD_GRAYSCALE)
        mach = int(rs[0]["machine"])
        syn = ok.copy()
        centers = []
        sig = m08a.noise_sigma(ok)
        nrng = np.random.default_rng(zlib.crc32(iid.encode()))
        for r in rs:
            x, y = int(r["x"]), int(r["y"])
            sl_ = np.s_[y - FIT_R:y + FIT_R + 1, x - FIT_R:x + FIT_R + 1]
            Treal = g[sl_].astype(np.float32) / np.maximum(ok[sl_].astype(np.float32), 1)
            q, cost = fit_dot(Treal, psf[mach])
            fits.append(dict(id=iid, machine=mach, x=x, y=y, fx=q[0], fy=q[1], d=q[2], e=q[3], th=q[4], mu_pre=q[5],
                             cost=cost, mu_real=float(r["mu_t"])))
            T = model_T(q, psf[mach])
            syn, _ = sl.apply(syn, T, x, y, sigma=sig, rng=nrng, noise=a.noise)
            centers.append((x + q[0], y + q[1]))
        # 측정: 실제 = 08a 값, 합성 = 같은 함수로 합성 영상에서
        bh5 = dotscan._blackhat(syn)
        for r, (cx, cy) in zip(rs, centers):
            box = (cx, cy, float(r["box_w"]), float(r["box_h"]))
            md = m08a.measure_dot(syn, ok, bh5, box)
            if md is None:
                continue
            md.update(id=iid, machine=mach)
            syn_m.append(md)
        bh5r = dotscan._blackhat(g)
        for r in rs:
            md = m08a.measure_dot(g, ok, bh5r, (float(r["x"]), float(r["y"]), float(r["box_w"]), float(r["box_h"])))
            if md is not None:
                md.update(id=iid, machine=mach)
                real_m.append(md)
        # ③ B0 on 합성 영상
        dets = dotscan.scan_dots(syn)
        b0_hit += m08a.b0_match(dets, centers)
        b0_n += len(centers)
        # ⑤ μ=0 합성 = 배경 × 1
        null, _ = sl.apply(ok, np.ones((2 * FIT_R + 1,) * 2, np.float32), rs[0] and int(rs[0]["x"]), int(rs[0]["y"]))
        null_diff += int(not np.array_equal(null, ok))
        if (n + 1) % 200 == 0:
            print(f"  {n + 1}/{len(by_img)}")

    with open(out / "fit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fits[0]))
        w.writeheader()
        w.writerows(fits)

    # ── A/B 반분 비교 (08a 와 같은 시드·방식)
    img_ids = sorted({m["id"] for m in real_m})
    rng = np.random.default_rng(m08a.SEED)
    A = set(rng.choice(img_ids, len(img_ids) // 2, replace=False))
    ra = [m for m in real_m if m["id"] in A]
    sb = [m for m in syn_m if m["id"] not in A]
    Pr = np.array([m["prof"] for m in ra])
    Ps = np.array([m["prof"] for m in sb])
    shape = lambda Pm: (1 - Pm) / np.maximum(1 - Pm[:, :1], 1e-3)
    res = dict(
        n_real_A=len(ra), n_syn_B=len(sb),
        profile=float(np.nanmax(np.abs(np.nanmean(Pr, 0) - np.nanmean(Ps, 0)))),
        shape=float(np.nanmax(np.abs(np.nanmean(shape(Pr), 0) - np.nanmean(shape(Ps), 0)))),
        ks_bh=float(ks_2samp([m["blackhat5"] for m in ra], [m["blackhat5"] for m in sb]).statistic),
        ks_t=float(ks_2samp([m["t_min"] for m in ra], [m["t_min"] for m in sb]).statistic),
        b0=b0_hit / b0_n, b0_k=b0_hit, b0_n=b0_n, null_changed=null_diff,
    )
    # 호기별 단면 차이 (참고)
    for gname, ms in [("12", (1, 2)), ("3", (3,))]:
        pr = np.array([m["prof"] for m in ra if m["machine"] in ms])
        ps = np.array([m["prof"] for m in sb if m["machine"] in ms])
        res[f"profile_m{gname}"] = float(np.nanmax(np.abs(np.nanmean(pr, 0) - np.nanmean(ps, 0))))
        res[f"shape_m{gname}"] = float(np.nanmax(np.abs(np.nanmean(shape(pr), 0) - np.nanmean(shape(ps), 0))))
    if not a.no_cnn:
        pa = np.array([m["patch"] for m in ra])
        pb = np.array([m["patch"] for m in sb])
        res["auroc"] = [m08a.cnn_auroc(pa, pb, seed=s) for s in range(a.cnn_seeds)]
        print("CNN 실제 A vs 합성 B AUROC:", [round(x, 3) for x in res["auroc"]])

    passed = {
        "① 단면": res["profile"] <= CRIT["profile"],
        "① 단면 모양": res["shape"] <= CRIT["shape"],
        "② KS 블랙햇": res["ks_bh"] <= CRIT["ks_bh"],
        "② KS 투과율": res["ks_t"] <= CRIT["ks_t"],
        "③ B0 탐지율": res["b0"] >= CRIT["b0_min"],
        "⑤ 합성 흔적": res["null_changed"] == 0,
    }
    if "auroc" in res:
        passed["④ 구분 분류기"] = float(np.median(res["auroc"])) <= CRIT["auroc"]
    res["passed"] = passed
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ── 그림: 평균 단면 겹침
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False
    rc = m08a.R_BINS[:-1] + 0.25
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (gname, ms) in zip(axs, [("1·2호기", (1, 2)), ("3호기", (3,))]):
        for lab, ds, st in [("실제 A", ra, "-"), ("합성 B", sb, "--")]:
            Pm = np.array([m["prof"] for m in ds if m["machine"] in ms])
            ax.plot(rc, np.nanmean(Pm, 0), st, label=f"{lab} (n={len(Pm)})")
        ax.set_title(f"{gname} 평균 투과율 단면")
        ax.set_xlabel("중심에서 거리 (px)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "profiles.png", dpi=130)
    plt.close(fig)
    fig, axs = plt.subplots(2, 12, figsize=(12, 2.4))
    rr = np.random.default_rng(0)
    for row, ds in enumerate([ra, sb]):
        for c, i in enumerate(rr.choice(len(ds), 12, replace=False)):
            axs[row, c].imshow(ds[i]["patch"], cmap="gray", vmin=-60, vmax=10)
            axs[row, c].axis("off")
        axs[row, 0].set_title(["실제", "합성"][row], fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out / "patches.png", dpi=130)
    plt.close(fig)

    fa = np.array([[f["d"], f["e"], f["mu_pre"], f["mu_real"]] for f in fits])
    L = ["# 합성기 검증 결과 (D 계열, train)", "",
         f"- 실제 점 {len(fits)}개에 D 생성기를 맞추고 같은 자리에 합성. 비교: 실제 A {res['n_real_A']}개 vs 합성 B {res['n_syn_B']}개",
         f"- 대상: train `{a.subset}` 이미지 {len(by_img)}장 · PSF σ: 1·2호기 {a.psf12}, 3호기 {a.psf3} · 노이즈 보정: {a.noise}",
         f"- 맞춘 지름 p5/50/95: {np.percentile(fa[:, 0], [5, 50, 95]).round(2).tolist()} px, 길쭉함 {np.percentile(fa[:, 1], [5, 50, 95]).round(2).tolist()}", "",
         "| 검증 | 값 | 기준 | 통과 |", "|---|---|---|---|",
         f"| ① 평균 단면 최대 차이 | {res['profile']:.4f} (1·2호기 {res['profile_m12']:.4f}, 3호기 {res['profile_m3']:.4f}) | ≤ {CRIT['profile']} | {'✓' if passed['① 단면'] else '✗'} |",
         f"| ① 단면 모양 최대 차이 | {res['shape']:.4f} (1·2호기 {res['shape_m12']:.4f}, 3호기 {res['shape_m3']:.4f}) | ≤ {CRIT['shape']} | {'✓' if passed['① 단면 모양'] else '✗'} |",
         f"| ② KS 블랙햇 5px | {res['ks_bh']:.4f} | ≤ {CRIT['ks_bh']} | {'✓' if passed['② KS 블랙햇'] else '✗'} |",
         f"| ② KS 중심 투과율 | {res['ks_t']:.4f} | ≤ {CRIT['ks_t']} | {'✓' if passed['② KS 투과율'] else '✗'} |",
         f"| ③ B0 합성 점 탐지율 | {res['b0_k']}/{res['b0_n']} = {100 * res['b0']:.2f}% | ≥ {100 * CRIT['b0_min']:.1f}% | {'✓' if passed['③ B0 탐지율'] else '✗'} |"]
    if "auroc" in res:
        L.append(f"| ④ 구분 분류기 AUROC | {np.median(res['auroc']):.3f} (시드별 {', '.join(f'{x:.3f}' for x in res['auroc'])}) | ≤ {CRIT['auroc']} | {'✓' if passed['④ 구분 분류기'] else '✗'} |")
    L.append(f"| ⑤ μ=0 합성이 원본을 바꾼 영상 수 | {res['null_changed']} | 0 | {'✓' if passed['⑤ 합성 흔적'] else '✗'} |")
    L += ["", f"**종합: {'통과' if all(passed.values()) else '미통과'}**", ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
