"""합성 데이터 생성: 동결 시험 세트 + 학습용 합성 풀 + 학습 목록 (문서 8).

배경
- 시험: test 가상 양품(_ok) 560장만. 학습: train 가상 양품(_ok) 1,457장만. (누수 규칙, 문서 7 7절)
- 이미지당 이물 1개. 모든 합성 파라미터를 CSV 로 기록한다.

시험 세트 (data/yolo/images/synth_test, 정답표 data/yolo/eval_synth/)
  fam_<X>  계열 X (D L B F C T) 각 300장, 제품 위 무작위 위치 → 모델마다 T-seen / T-unseen 으로 갈림
  G        기하 부품 (시험 전용) 300장
  extrap   계열별 100장 (크기 작게·크게, 대비 약하게·강하게 각 25)
  pos      D 계열을 막대 끝(원래 점 자리)·막대 몸통·가장자리·공기 각 100장
  null     μ=0 합성 = test 양품 원본 300장 (새 파일 없음, 목록만)
  line     실제 선 이물 1장 (val, 목록만)
학습 풀 (data/yolo/images/synth_train)
  D 1,500장, L·B·F·C·T 각 300장
  목록: train_synth_M2 (D 1,500) / M3 (6계열 × 250) / M4-x (x 뺀 5계열 × 300), 모두 1,500장
  yaml: data_ok25_<변형>.yaml (train = train_ok25 + 합성 목록). 03 에서 양품 비율이 바뀌면 yaml 의 첫 줄만 바꾼다

사용: python src/08_synth.py [--workers 8] [--zip]
"""
import argparse
import csv
import json
import math
import sys
import zipfile
import zlib
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import synthlib as sl  # noqa: E402

YOLO = ROOT / "data/yolo"
META = ROOT / "data/meta"
LINE_ID = "m2_002_20200915_215738_0"
FAMS = sl.TRAIN_FAMILIES
N_TEST_FAM, N_G, N_EXTRAP, N_POS, N_NULL = 300, 300, 100, 100, 300
N_TRAIN = dict(D=1500, L=300, B=300, F=300, C=300, T=300)
M3_PER, M4_PER = 250, 300
EXTRAP_MODES = ("size_small", "size_large", "mu_low", "mu_high")
POSITIONS = ("bar_end", "bar_body", "edge", "air")
MAX_TRY = 60
_BG = {}


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


def load_bg(split, iid):
    key = (split, iid)
    if key not in _BG:
        ok = cv2.imread(str(YOLO / "images" / split / f"{iid}_ok.png"), cv2.IMREAD_GRAYSCALE)
        er = cv2.imread(str(META / "normal_masks" / f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
        sig = 1.4826 * float(np.median(np.abs(ok.astype(np.float32) - cv2.medianBlur(ok, 5))))
        _BG.clear() if len(_BG) > 64 else None
        _BG[key] = (ok, sl.regions(ok, er), sig)
    return _BG[key]


def make_one(job):
    """job: dict(name, split, bg, machine, fam, set, pos, extrap, diff, seed) → (행, 이미지, 마스크) 저장 후 행 반환"""
    rng = np.random.default_rng(job["seed"])
    ok, reg, sig = load_bg(job["split"], job["bg"])
    fam, mach = job["fam"], job["machine"]
    psf = sl.PSF_SIGMA[mach]
    lo, hi = sl.SPEC[fam]["size"]
    size_range = {"size_small": (0.35 * lo, 0.5 * lo), "size_large": (1.5 * hi, 2.0 * hi)}.get(job["extrap"])
    mu_mode = job["extrap"] if job["extrap"] in ("mu_low", "mu_high") else None
    where = job["pos"]
    for _ in range(MAX_TRY):
        p = sl.sample_shape(rng, fam, size_range=size_range)
        if mu_mode == "mu_low":
            mu, diff = float(rng.uniform(0.25, 0.5)) * sl.SPEC[fam]["mu"][0], "extrap"
        elif mu_mode == "mu_high":
            mu, diff = float(rng.uniform(1.5, 2.0)) * sl.SPEC[fam]["mu"][1], "extrap"
        else:
            mu, diff = sl.sample_mu(rng, fam, job["diff"])
            if job["extrap"]:
                diff = "extrap"
        fx, fy = rng.uniform(-0.5, 0.5, 2)
        T, mu_pre = sl.render_target(fam, p, mu, fx, fy, psf)
        # 위치 뽑기
        if where == "bar_end":
            if not reg["bar_end_pts"]:
                return None
            cx, cy = reg["bar_end_pts"][rng.integers(len(reg["bar_end_pts"]))]
            region = reg["product"]
        else:
            region = {"product": reg["product"], "bar_body": reg["bar_body"], "edge": reg["edge"], "air": reg["air"]}[where]
            ys, xs = np.nonzero(region)
            if not len(xs):
                return None
            k = rng.integers(len(xs))
            cx, cy = int(xs[k]), int(ys[k])
        img, mask = sl.apply(ok, T, cx, cy, sigma=sig, rng=rng)
        if not mask.any():
            continue
        inside = region[mask].mean() if where in ("product", "air") else 1.0
        H, W = ok.shape
        ys_, xs_ = np.nonzero(mask)
        if inside < 0.95 or xs_.min() < 2 or ys_.min() < 2 or xs_.max() > W - 3 or ys_.max() > H - 3:
            continue
        break
    else:
        return None
    name = job["name"]
    sub = "synth_train" if job["split"] == "train" else "synth_test"
    cv2.imwrite(str(YOLO / "images" / sub / f"{name}.png"), img)
    bx, by, bw, bh = sl.yolo_box(mask, mach)
    (YOLO / "labels" / sub / f"{name}.txt").write_text(f"0 {bx / W:.6f} {by / H:.6f} {bw / W:.6f} {bh / H:.6f}\n", encoding="utf-8")
    if job["split"] != "train":
        cv2.imwrite(str(YOLO / "eval_synth/masks" / f"{name}.png"), mask.astype(np.uint8) * 255)
    ys_, xs_ = np.nonzero(mask)
    w_ = (1 - img.astype(np.float32) / np.maximum(ok.astype(np.float32), 1))[mask].clip(0, None) + 1e-6
    return dict(image=name, set=job["set"], family=fam, split=job["split"], bg=job["bg"], machine=mach,
                position=where, extrap=job["extrap"] or "", difficulty=diff,
                size=round(float(p["size"]), 3), mu_target=round(float(mu), 4),
                mu=round(-math.log(max(float(T.min()), 1e-6)), 4), mu_pre=round(float(mu_pre), 4),
                cx=round(float((xs_ * w_).sum() / w_.sum()), 2), cy=round(float((ys_ * w_).sum() / w_.sum()), 2),
                x0=int(xs_.min()), y0=int(ys_.min()), x1=int(xs_.max()), y1=int(ys_.max()),
                area=int(mask.sum()), box_w=round(bw, 1), box_h=round(bh, 1), seed=job["seed"],
                params=json.dumps({k: v for k, v in p.items() if k not in ("tex_seed",)}, default=float))


def jobs_for(split, bgs, set_name, fam, n, pos="product", extrap_cycle=None, name_prefix=None):
    out = []
    rng = np.random.default_rng(seed_of(split, set_name, fam, "bg"))
    order = rng.permutation(len(bgs))
    for i in range(n):
        iid, mach = bgs[order[i % len(bgs)]]
        out.append(dict(name=f"{name_prefix or set_name}_{fam}_{i:04d}" if set_name != "pos" else f"pos_{pos}_{i:04d}",
                        split=split, bg=iid, machine=mach, fam=fam, set=set_name, pos=pos,
                        extrap=extrap_cycle[i % len(extrap_cycle)] if extrap_cycle else None,
                        diff=None, seed=seed_of(split, set_name, fam, pos, i)))
    return out


def run(jobs, workers):
    rows, fail = [], 0
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(make_one, jobs, chunksize=8)):
            if r is None:
                fail += 1
            else:
                rows.append(r)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(jobs)}")
    return rows, fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--zip", action="store_true", help="data/synth.zip 만들기 (Colab 용)")
    a = ap.parse_args()
    splits = {r["id"]: r for r in csv.DictReader(open(META / "splits.csv", encoding="utf-8-sig"))}
    bg = {sp: [(i, int(r["machine"])) for i, r in sorted(splits.items())
               if r["split"] == sp and i != LINE_ID and (YOLO / "images" / sp / f"{i}_ok.png").exists()]
          for sp in ("train", "test")}
    print("배경:", {k: len(v) for k, v in bg.items()})
    for d in ("images/synth_train", "labels/synth_train", "images/synth_test", "labels/synth_test", "eval_synth/masks"):
        (YOLO / d).mkdir(parents=True, exist_ok=True)

    # ── 시험 세트 (먼저 만들어 동결)
    jobs = []
    for f in FAMS:
        jobs += jobs_for("test", bg["test"], "fam", f, N_TEST_FAM)
    jobs += jobs_for("test", bg["test"], "G", "G", N_G)
    for f in FAMS:
        jobs += jobs_for("test", bg["test"], "extrap", f, N_EXTRAP, extrap_cycle=EXTRAP_MODES)
    for pos in POSITIONS:
        jobs += jobs_for("test", bg["test"], "pos", "D", N_POS, pos=pos)
    print(f"시험 합성 {len(jobs)}장 생성")
    test_rows, tf = run(jobs, a.workers)
    # ── 학습 풀
    jobs = []
    for f in FAMS:
        jobs += jobs_for("train", bg["train"], "train", f, N_TRAIN[f])
    print(f"학습 합성 {len(jobs)}장 생성")
    train_rows, trf = run(jobs, a.workers)
    print(f"실패(위치 못 찾음): 시험 {tf}, 학습 {trf}")

    # ── 정답표·기록
    ev = YOLO / "eval_synth"
    cols = list(test_rows[0])
    for path, rows in ((ev / "gt.csv", test_rows), (ev / "train_synth.csv", train_rows)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["image"]))
    null_ids = [i for i, _ in bg["test"]]
    null_ids = [null_ids[k] for k in np.random.default_rng(seed_of("null")).permutation(len(null_ids))[:N_NULL]]
    (ev / "null.csv").write_text("image,bg\n" + "".join(f"{i}_ok,{i}\n" for i in sorted(null_ids)), encoding="utf-8")

    # ── 목록
    lst = lambda names, sub: "".join(f"./images/{sub}/{n}.png\n" for n in names)
    by = {}
    for r in test_rows:
        key = f"fam_{r['family']}" if r["set"] == "fam" else r["set"]
        by.setdefault(key, []).append(r["image"])
    for key, names in by.items():
        (YOLO / f"synth_{key}.txt").write_text(lst(sorted(names), "synth_test"), encoding="utf-8")
    (YOLO / "synth_null.txt").write_text("".join(f"./images/test/{i}_ok.png\n" for i in sorted(null_ids)), encoding="utf-8")
    (YOLO / "synth_line.txt").write_text(f"./images/val/{LINE_ID}.png\n", encoding="utf-8")
    tr = {}
    for r in sorted(train_rows, key=lambda r: r["image"]):
        tr.setdefault(r["family"], []).append(r["image"])
    variants = {"M2": tr["D"][:1500], "M3": [n for f in FAMS for n in tr[f][:M3_PER]]}
    for x in FAMS[1:]:
        variants[f"M4-{x}"] = [n for f in FAMS if f != x for n in tr[f][:M4_PER]]
    for v, names in variants.items():
        (YOLO / f"train_synth_{v}.txt").write_text(lst(names, "synth_train"), encoding="utf-8")
        (YOLO / f"data_ok25_{v}.yaml").write_text(
            f"path: /content/yolo\ntrain: [train_ok25.txt, train_synth_{v}.txt]\nval: val.txt\nnames:\n  0: foreign\n", encoding="utf-8")
    summary = dict(test={k: len(v) for k, v in by.items()}, train={k: len(v) for k, v in tr.items()},
                   variants={k: len(v) for k, v in variants.items()}, null=len(null_ids), fail_test=tf, fail_train=trf,
                   psf=sl.PSF_SIGMA, noise=sl.NOISE_MODEL)
    (ev / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    if a.zip:
        zp = ROOT / "data/synth.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(YOLO.rglob("*")):
                rel = p.relative_to(YOLO)
                if p.is_file() and (rel.parts[0] == "eval_synth" or (len(rel.parts) > 1 and rel.parts[1] in ("synth_train", "synth_test"))
                                    or p.name.startswith(("synth_", "train_synth_", "data_ok25_M"))):
                    z.write(p, Path("yolo") / rel)
        print("압축:", zp, f"{zp.stat().st_size / 1e6:.0f}MB")


if __name__ == "__main__":
    main()
