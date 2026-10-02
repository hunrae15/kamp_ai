"""합성 데이터 육안·자동 점검 (학습 전 최종 확인, 문서 8 10.6절).

자동 점검 (합성 학습 풀 3,000장 + 시험 3,100장 전부)
  - 라벨: 이미지당 1줄, 클래스 0, 라벨 박스 = 정답표 박스(x0..x1, y0..y1)
  - 변화 위치: 합성 − 배경 차이가 라벨 박스 밖에 얼마나 있는지 (박스 밖 차이 질량 비율)
  - 시험 세트: 차이가 이물 마스크(3px 확장) 밖에 있는지
  - 이물이 실제로 어두워졌는지 (박스 안 최대 감쇠), 박스가 영상 경계에 잘렸는지
육안 점검 그림
  - 계열별 무작위 10개: 합성 / 배경 / 차이(강조) 확대 + 라벨 박스
  - 계열별 전체 영상 4장 (이물 위치가 제품 위인지)

출력: runs/synth_qa/report.md, checks.csv, sheet_<세트>.png, full_<세트>.png
사용: python src/08d_synth_qa.py [--yolo data/yolo] [--workers 8]
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DILATE = 3
DIFF_EPS = 0.5          # 이 값 넘게 달라진 화소만 "변화"로 본다 (8비트 반올림 1단계 미만은 무시)


def read_rows(yolo):
    rows = []
    for name in ("gt.csv", "train_synth.csv"):
        with open(yolo / "eval_synth" / name, newline="", encoding="utf-8") as fp:
            rows += list(csv.DictReader(fp))
    return rows


def paths(yolo, r):
    sub = "synth_train" if r["set"] == "train" else "synth_test"
    split = r["split"]
    return (yolo / "images" / sub / f"{r['image']}.png",
            yolo / "labels" / sub / f"{r['image']}.txt",
            yolo / "images" / split / f"{r['bg']}_ok.png",
            yolo / "eval_synth" / "masks" / f"{r['image']}.png")


def check_one(args):
    yolo, r = args
    ip, lp, bp, mp = paths(yolo, r)
    img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
    bg = cv2.imread(str(bp), cv2.IMREAD_GRAYSCALE)
    out = dict(image=r["image"], set=r["set"], family=r["family"], position=r["position"],
               extrap=r["extrap"], machine=r["machine"])
    if img is None or bg is None or img.shape != bg.shape:
        out["error"] = "영상 읽기 실패 또는 크기 다름"
        return out
    H, W = img.shape
    diff = bg.astype(np.float32) - img.astype(np.float32)      # 이물 = 어두워짐 → 양수
    x0, y0, x1, y1 = (int(r[k]) for k in ("x0", "y0", "x1", "y1"))

    # 라벨
    lines = [l.split() for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()] if lp.exists() else []
    out["n_label"] = len(lines)
    if len(lines) == 1:
        c, cx, cy, bw, bh = lines[0]
        lx0, lx1 = (float(cx) - float(bw) / 2) * W, (float(cx) + float(bw) / 2) * W
        ly0, ly1 = (float(cy) - float(bh) / 2) * H, (float(cy) + float(bh) / 2) * H
        out["label_cls"] = int(c)
        out["label_w"], out["label_h"] = round(lx1 - lx0, 1), round(ly1 - ly0, 1)
        out["label_clipped"] = int(lx0 < -0.5 or ly0 < -0.5 or lx1 > W + 0.5 or ly1 > H + 0.5)
        bx0, by0 = max(0, int(np.floor(lx0))), max(0, int(np.floor(ly0)))
        bx1, by1 = min(W, int(np.ceil(lx1))), min(H, int(np.ceil(ly1)))
        # 정답표 박스(물체 발자국)가 라벨 박스 안에 들어가는지
        out["gt_in_label"] = int(bx0 <= x0 and by0 <= y0 and bx1 >= x1 and by1 >= y1)
    else:
        bx0, by0, bx1, by1 = x0, y0, x1 + 1, y1 + 1

    # 변화 위치
    ch = np.abs(diff) > DIFF_EPS
    inbox = np.zeros_like(ch)
    inbox[by0:by1, bx0:bx1] = True
    tot = float(np.abs(diff)[ch].sum())
    outside = float(np.abs(diff)[ch & ~inbox].sum())
    out["changed_px"] = int(ch.sum())
    out["out_label_frac"] = round(outside / tot, 4) if tot > 0 else 0.0
    out["out_label_px"] = int((ch & ~inbox).sum())
    out["max_atten"] = round(float(diff[inbox].max()) if inbox.any() else 0.0, 1)
    out["min_T"] = round(float((img[inbox].astype(np.float32) / np.maximum(bg[inbox], 1)).min()), 3) if inbox.any() else 1.0

    # 시험 세트: 이물 마스크
    if r["set"] != "train" and mp.exists():
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 0
        md = cv2.dilate(m.astype(np.uint8), np.ones((2 * DILATE + 1,) * 2, np.uint8)) > 0
        out["mask_px"] = int(m.sum())
        out["out_mask_px"] = int((ch & ~md).sum())
        out["mask_in_label"] = int(not (m & ~inbox).any())
    return out


def crop(a, cx, cy, half):
    H, W = a.shape
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    pad = np.pad(a, half, mode="edge")
    return pad[y0 + half:y0 + 3 * half, x0 + half:x0 + 3 * half]


def sheets(yolo, rows, out, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    groups = {}
    for r in rows:
        if r["set"] == "train":
            key = f"train_{r['family']}"
        elif r["set"] == "pos":
            key = f"pos_{r['position']}"
        elif r["set"] == "extrap":
            key = f"extrap_{r['family']}"
        else:
            key = f"test_{r['family']}"
        groups.setdefault(key, []).append(r)

    for key, g in sorted(groups.items()):
        pick = [g[i] for i in rng.choice(len(g), min(10, len(g)), replace=False)]
        half = 24 if not key.endswith(("_D", "_C")) or key.startswith("extrap") else 16
        fig, ax = plt.subplots(3, len(pick), figsize=(1.6 * len(pick), 5.4))
        ax = np.atleast_2d(ax).reshape(3, -1)
        for j, r in enumerate(pick):
            ip, lp, bp, _ = paths(yolo, r)
            img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            bg = cv2.imread(str(bp), cv2.IMREAD_GRAYSCALE)
            H, W = img.shape
            cx, cy = float(r["cx"]), float(r["cy"])
            a, b = crop(img, cx, cy, half), crop(bg, cx, cy, half)
            d = b.astype(np.float32) - a.astype(np.float32)
            lo, hi = np.percentile(b, 1), np.percentile(b, 99) + 1
            ax[0, j].imshow(a, cmap="gray", vmin=lo, vmax=hi)
            ax[1, j].imshow(b, cmap="gray", vmin=lo, vmax=hi)
            ax[2, j].imshow(d, cmap="magma", vmin=0, vmax=max(3.0, float(d.max())))
            lines = [l.split() for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
            if lines:
                _, lcx, lcy, lw, lh = map(float, lines[0])
                rx = (lcx - lw / 2) * W - (round(cx) - half) - 0.5
                ry = (lcy - lh / 2) * H - (round(cy) - half) - 0.5
                for i in (0, 2):
                    ax[i, j].add_patch(Rectangle((rx, ry), lw * W, lh * H, fill=False, ec="lime", lw=0.8))
            ttl = f"{r['image'].split('_', 1)[1]}\n{r['difficulty'] or r['extrap']} μ{float(r['mu']):.2f}"
            ax[0, j].set_title(ttl, fontsize=6)
            for i in range(3):
                ax[i, j].axis("off")
        ax[0, 0].text(-4, half, "합성", ha="right", va="center", fontsize=8)
        ax[1, 0].text(-4, half, "배경", ha="right", va="center", fontsize=8)
        ax[2, 0].text(-4, half, "차이", ha="right", va="center", fontsize=8)
        fig.suptitle(f"{key} (무작위 {len(pick)}개, 확대 {2 * half}px, 초록 = YOLO 라벨 박스)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"sheet_{key}.png", dpi=130)
        plt.close(fig)

        # 전체 영상 4장
        pick4 = pick[:4]
        fig, ax = plt.subplots(1, len(pick4), figsize=(3.2 * len(pick4), 3.4))
        ax = np.atleast_1d(ax)
        for j, r in enumerate(pick4):
            ip, lp, _, _ = paths(yolo, r)
            img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            H, W = img.shape
            ax[j].imshow(img, cmap="gray")
            _, lcx, lcy, lw, lh = map(float, lp.read_text(encoding="utf-8").split()[:5])
            ax[j].add_patch(Rectangle(((lcx - lw / 2) * W, (lcy - lh / 2) * H), lw * W, lh * H,
                                      fill=False, ec="red", lw=1))
            ax[j].set_title(f"{r['image']} ({r['position']})", fontsize=7)
            ax[j].axis("off")
        fig.tight_layout()
        fig.savefig(out / f"full_{key}.png", dpi=110)
        plt.close(fig)


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", type=Path, default=ROOT / "data/yolo")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/synth_qa")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-sheets", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(a.yolo)

    with Pool(a.workers) as pool:
        res = pool.map(check_one, [(a.yolo, r) for r in rows], chunksize=32)
    keys = sorted({k for r in res for k in r}, key=lambda k: list(res[0]).index(k) if k in res[0] else 99)
    with open(a.out / "checks.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        w.writerows(res)

    L = ["# 합성 데이터 점검 (`src/08d_synth_qa.py`)", "",
         f"- 대상: 학습 풀 {sum(r['set'] == 'train' for r in rows)}장 + 시험 {sum(r['set'] != 'train' for r in rows)}장",
         f"- 변화 = |배경 − 합성| > {DIFF_EPS}. 박스 밖 비율 = 박스 밖 변화량 / 전체 변화량", ""]
    errs = [r for r in res if "error" in r]
    L += [f"- 읽기 실패: {len(errs)}장", ""]
    L += ["| 묶음 | 장수 | 라벨 1줄·클래스 0 | 발자국 ⊂ 라벨 | 경계 잘림 | 박스 밖 변화 있는 장 | 박스 밖 비율 최대 | 마스크 밖 변화 있는 장 | 최대 감쇠 p5 / 중앙 (밝기) | 최소 T 중앙 | 라벨 폭×높이 중앙 (px) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for r in res:
        if "error" in r:
            continue
        k = ("train " if r["set"] == "train" else f"{r['set']} ") + (r["position"] if r["set"] == "pos" else r["family"])
        groups.setdefault(k, []).append(r)
    bad = []
    for k in sorted(groups):
        g = groups[k]
        ok_lab = sum(r["n_label"] == 1 and r.get("label_cls") == 0 for r in g)
        gin = sum(r.get("gt_in_label", 0) for r in g)
        clip = sum(r.get("label_clipped", 0) for r in g)
        outb = [r for r in g if r["out_label_px"] > 0]
        om = [r for r in g if r.get("out_mask_px", 0) > 0]
        has_mask = any("out_mask_px" in r for r in g)
        att = [r["max_atten"] for r in g]
        L.append(f"| {k} | {len(g)} | {ok_lab} | {gin} | {clip} | {len(outb)} | {max(r['out_label_frac'] for r in g):.3f} | "
                 f"{len(om) if has_mask else '-'} | {pct(att, 5):.1f} / {pct(att, 50):.1f} | {pct([r['min_T'] for r in g], 50):.2f} | "
                 f"{pct([r.get('label_w', 0) for r in g], 50):.0f}×{pct([r.get('label_h', 0) for r in g], 50):.0f} |")
        bad += [r for r in g if r["n_label"] != 1 or not r.get("gt_in_label", 1) or r.get("label_clipped", 0)
                or r["out_label_frac"] > 0.05 or r["max_atten"] < 1]
    L += ["", f"## 확인이 필요한 영상 ({len(bad)}장)", "",
          "기준: 라벨 1줄 아님 · 발자국이 라벨 밖 · 경계 잘림 · 박스 밖 변화 5% 초과 · 박스 안 감쇠 1 미만(안 보임)", ""]
    for r in bad[:60]:
        L.append(f"- {r['image']}: 라벨 {r['n_label']}줄, 발자국⊂라벨 {r.get('gt_in_label')}, 잘림 {r.get('label_clipped')}, "
                 f"박스 밖 {r['out_label_frac']:.3f}, 최대 감쇠 {r['max_atten']}")
    if len(bad) > 60:
        L.append(f"- … 외 {len(bad) - 60}장 (checks.csv)")
    (a.out / "report.md").write_text("\n".join(L), encoding="utf-8")
    json.dump(dict(n=len(res), errors=len(errs), flagged=len(bad)), open(a.out / "result.json", "w", encoding="utf-8"))
    print("\n".join(L[:60]))

    if not a.no_sheets:
        by_img = {r["image"]: r for r in rows}
        sheets(a.yolo, list(by_img.values()), a.out, np.random.default_rng(0))


if __name__ == "__main__":
    main()
