"""위치 지름길 분석: 같은 합성 점(D)을 놓는 자리만 바꿨을 때 모델 확신도가 어떻게 달라지는가 (문서 8 10.3절 보강).

재료 (새 추론 없음)
- 합성 예측 CSV (09 --predict-yolo 결과, conf ≥ 0.001 전부): pos_* 4자리 + fam_D(제품 위 무작위)
- 06 채점 결과: per_gt.csv (실제 test 점 최고 conf), per_image.csv (test 양품 이미지 점수 = 과검 기준)

물체 확신도 = 이물 마스크(3px 확장) 안 예측 conf 의 최댓값 (없으면 0). 09 와 같은 맞춤 규칙이며 임계값을 걸지 않는다.

출력 (runs/position_shortcut_<name>/)
- summary.md     위치별 확신도 분포, 임계값별 재현율 · 과검률
- conf_by_position.png   위치별 확신도 분포 (+ 실제 점, 양품 점수)
- sweep.png      임계값을 내릴 때 위치별 재현율과 실제 양품 과검률
- cases_<위치>.png  잡힌 것 / 놓친 것 사례 (확대 + 전체 영상 위치)

사용: python src/10_position_shortcut.py --pred runs/preds_synth_yolo_ok25.csv --eval runs/eval_yolo_ok25 --name yolo_ok25
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DILATE = 3
GROUPS = [("pos", "bar_end", "막대 끝 (원래 점 자리)"), ("pos", "bar_body", "막대 몸통"),
          ("fam", "product", "제품 위 무작위 (fam_D)"), ("pos", "edge", "제품 가장자리"), ("pos", "air", "공기 (제품 밖)")]
SWEEP = [0.733, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]


def read(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def object_conf(yolo, pred_csv):
    ev = yolo / "eval_synth"
    gt = {r["image"]: r for r in read(ev / "gt.csv")
          if (r["set"] == "pos") or (r["set"] == "fam" and r["family"] == "D")}
    preds = defaultdict(list)
    for p in read(pred_csv):
        if p["image"] in gt:
            preds[p["image"]].append((float(p["cx"]), float(p["cy"]), float(p["conf"])))
    ker = np.ones((2 * DILATE + 1,) * 2, np.uint8)
    rows = []
    for img, g in gt.items():
        m = cv2.imread(str(ev / "masks" / f"{img}.png"), cv2.IMREAD_GRAYSCALE) > 0
        md = cv2.dilate(m.astype(np.uint8), ker).astype(bool)
        H, W = m.shape
        inside = [c for x, y, c in preds[img]
                  if md[min(max(int(round(y)), 0), H - 1), min(max(int(round(x)), 0), W - 1)]]
        rows.append(dict(g, conf=max(inside) if inside else 0.0))
    return rows


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * (c - h), 100 * (c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True, help="합성 세트 예측 CSV (conf ≥ 0.001)")
    ap.add_argument("--eval", type=Path, required=True, help="06 채점 폴더 (per_gt.csv, per_image.csv, metrics.json)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--yolo", type=Path, default=ROOT / "data/yolo")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or ROOT / "runs" / f"position_shortcut_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    thr = json.loads((a.eval / "metrics.json").read_text(encoding="utf-8"))["val 99.5% 임계값"]["thr"]
    sweep = [thr] + [t for t in SWEEP[1:] if t < thr]

    rows = object_conf(a.yolo, a.pred)
    by = {lab: np.array([r["conf"] for r in rows if r["set"] == s and r["position"] == p]) for s, p, lab in GROUPS}
    real = np.array([float(r["best_conf"]) for r in read(a.eval / "per_gt.csv") if r["image"] in
                     {i["image"] for i in read(a.eval / "per_image.csv") if i["split"] == "test" and i["kind"] == "ng"}])
    ok = np.array([max(float(r["score"]), 0.0) if r["score"] not in ("", "-inf") else 0.0
                   for r in read(a.eval / "per_image.csv") if r["split"] == "test" and r["kind"] == "ok"])

    L = [f"# 위치 지름길 분석: {a.name}", "",
         f"- 합성 예측: `{a.pred.as_posix()}` · 실제 채점: `{a.eval.as_posix()}` · val 99.5% 임계값 = {thr:.5f}",
         "- 같은 D 합성기(크기·대비 분포 동일)로 만든 점을 놓는 자리만 바꿨다. 물체 확신도 = 마스크(3px 확장) 안 최고 conf", "",
         "## 위치별 확신도", "",
         "| 위치 | n | 확신도 0 (아무 예측 없음) | 중앙값 | p75 | p90 | 임계값 이상 |", "|---|---|---|---|---|---|---|"]
    for lab, v in list(by.items()) + [("실제 test 점 (참고)", real)]:
        L.append(f"| {lab} | {len(v)} | {(v <= 0).sum()} ({100 * (v <= 0).mean():.0f}%) | {np.median(v):.3f} | "
                 f"{np.percentile(v, 75):.3f} | {np.percentile(v, 90):.3f} | {100 * (v >= thr).mean():.1f}% |")
    L += ["", "## 임계값을 내리면 (재현율 [95% CI] · 실제 test 양품 과검률)", "",
          "| 임계값 | " + " | ".join(by) + " | 실제 test 점 | **test 양품 과검률** |",
          "|---" * (len(by) + 3) + "|"]
    for t in sweep:
        cells = []
        for v in list(by.values()) + [real]:
            p, lo, hi = wilson(int((v >= t).sum()), len(v))
            cells.append(f"{p:.1f}% [{lo:.0f}, {hi:.0f}]")
        p, lo, hi = wilson(int((ok >= t).sum()), len(ok))
        L.append(f"| {t:.3f}{' (val 기준)' if t == thr else ''} | " + " | ".join(cells) + f" | **{p:.1f}%** ({int((ok >= t).sum())}/{len(ok)}) |")
    L += ["", "- 임계값을 내린 행은 규칙(val 99.5%) 밖의 **참고값**이다. test를 보고 임계값을 고르는 데 쓰지 않는다.",
          "- 양품 과검률은 실제 test 가상 양품(560장) 기준이다."]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(out / "object_conf.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "set", "position", "machine", "size", "mu", "conf"])
        for r in rows:
            w.writerow([r["image"], r["set"], r["position"], r["machine"], r["size"], r["mu"], f"{r['conf']:.5f}"])
    print("\n".join(L))

    figures(a.yolo, rows, by, real, ok, thr, sweep, out)


def figures(yolo, rows, by, real, ok, thr, sweep, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    rng = np.random.default_rng(0)

    # 1. 위치별 확신도 분포
    data = [("실제 test 점", real)] + list(by.items()) + [("실제 test 양품\n(이미지 최고점)", ok)]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (lab, v) in enumerate(data):
        x = i + rng.uniform(-0.28, 0.28, len(v))
        col = "#2a7" if i == 0 else ("#999" if i == len(data) - 1 else "#36c")
        ax.scatter(x, v, s=6, alpha=0.5, color=col, lw=0)
        ax.plot([i - 0.32, i + 0.32], [np.median(v)] * 2, color="k", lw=1.5)
        ax.text(i, 1.02, f"{100 * (v >= thr).mean():.0f}%", ha="center", fontsize=8)
    ax.axhline(thr, color="crimson", ls="--", lw=1)
    ax.text(len(data) - 0.5, thr + 0.01, f"val 임계값 {thr:.3f}", color="crimson", ha="right", fontsize=8)
    ax.set_xticks(range(len(data)))
    ax.set_xticklabels([d[0] for d in data], fontsize=8)
    ax.set_ylim(-0.03, 1.08)
    ax.set_ylabel("확신도 (마스크 안 최고 conf)")
    ax.set_title("같은 합성 점, 놓는 자리만 다르다 (위 숫자 = 임계값 이상 비율, 0 = 아무 예측 없음)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "conf_by_position.png", dpi=150)
    plt.close(fig)

    # 2. 임계값 내리기
    ts = np.linspace(0.05, 0.9, 86)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for lab, v in by.items():
        ax.plot(ts, [100 * (v >= t).mean() for t in ts], label=lab)
    ax.plot(ts, [100 * (real >= t).mean() for t in ts], color="#2a7", lw=2, label="실제 test 점")
    ax.plot(ts, [100 * (ok >= t).mean() for t in ts], color="k", ls=":", lw=2, label="실제 test 양품 과검률")
    ax.axvline(thr, color="crimson", ls="--", lw=1)
    ax.set_xlabel("임계값")
    ax.set_ylabel("%")
    ax.invert_xaxis()
    ax.legend(fontsize=7, loc="center left")
    ax.set_title("임계값을 내릴 때 위치별 재현율과 과검률 (참고, 규칙 밖)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "sweep.png", dpi=150)
    plt.close(fig)

    # 3. 사례: 위치별 잡힌 것 4 · 놓친 것 4 (놓친 것은 확신도 높은 순 = 아깝게 놓친 것부터)
    for s, p, lab in GROUPS[1:4]:
        g = [r for r in rows if r["set"] == s and r["position"] == p]
        hit = sorted([r for r in g if r["conf"] >= thr], key=lambda r: -r["conf"])[:4]
        miss = sorted([r for r in g if r["conf"] < thr], key=lambda r: -r["conf"])
        miss = miss[:2] + [miss[i] for i in rng.choice(np.arange(2, len(miss)), min(2, max(len(miss) - 2, 0)), replace=False)] if len(miss) > 2 else miss
        pick = [("잡힘", r) for r in hit] + [("놓침", r) for r in miss]
        if not pick:
            continue
        fig, ax = plt.subplots(2, len(pick), figsize=(1.9 * len(pick), 4.2))
        ax = np.atleast_2d(ax).reshape(2, -1)
        for j, (tag, r) in enumerate(pick):
            img = cv2.imread(str(yolo / "images/synth_test" / f"{r['image']}.png"), cv2.IMREAD_GRAYSCALE)
            cx, cy = float(r["cx"]), float(r["cy"])
            h = 20
            pad = np.pad(img, h, mode="edge")
            c = pad[int(round(cy)):int(round(cy)) + 2 * h, int(round(cx)):int(round(cx)) + 2 * h]
            ax[0, j].imshow(c, cmap="gray")
            ax[0, j].set_title(f"{tag} conf {r['conf']:.2f}\n{r['image']}", fontsize=6,
                               color="green" if tag == "잡힘" else "crimson")
            ax[1, j].imshow(img, cmap="gray")
            ax[1, j].add_patch(Rectangle((cx - 8, cy - 8), 16, 16, fill=False, ec="red", lw=1))
            for k in range(2):
                ax[k, j].axis("off")
        fig.suptitle(f"{lab}: 잡힌 것(확신도 높은 순) / 놓친 것(아깝게 놓친 2 + 무작위 2), 임계값 {thr:.3f}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"cases_{p if s == 'pos' else 'fam_D'}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
