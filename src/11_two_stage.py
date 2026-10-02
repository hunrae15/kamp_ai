"""M5 2단계 방식: scan_dots 후보 + 32×32 패치 CNN (문서 5 부록 4, 문서 8 4.1절).

역할: **과검 줄이기 전용.** 1단계 scan_dots 가 뽑은 후보 점마다 2단계 CNN 이 "진짜 점일 확률"을 다시 매긴다.
     후보를 규칙이 뽑으므로 재현율 상한 = scan_dots 재현율이고, 막대 밖·새 모양은 후보에 들어오지 못한다(대조 사례).

학습 (train 분할만)
- 영상: train 불량 1,458장 + train 가상 양품(`--ok-list`, 기본 train_ok100 = 1,457장)
- 양성: 정답 점 중심(라벨 박스 중심) 패치. scan_dots 가 못 뽑은 점도 넣는다
- 음성: 느슨한 scan_dots 후보(`--train-thr`, 기본 블랙햇 6·σ배수 3) 중 정답과 8px 넘게 떨어진 것
        (5~8px 는 애매해서 뺀다). 가상 양품의 후보는 전부 음성 = "점 지운 자리·막대 끝 홈" 같은 과검 재료
- 검증: val 불량 + val 양품 후보로 epoch 선택(val 손실 최소)
- 패치 정규화: 곱셈 모델에 맞춰 패치 / 패치 중앙값 − 1 (밝기가 달라도 대비는 같게)
- 증강: 90도 회전·뒤집기 8가지, ±2px 이동, 약한 가우시안 노이즈

예측 (06·09 채점 형식 CSV: image, cx, cy, conf)
- 후보 = 표준 scan_dots (B0 와 같은 후보, `--cand std`) 또는 느슨한 후보(`--cand loose`)
- conf = CNN 확률 (8가지 회전·뒤집기 평균). 임계값은 06 이 val 99.5% 로 정한다

출력: runs/m5_two_stage[_<tag>]/ model.pt, train_log.csv, config.json, preds_m5.csv, preds_synth_m5.csv
사용
  python src/11_two_stage.py                      # 학습 + 실제·합성 예측
  python src/06_evaluate.py --pred runs/m5_two_stage/preds_m5.csv --name m5 --yolo data/yolo
  python src/09_evaluate_synth.py --pred runs/m5_two_stage/preds_synth_m5.csv --metrics runs/m5_two_stage/eval_m5/metrics.json --name m5 --seen D
"""
import argparse
import csv
import json
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import dotscan

ROOT = Path(__file__).resolve().parents[1]
P = 32               # 패치 크기
PAD = 2              # 이동 증강 여유 (학습 패치는 36×36 에서 잘라낸다)
POS_R, NEG_R = 5.0, 8.0
EVAL_LISTS = ("val", "val_ok", "val_ctrl", "test", "test_ok", "test_ctrl")
SYNTH_LISTS = tuple(f"synth_fam_{f}" for f in "DLBFCT") + ("synth_G", "synth_extrap", "synth_pos", "synth_null", "synth_line")


def read_list(yolo, name):
    return [str(yolo / l.strip()) for l in (yolo / f"{name}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]


def gray(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def candidates(args):
    """(경로, 후보 모드) → (stem, [(x, y, 반응값)])"""
    path, mode = args
    g = gray(path)
    if mode == "std":
        d = dotscan.scan_dots(g)
    else:
        thr, k = mode
        d = dotscan.scan_dots(g, thr=thr, k_noise=k)
    return Path(path).stem, [(x, y, v) for v, x, y in d]


def label_centers(yolo, path):
    lp = yolo / "labels" / Path(path).parent.name / (Path(path).stem + ".txt")
    if not lp.exists():
        return []
    g = gray(path)
    H, W = g.shape
    out = []
    for l in lp.read_text(encoding="utf-8").splitlines():
        s = l.split()
        if len(s) == 5:
            out.append((float(s[1]) * W, float(s[2]) * H))
    return out


def crop(g, x, y, size):
    h = size // 2
    pad = np.pad(g, h + 1, mode="edge")
    xi, yi = int(round(x)) + h + 1, int(round(y)) + h + 1
    return pad[yi - h:yi - h + size, xi - h:xi - h + size]


def norm(p):
    p = p.astype(np.float32)
    return p / max(float(np.median(p)), 1.0) - 1.0


def build_set(yolo, paths, gt_of, train_mode, workers):
    """패치 집합 (N, 36, 36) · 라벨 · 출처"""
    with Pool(workers) as pool:
        cand = dict(pool.map(candidates, [(p, train_mode) for p in paths], chunksize=8))
    X, y, src = [], [], []
    n_pos_missed = 0
    for p in paths:
        stem = Path(p).stem
        g = gray(p)
        gts = gt_of(p)
        for gx, gy in gts:
            X.append(crop(g, gx, gy, P + 2 * PAD)); y.append(1); src.append(stem)
            if not any(np.hypot(cx - gx, cy - gy) <= POS_R for cx, cy, _ in cand[stem]):
                n_pos_missed += 1
        for cx, cy, _ in cand[stem]:
            dmin = min((np.hypot(cx - gx, cy - gy) for gx, gy in gts), default=1e9)
            if dmin > NEG_R:
                X.append(crop(g, cx, cy, P + 2 * PAD)); y.append(0); src.append(stem)
    return np.stack(X), np.array(y, np.float32), src, n_pos_missed


def make_model():
    import torch.nn as nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
    return nn.Sequential(blk(1, 16), nn.MaxPool2d(2), blk(16, 32), nn.MaxPool2d(2), blk(32, 64),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, 1))


def augment(xb, rng):
    """xb: (B, 36, 36) 원 패치 → (B, 1, 32, 32) 정규화 텐서용 배열"""
    out = np.empty((len(xb), 1, P, P), np.float32)
    for i, p in enumerate(xb):
        dx, dy = rng.integers(0, 2 * PAD + 1, 2)
        q = norm(p[dy:dy + P, dx:dx + P])
        q = np.rot90(q, rng.integers(4))
        if rng.random() < 0.5:
            q = q[:, ::-1]
        q = q + rng.normal(0, 0.01, q.shape).astype(np.float32)
        out[i, 0] = q
    return out


def center(xb):
    return np.stack([norm(p[PAD:PAD + P, PAD:PAD + P]) for p in xb])[:, None].astype(np.float32)


def tta_prob(model, xb):
    """xb: (B, 1, 32, 32) → 8가지 회전·뒤집기 평균 확률"""
    import torch
    with torch.no_grad():
        t = torch.from_numpy(np.ascontiguousarray(xb))
        acc = 0
        for k in range(4):
            r = torch.rot90(t, k, (2, 3))
            acc = acc + torch.sigmoid(model(r)) + torch.sigmoid(model(torch.flip(r, (3,))))
        return (acc / 8).squeeze(1).numpy()


def train(Xtr, ytr, Xva, yva, epochs, seed, out):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    pos_w = torch.tensor(float((ytr == 0).sum() / max((ytr == 1).sum(), 1)))
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xva_c = torch.from_numpy(center(Xva))
    yva_t = torch.from_numpy(yva)
    best, log = (1e9, None), []
    for ep in range(1, epochs + 1):
        model.train()
        idx = rng.permutation(len(Xtr))
        tl = 0.0
        for b in range(0, len(idx), 256):
            j = idx[b:b + 256]
            xb = torch.from_numpy(augment(Xtr[j], rng))
            yb = torch.from_numpy(ytr[j])
            loss = lossf(model(xb).squeeze(1), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(loss) * len(j)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(lossf(model(Xva_c).squeeze(1), yva_t))
        pv = tta_prob(model, center(Xva))
        # val 음성 중 최고 양성 확률 아래로 떨어지는 양성 비율 = 과검 0 에서의 재현율(참고)
        log.append(dict(epoch=ep, train_loss=tl / len(idx), val_loss=vl,
                        val_pos_p05=float(np.percentile(pv[yva == 1], 5)),
                        val_neg_p99=float(np.percentile(pv[yva == 0], 99))))
        print(f"epoch {ep:2d}  train {tl / len(idx):.4f}  val {vl:.4f}  "
              f"양성 p5 {log[-1]['val_pos_p05']:.3f}  음성 p99 {log[-1]['val_neg_p99']:.3f}", flush=True)
        if vl < best[0]:
            best = (vl, ep)
            torch.save(model.state_dict(), out / "model.pt")
    with open(out / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader(); w.writerows(log)
    model.load_state_dict(torch.load(out / "model.pt"))
    model.eval()
    return model, best[1]


def predict(model, yolo, lists, cand_mode, out_csv, workers):
    paths = [p for k in lists for p in read_list(yolo, k)]
    with Pool(workers) as pool:
        cand = dict(pool.map(candidates, [(p, cand_mode) for p in paths], chunksize=8))
    n = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["image", "cx", "cy", "conf", "stage1"])
        for p in paths:
            stem = Path(p).stem
            c = cand[stem]
            if not c:
                continue
            g = gray(p)
            xb = np.stack([norm(crop(g, x, y, P)) for x, y, _ in c])[:, None].astype(np.float32)
            pr = tta_prob(model, xb)
            for (x, y, v), q in zip(c, pr):
                w.writerow([stem, f"{x:.2f}", f"{y:.2f}", f"{q:.5f}", f"{v:.3f}"])
                n += 1
    print(f"{len(paths)}장, 후보 {n}개 → {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", type=Path, default=ROOT / "data/yolo")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/m5_two_stage")
    ap.add_argument("--ok-list", default="train_ok100", help="학습 영상 목록 (불량 + 가상 양품)")
    ap.add_argument("--train-thr", type=float, nargs=2, default=(6.0, 3.0), metavar=("THR", "K"),
                    help="학습 음성 후보용 느슨한 scan_dots (블랙햇 하한, 노이즈 σ 배수)")
    ap.add_argument("--cand", choices=("std", "loose"), default="std", help="예측 후보: std = B0 와 같은 후보")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-synth", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, a.workers))
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    loose = tuple(a.train_thr)
    cand_mode = "std" if a.cand == "std" else loose

    tr_paths = read_list(a.yolo, a.ok_list)
    Xtr, ytr, _, miss_tr = build_set(a.yolo, tr_paths, lambda p: label_centers(a.yolo, p), loose, a.workers)
    gt_eval = {}
    with open(a.yolo / "eval/gt.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            gt_eval.setdefault(r["image"], []).append((float(r["cx"]), float(r["cy"])))
    va_paths = read_list(a.yolo, "val") + read_list(a.yolo, "val_ok")
    Xva, yva, _, miss_va = build_set(a.yolo, va_paths, lambda p: gt_eval.get(Path(p).stem, []), loose, a.workers)
    info = dict(train_images=len(tr_paths), train_pos=int(ytr.sum()), train_neg=int((ytr == 0).sum()),
                train_pos_not_in_loose_cand=miss_tr, val_pos=int(yva.sum()), val_neg=int((yva == 0).sum()),
                val_pos_not_in_loose_cand=miss_va)
    print(info, flush=True)

    model, best_ep = train(Xtr, ytr, Xva, yva, a.epochs, a.seed, a.out)
    cfg = dict(vars(a), yolo=str(a.yolo), out=str(a.out), best_epoch=best_ep, patch=P, **info,
               torch=torch.__version__, minutes_train=round((time.time() - t0) / 60, 1))
    predict(model, a.yolo, EVAL_LISTS, cand_mode, a.out / "preds_m5.csv", a.workers)
    if not a.no_synth:
        predict(model, a.yolo, SYNTH_LISTS, cand_mode, a.out / "preds_synth_m5.csv", a.workers)
    cfg["minutes_total"] = round((time.time() - t0) / 60, 1)
    (a.out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(cfg)


if __name__ == "__main__":
    main()
