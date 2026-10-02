"""YOLO(Ultralytics) 학습용 폴더와 목록 파일을 만든다 (Colab 업로드용 zip 포함).

입력
- work/splits.csv (04_merge_track1): 분할·hard
- work/images_clean/directional/<id>.png + work/labels/final/<id>.txt : 불량(NG) 영상
- work/images_normal/<id>.png + work/reports/normal_images.csv(accepted=1) : 가상 양품 (점을 지운 짝)
- work/images_ctrl/<id>.png : val·test 대조군 (점 유지, 다른 위치를 같은 방법으로 지움, 라벨 = 원본)

출력 work/yolo/
  images/{train,val,test}/<id>.png, <id>_ok.png   labels/... (양품은 빈 txt)
  images/{val,test}_ctrl/<id>_ctrl.png            labels/... (원본 라벨)
  train_ok{0,10,25,50,100}.txt  train 목록: 불량 전부 + 양품(불량 수 x 비율, 시드 고정 무작위)
  val.txt / val_ok.txt / val_all.txt, test.txt / test_ok.txt / test_hard.txt, val_ctrl.txt / test_ctrl.txt
  data_ok{비율}.yaml   (train = 해당 목록, val = val_all: 양품 포함이라 학습 중 검증에 과검이 반영됨)
  eval/images.csv     val·test 전 이미지: image(파일명), id, split, kind(ng/ok/ctrl), 호기·형태·라벨 출처·hard, 크기
  eval/gt.csv         val·test 정답 점(px): image, box, cx, cy, w, h, box_src(human/manual/equip/audit), hard_box
                      hard_box = 장비 색상 박스(±3px) 밖에 있는 점 = 장비가 놓친 점 (images_raw 표시로 판정)
  eval/masks/{ok,ctrl}/<id>.png  지운 영역 (ok = 점을 지운 곳, ctrl = 점이 아닌 곳을 지운 곳)  → 06_evaluate.py 채점용
  README.txt
  work/yolo.zip

같은 id의 불량본·양품·대조군은 항상 같은 분할에만 들어간다 (누수 방지, 스크립트에서 확인).
양품 비율은 정하지 않고 실험(03_augment)으로 결정한다: 0/10/25/50/100%.

사용: python src/05_build_yolo.py [--no-zip]
"""
import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OK_RATIOS = (0, 10, 25, 50, 100)   # 양품 수 = 불량 수 x 비율(%)
SEED = 0
COLAB_PATH = "/content/yolo"   # Ultralytics는 상대 path를 자기 datasets 폴더 기준으로 해석하므로 절대경로로 둔다


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def equip_rects(raw_bmp):
    """원본 영상의 색상 표시(장비 판정 박스) 연결 요소별 외접 사각형"""
    rgb = np.array(Image.open(raw_bmp).convert("RGB"))
    m = ~((rgb[..., 0] == rgb[..., 1]) & (rgb[..., 1] == rgb[..., 2]))
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return [(x, y, x + w, y + h) for x, y, w, h, _ in st[1:]]


def write_eval(work, out, splits, lists):
    """채점용 정답표·이미지표·지운 영역 마스크 (val·test만, 학습에는 쓰지 않음)"""
    ev = out / "eval"
    for k in ("ok", "ctrl"):
        (ev / "masks" / k).mkdir(parents=True, exist_ok=True)
    size = {r["id"]: (int(r["width"]), int(r["height"])) for r in read_csv(work / "index.csv")}
    # 박스 출처: 트랙 1 final_boxes (uid, 픽셀 중심)와 가장 가까운 것
    t1 = {}
    for b in read_csv(ROOT / "track1" / "final_boxes.csv"):
        t1.setdefault(b["uid"], []).append(((float(b["x1"]) + float(b["x2"])) / 2, (float(b["y1"]) + float(b["y2"])) / 2, b["src"]))
    meta = {r["id"]: r for r in splits}
    names = {}
    for key, kind in (("val", "ng"), ("val_ok", "ok"), ("val_ctrl", "ctrl"), ("test", "ng"), ("test_ok", "ok"), ("test_ctrl", "ctrl")):
        for p in lists[key]:
            names[Path(p).stem] = (key.split("_")[0], kind)
    img_rows, gt_rows, n_hard = [], [], 0
    for name, (sp, kind) in sorted(names.items()):
        i = name.removesuffix("_ok").removesuffix("_ctrl")
        r, (W, H) = meta[i], size[i]
        img_rows.append({"image": name, "id": i, "split": sp, "kind": kind, "machine": r["machine"],
                         "piece_type": r["piece_type"], "label_src": r["label_src"], "hard": r["hard"], "width": W, "height": H})
        if kind == "ok":
            src = work / "normal_masks" / f"{i}.png"
        elif kind == "ctrl":
            src = work / "ctrl_masks" / f"{i}.png"
        else:
            src = None
        if src is not None:
            shutil.copy2(src, ev / "masks" / kind / f"{i}.png")
        if kind == "ok":
            continue
        rects = equip_rects(work / "images_raw" / f"{i}.bmp")
        lines = [l.split() for l in (work / "labels" / "final" / f"{i}.txt").read_text().split("\n") if l]
        for k, l in enumerate(lines):
            cx, cy, w, h = float(l[1]) * W, float(l[2]) * H, float(l[3]) * W, float(l[4]) * H
            cand = t1.get(r["uid"], [])
            box_src = min(cand, key=lambda c: np.hypot(c[0] - cx, c[1] - cy))[2] if cand else ""
            hard = int(not any(x1 - 3 <= cx <= x2 + 3 and y1 - 3 <= cy <= y2 + 3 for x1, y1, x2, y2 in rects))
            n_hard += hard and kind == "ng" and sp == "test"
            gt_rows.append({"image": name, "box": k, "cx": round(cx, 2), "cy": round(cy, 2), "w": round(w, 2),
                            "h": round(h, 2), "box_src": box_src, "hard_box": hard})
    for fn, rows in (("images.csv", img_rows), ("gt.csv", gt_rows)):
        with open(ev / fn, "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return f"eval: 이미지 {len(img_rows)}장, 정답 점 {len(gt_rows)}개, test 장비 미검 점 {n_hard}개"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "work")
    ap.add_argument("--src", default="directional")
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()
    work = args.work.resolve()
    out = work / "yolo"
    if out.exists():
        shutil.rmtree(out)   # 이전 구성이 섞이지 않게 매번 새로 만든다

    splits = [r for r in read_csv(work / "splits.csv") if r["split"] != "excluded"]
    accepted = {r["id"] for r in read_csv(work / "reports" / "normal_images.csv") if r["accepted"] == "1"}
    lists = {k: [] for k in ("train", "train_okpool", "val", "val_ok", "test", "test_ok", "test_hard",
                             "val_ctrl", "test_ctrl")}
    where = {}   # id -> 분할 (누수 확인용)

    def put(img_src, lab_text, sub, name, key):
        (out / "images" / sub).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_src, out / "images" / sub / f"{name}.png")
        (out / "labels" / sub / f"{name}.txt").write_text(lab_text)
        lists[key].append(f"./images/{sub}/{name}.png")

    for r in splits:
        i, sp = r["id"], r["split"]
        lab = (work / "labels" / "final" / f"{i}.txt").read_text()
        put(work / "images_clean" / args.src / f"{i}.png", lab, sp, i, sp)
        where.setdefault(i, set()).add(sp)
        if sp == "test" and r["hard"] == "1":
            lists["test_hard"].append(f"./images/{sp}/{i}.png")
        if i in accepted:
            put(work / "images_normal" / f"{i}.png", "", sp, f"{i}_ok", "train_okpool" if sp == "train" else f"{sp}_ok")
            where[i].add(sp)
        ctrl = work / "images_ctrl" / f"{i}.png"
        if sp in ("val", "test") and ctrl.exists():
            put(ctrl, lab, f"{sp}_ctrl", f"{i}_ctrl", f"{sp}_ctrl")
            where[i].add(sp)
    assert all(len(v) == 1 for v in where.values()), "같은 id가 여러 분할에 들어감"

    def write_list(name, items):
        (out / f"{name}.txt").write_text("\n".join(items) + "\n")

    rng = np.random.default_rng(SEED)
    pool = list(rng.permutation(lists["train_okpool"]))   # 비율이 커져도 앞의 것을 포함하도록 한 번만 섞음
    n_ng = len(lists["train"])
    summary = []
    for ratio in OK_RATIOS:
        k = min(round(n_ng * ratio / 100), len(pool))
        write_list(f"train_ok{ratio}", lists["train"] + pool[:k])
        (out / f"data_ok{ratio}.yaml").write_text(
            f"# 불량 {n_ng}장 + 가상 양품 {k}장 (양품/불량 {ratio}%)\n"
            f"path: {COLAB_PATH}\ntrain: train_ok{ratio}.txt\nval: val_all.txt\ntest: test.txt\nnames:\n  0: foreign\n")
        summary.append(f"train_ok{ratio}: 불량 {n_ng} + 양품 {k}")
    for key in ("val", "val_ok", "test", "test_ok", "test_hard", "val_ctrl", "test_ctrl"):
        write_list(key, lists[key])
    write_list("val_all", lists["val"] + lists["val_ok"])

    summary += [f"{k}: {len(lists[k])}장" for k in ("val", "val_ok", "test", "test_ok", "test_hard", "val_ctrl", "test_ctrl")]
    summary.append(f"train 양품 후보 {len(pool)}장 (전역 게이트 통과분)")
    summary.append(write_eval(work, out, splits, lists))
    readme = ["KAMP X-ray 이물 탐지 YOLO 데이터 (05_build_yolo.py 생성)",
              "이미지: 박스 제거본(directional), 라벨: 트랙 1 최종 라벨(04_merge_track1 보정 포함), 클래스 0 = foreign",
              f"목록 파일의 ./images/... 경로는 목록 파일이 있는 이 폴더 기준. data_ok*.yaml 의 path 는 {COLAB_PATH} (Colab에서 yolo.zip을 /content 에 풀었을 때). 다른 위치면 path 만 바꿀 것",
              "평가: test(불량) / test_ok(가상 양품, 과검률) / test_hard(장비 미검) / test_ctrl(지운 흔적 반응 확인)",
              "채점: 예측 CSV(image,cx,cy,conf 픽셀 좌표) -> python 06_evaluate.py --pred <csv> --yolo <이 폴더>  (eval/ 폴더의 정답표 사용)", ""] + summary
    (out / "README.txt").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print("\n".join(summary))

    if not args.no_zip:
        z = shutil.make_archive(str(work / "yolo"), "zip", root_dir=work, base_dir="yolo")
        print(f"zip: {z} ({Path(z).stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
