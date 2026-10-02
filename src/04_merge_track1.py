"""트랙 1(Colab 파이프라인)의 최종 라벨·분할을 로컬 작업 폴더(work/)의 id 체계로 옮긴다.

트랙 1은 이미지 2,427장(이상 영상 105장 제외), 라벨 4,501박스(수작업 > 사람 > 장비 기반 자동 + 라벨 감사),
호기×생산일 묶음 층화 분할, hard test(장비 미검 이미지)를 확정해 두었다.
이미지는 로컬의 박스 제거본(directional)을 쓰고, 라벨·분할만 md5로 매칭해 가져온다.

입력: track1/final_index.csv, track1/final_boxes.csv, track1/hard_test.txt, work/index.csv
출력:
  work/labels/final/{id}.txt   YOLO 라벨 (class 0, 정규화 cx cy w h)
  work/splits.csv              로컬 2,532장 전부: id, uid, machine, split(train/val/test/excluded), hard, piece_type, label_src, n_boxes
  work/reports/merge_track1.txt  매칭 요약
옵션 --check-dots: 로컬 directional 이미지에서 scan_dots 점 개수가 라벨 수와 맞는지 확인

사용: python src/04_merge_track1.py [--check-dots]
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CORNER_PX = 20   # 이미지 모서리 이 거리 안의 박스는 장비의 모서리 표시 마크 (제품 밖, 이물 아님)
# 로컬 점 확인(--check-dots)에서 찾아 육안으로 확정한 라벨 위치 보정: uid -> [(옛 중심 px, 새 중심 px)]
SNAP_FIX = {
    "M3_001_20200706_123437(4)": [((360, 170), (366, 170))],   # 장비 자동 라벨이 실제 점에서 6px 왼쪽
}


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "work")
    ap.add_argument("--track1", type=Path, default=ROOT / "track1")
    ap.add_argument("--check-dots", action="store_true")
    args = ap.parse_args()
    work, t1 = args.work.resolve(), args.track1.resolve()

    local = read_csv(work / "index.csv")
    final = read_csv(t1 / "final_index.csv")
    boxes = read_csv(t1 / "final_boxes.csv")
    hard_uids = {Path(l.strip()).stem for l in (t1 / "hard_test.txt").read_text().splitlines() if l.strip()}

    by_md5 = {r["md5"]: r for r in local}
    assert len(by_md5) == len(local), "로컬 index.csv에 md5 중복"
    uid2id, log = {}, []
    for f in final:
        r = by_md5.get(f["md5"])
        assert r is not None, f"로컬에 없는 트랙 1 이미지: {f['uid']}"
        assert (int(r["width"]), int(r["height"])) == (int(f["width"]), int(f["height"])), f"크기 불일치: {f['uid']}"
        assert r["machine"] == f["machine"], f"호기 불일치: {f['uid']}"
        uid2id[f["uid"]] = r["id"]
    assert len(set(uid2id.values())) == len(final)

    # hard 표시가 목록 파일과 같은지
    hard_idx = {f["uid"] for f in final if f["hard"] == "1"}
    assert hard_idx == hard_uids, f"hard 불일치: {hard_idx ^ hard_uids}"

    # 라벨 쓰기
    size = {f["uid"]: (int(f["width"]), int(f["height"])) for f in final}
    per_img, fixes = defaultdict(list), []
    for b in boxes:
        W, H = size[b["uid"]]
        x, y = float(b["cx"]) * W, float(b["cy"]) * H
        if min(x, W - x) < CORNER_PX and min(y, H - y) < CORNER_PX:
            fixes.append(f"모서리 표시 박스 제거 {b['uid']} ({x:.0f},{y:.0f}) 출처 {b['src']}")
            continue
        for (ox, oy), (nx, ny) in SNAP_FIX.get(b["uid"], []):
            if np.hypot(x - ox, y - oy) <= 2:
                b = dict(b, cx=nx / W, cy=ny / H)
                fixes.append(f"라벨 위치 보정 {b['uid']} ({ox},{oy}) -> ({nx},{ny})")
        per_img[b["uid"]].append(b)
    n_fixed = defaultdict(int)
    for f in final:
        n_fixed[f["uid"]] = len(per_img.get(f["uid"], []))
    out_lab = work / "labels" / "final"
    out_lab.mkdir(parents=True, exist_ok=True)
    for old in out_lab.glob("*.txt"):
        old.unlink()
    n_box = 0
    for f in final:
        bs = per_img.get(f["uid"], [])
        assert len(bs) in (1, 3), f"점 개수 규격(1·3개) 밖: {f['uid']} {len(bs)}"
        lines = [f"0 {float(b['cx']):.6f} {float(b['cy']):.6f} {float(b['w']):.6f} {float(b['h']):.6f}" for b in bs]
        (out_lab / f"{uid2id[f['uid']]}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_box += len(bs)

    # 분할표 (로컬 2,532장 전부, 트랙 1에 없는 105장은 excluded)
    fin_by_id = {uid2id[f["uid"]]: f for f in final}
    rows = []
    for r in local:
        f = fin_by_id.get(r["id"])
        rows.append({
            "id": r["id"], "uid": f["uid"] if f else "", "machine": r["machine"],
            "split": f["split"] if f else "excluded", "hard": f["hard"] if f else "0",
            "piece_type": {1: "one", 3: "three"}[n_fixed[f["uid"]]] if f else "",
            "label_src": f["label_src"] if f else "", "n_boxes": n_fixed[f["uid"]] if f else 0,
        })
    with open(work / "splits.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    kept = [x for x in rows if x["split"] != "excluded"]
    log.append(f"매칭 {len(uid2id)}/{len(final)}장 (md5·크기·호기 일치), 제외 {len(rows) - len(kept)}장")
    log.append(f"라벨 {n_box}박스 -> {out_lab} (트랙 1 {len(boxes)}박스에서 보정 {len(fixes)}건)")
    log += [f"  {s}" for s in fixes]
    changed = [f["uid"] for f in final if n_fixed[f["uid"]] != int(f["n_boxes"])]
    log.append(f"  점 개수가 바뀐 이미지 {len(changed)}장 (형태 3개형 -> 1개형)")
    log.append(f"박스 출처 {dict(Counter(b['src'] for b in boxes))}")
    for sp in ("train", "val", "test"):
        sub = [x for x in kept if x["split"] == sp]
        log.append(f"{sp:5s} {len(sub):4d}장 {sum(int(x['n_boxes']) for x in sub):4d}박스  호기 "
                   f"{dict(sorted(Counter(x['machine'] for x in sub).items()))}  hard {sum(x['hard'] == '1' for x in sub)}")
    ex = [x for x in rows if x["split"] == "excluded"]
    log.append(f"제외 영상 호기 {dict(Counter(x['machine'] for x in ex))}")

    if args.check_dots:
        import dotscan
        ok, bad = 0, []
        for x in kept:
            g = np.array(Image.open(work / "images_clean" / "directional" / f"{x['id']}.png"))
            H, W = g.shape
            dots = dotscan.scan_dots(g)
            labs = [list(map(float, l.split()[1:3])) for l in (out_lab / f"{x['id']}.txt").read_text().split("\n") if l]
            # 라벨마다 5px 안에 점이 있는지, 라벨 없는 점이 있는지
            miss = sum(all(np.hypot(cx * W - dx, cy * H - dy) > 5 for _, dx, dy in dots) for cx, cy in labs)
            extra = sum(all(np.hypot(cx * W - dx, cy * H - dy) > 12 for cx, cy in labs) for _, dx, dy in dots)
            if miss or extra:
                bad.append((x["id"], x["machine"], len(labs), len(dots), miss, extra))
            else:
                ok += 1
        log.append(f"scan_dots 확인(directional): 라벨-점 완전 일치 {ok}/{len(kept)}장")
        for b in bad[:30]:
            log.append(f"  불일치 {b[0]} 호기{b[1]} 라벨{b[2]} 점{b[3]} 라벨근처점없음{b[4]} 라벨없는점{b[5]}")
        if len(bad) > 30:
            log.append(f"  ... 외 {len(bad) - 30}장")

    (work / "reports").mkdir(exist_ok=True)
    (work / "reports" / "merge_track1.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    main()
