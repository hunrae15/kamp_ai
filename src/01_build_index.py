"""원본 xray 폴더를 읽어 작업 폴더(work/)를 만든다.

- 원본은 읽기만 하고 절대 수정하지 않는다.
- 원본 BMP를 md5 기준으로 중복 제거한 뒤 ASCII 파일명(호기 접두어 포함)으로 복사한다.
- 세 위치의 YOLO 라벨(official/test1/openlabeling)을 새 파일명으로 복사한다.
- 새 파일명 <-> 원본 경로 대응과 메타데이터를 index.csv에 기록한다.

사용: python src/01_build_index.py [--raw xray/dataset] [--out work]
"""
import argparse
import csv
import hashlib
import re
import shutil
import unicodedata
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
XRAY_DIR = "test1/yolov3/X선이물검출기(06.23_09.22)"
LABEL_SETS = {
    "official": "라벨링 6종 세트/labels",
    "test1": "test1/yolov3/labels",
    "openlabeling": "OpenLabeling-master/main/output/YOLO_darknet",
}
# 원본 파일명 예: 002_20200826_023155(3).bmp  -> 접두어, 촬영일, 촬영시각, 연번
NAME_RE = re.compile(r"^(\d{3})_(\d{8})_(\d{6})\((\d+)\)$")
MACHINE_RE = re.compile(r"^(\d)호기")
FOLDER_RE = re.compile(r"^SN(\d+)_(\d{8})_NgImage$")


def nfc(s):
    # macOS는 한글 경로를 NFD로 돌려주므로 비교 전 NFC로 통일
    return unicodedata.normalize("NFC", s)


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def scan_raw(raw):
    """원본 BMP를 모두 읽어 레코드 목록을 만든다."""
    recs = []
    for p in sorted((raw / XRAY_DIR).glob("*/*/*.bmp")):
        machine_dir, date_dir = nfc(p.parent.parent.name), nfc(p.parent.name)
        m_mach, m_folder, m_name = MACHINE_RE.match(machine_dir), FOLDER_RE.match(date_dir), NAME_RE.match(nfc(p.stem))
        if not (m_mach and m_folder and m_name):
            raise ValueError(f"예상과 다른 경로/파일명: {p}")
        prefix, fdate, ftime, seq = m_name.groups()
        recs.append({
            "path": p,
            "stem": nfc(p.stem),
            "machine": int(m_mach.group(1)),
            "serial": m_folder.group(1),
            "folder_date": m_folder.group(2),
            "prefix": prefix,
            "file_date": fdate,
            "capture_time": ftime,
            "seq": int(seq),
            "md5": md5(p),
        })
    return recs


def dedupe(recs):
    """같은 내용(md5)의 파일을 하나로 묶는다. 대표본은 폴더 일자 == 촬영일인 것을 우선."""
    groups = defaultdict(list)
    for r in recs:
        groups[(r["machine"], r["md5"])].append(r)
    uniq = []
    for g in groups.values():
        g.sort(key=lambda r: (r["folder_date"] != r["file_date"], str(r["path"])))
        rep = dict(g[0])
        rep["copies"] = g
        uniq.append(rep)
    uniq.sort(key=lambda r: (r["machine"], r["file_date"], r["capture_time"], r["seq"]))
    return uniq


def new_id(r):
    return f"m{r['machine']}_{r['prefix']}_{r['file_date']}_{r['capture_time']}_{r['seq']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "xray/dataset")
    ap.add_argument("--out", type=Path, default=ROOT / "work")
    args = ap.parse_args()
    raw, out = args.raw.resolve(), args.out.resolve()

    recs = scan_raw(raw)
    uniq = dedupe(recs)
    ids = [new_id(r) for r in uniq]
    assert len(set(ids)) == len(ids), "새 파일명이 중복됨"

    # 원본 파일명(stem) -> 고유 이미지 목록. 1·2호기는 접두어가 같아 동명 이미지가 있을 수 있다.
    by_stem = defaultdict(list)
    for r, i in zip(uniq, ids):
        r["id"] = i
        by_stem[r["stem"]].append(r)

    img_dir = out / "images_raw"
    img_dir.mkdir(parents=True, exist_ok=True)
    for r in uniq:
        dst = img_dir / f"{r['id']}.bmp"
        if not dst.exists():
            shutil.copy2(r["path"], dst)
        with Image.open(dst) as im:
            r["width"], r["height"] = im.size

    # 라벨 복사: 원본 파일명으로 이미지를 찾고, 동명 이미지가 여러 개면 모호하므로 건너뛰고 기록
    label_issues = []
    for set_name, rel in LABEL_SETS.items():
        dst_dir = out / "labels" / set_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for t in sorted((raw / rel).glob("*.txt")):
            cands = by_stem.get(nfc(t.stem), [])
            if len(cands) != 1:
                label_issues.append((set_name, t.name, "no_image" if not cands else "ambiguous"))
                continue
            r = cands[0]
            shutil.copy2(t, dst_dir / f"{r['id']}.txt")
            n = sum(1 for line in t.read_text().splitlines() if line.strip())
            r[f"n_boxes_{set_name}"] = n

    rows = []
    for r in uniq:
        rows.append({
            "id": r["id"],
            "machine": r["machine"],
            "serial": r["serial"],
            "file_date": r["file_date"],
            "capture_time": r["capture_time"],
            "seq": r["seq"],
            "orig_prefix": r["prefix"],
            "orig_stem": r["stem"],
            "width": r["width"],
            "height": r["height"],
            "md5": r["md5"],
            "n_copies": len(r["copies"]),
            "orig_paths": " | ".join(nfc(str(c["path"].relative_to(raw))) for c in r["copies"]),
            **{f"n_boxes_{s}": r.get(f"n_boxes_{s}", "") for s in LABEL_SETS},
        })
    with open(out / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "label_issues.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label_set", "file", "issue"])
        w.writerows(label_issues)

    print(f"원본 BMP {len(recs)}장 -> 고유 {len(uniq)}장 (중복 {len(recs) - len(uniq)}장 제거)")
    for m in (1, 2, 3):
        sub = [r for r in uniq if r["machine"] == m]
        lab = sum(1 for r in sub if r.get("n_boxes_official"))
        print(f"  {m}호기: 고유 {len(sub)}장, official 라벨 {lab}장")
    for s in LABEL_SETS:
        n = len(list((out / "labels" / s).glob("*.txt")))
        print(f"라벨 {s}: {n}개 복사")
    print(f"라벨 매칭 문제 {len(label_issues)}건 -> label_issues.csv")
    print(f"출력: {out}")


if __name__ == "__main__":
    main()
