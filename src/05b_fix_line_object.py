"""선 모양 이물 1장(m2_002_20200915_215738_0)의 라벨·가상 양품·대조군을 선 전체 기준으로 고친다.

이 영상은 시험편(막대 + 점)이 아닌 실제 제품에 휘어진 선(약 2px x 50px)이 걸린 유일한 영상이다
(전체 2,427장 중 막대가 없는 영상은 이것뿐). 장비 색상 박스는 선의 아래 끝 10x10만 표시했고,
트랙 1 자동 라벨이 그대로 쓰여서
- 정답 박스가 선의 아래 끝만 덮고 (선 중심을 찾은 예측이 5px 기준에서 미탐 처리됨),
- 03_make_normal이 박스 안만 지워 가상 양품에 선 윗부분이 남았다 (이물 있는 영상이 양품으로 채점됨).
scan_dots(둥근 점 전용)는 이 선을 잡지 못해 --check-dots·양품 게이트에서도 걸리지 않았다.

처리 (05_build_yolo.py 다음에 실행)
1) 불량 영상의 탐색 영역 ROI에서 5x5 블랙햇으로 선을 잘라내고 03_make_normal.add_halo로 테두리를 넓힌다.
2) 라벨 = 선 + 1px 박스 (수작업 보정, box_src·label_src = manual). 형태(piece_type) = product (실제 제품).
3) 가상 양품 = 선 마스크 전체를 03_make_normal.fill_dots로 지움, 대조군 = 같은 선 모양을 옮겨 지움 (make_ctrl).
4) <yolo>/labels, images/val*, eval/masks, eval/gt.csv, eval/images.csv 를 고친다.
5) --work 폴더(기본 work/, meta.zip의 meta/ 도 같은 구성)가 있으면 그 안의 labels/final, normal_masks, ctrl_masks,
   images_normal, images_ctrl, splits.csv 중 있는 것도 맞추고 reports/fix_line_object.txt 를 남긴다.
같은 입력이면 결과가 같으므로 여러 번 실행해도 된다.

사용: python src/05b_fix_line_object.py [--yolo work/yolo] [--work work] [--check out.png]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
_spec = importlib.util.spec_from_file_location("mk", Path(__file__).with_name("03_make_normal.py"))
mk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mk)

ID = "m2_002_20200915_215738_0"
MD5 = "a2d5723f00e6e361268f8018bbff0e22"
ROI = (255, 105, 285, 170)    # x0, y0, x1, y1: 선 전체를 포함하는 탐색 영역 (블랙햇 지도로 확인)
EQUIP = (263, 150, 273, 160)  # 장비 색상 박스 = 원래 라벨 (트랙 1 final_boxes.csv)


def line_mask(clean):
    """ROI 안 5x5 블랙햇 후보 중 세로로 가장 긴 성분(3x3으로 이어 봄)을 선으로 보고 테두리를 넓힌다."""
    bh9, bh5 = mk.blackhat(clean), mk.blackhat(clean, mk.SHAPE_SIZE)
    x0, y0, x1, y1 = ROI
    roi = np.zeros(clean.shape, bool)
    roi[y0:y1, x0:x1] = True
    sigma = mk.local_sigma(bh9, ROI, roi)
    cand = np.zeros(clean.shape, np.uint8)
    cand[y0:y1, x0:x1] = bh5[y0:y1, x0:x1] >= max(0.3 * bh5[y0:y1, x0:x1].max(), 3 * sigma)
    _, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(cand, np.ones((3, 3), np.uint8)), connectivity=8)
    core = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_HEIGHT]))) & (cand > 0)
    return core, mk.add_halo(core, bh5, sigma)


def edit_csv(path, fn):
    text = path.read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in text else "\n"   # 05_build_yolo(csv 모듈)는 CRLF로 쓴다. 원래 줄끝 유지
    lines = text.splitlines()
    new = [fn(ln.split(",")) for ln in lines]
    path.write_bytes((eol.join(new) + (eol if text.endswith("\n") else "")).encode("utf-8"))
    return sum(a != b for a, b in zip(lines, new))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", type=Path, default=ROOT / "work" / "yolo")
    ap.add_argument("--work", type=Path, default=ROOT / "work", help="작업 폴더 (meta.zip을 푼 meta/ 도 가능)")
    ap.add_argument("--check", type=Path, default=None, help="확인 그림 (불량 | 양품 | 대조군 | 마스크)")
    a = ap.parse_args()
    y = a.yolo
    clean = np.array(Image.open(y / "images" / "val" / f"{ID}.png"))
    h, w = clean.shape
    core, mask = line_mask(clean)
    ys, xs = np.where(core)
    bx0, by0, bx1, by1 = xs.min() - 1, ys.min() - 1, xs.max() + 2, ys.max() + 2
    cx, cy, bw, bh = (bx0 + bx1) / 2, (by0 + by1) / 2, bx1 - bx0, by1 - by0

    seed = int(MD5[:8], 16) + 2   # 03_make_normal과 같은 시드 규칙
    normal = mk.fill_dots(clean, mask, seed)
    marker = np.zeros(clean.shape, bool)   # 원본 BMP 없이 장비 박스 테두리를 좌표로 복원 (대조군이 피할 곳)
    x0, y0, x1, y1 = EQUIP
    marker[y0 - 2:y1 + 2, x0 - 2:x1 + 2] = True
    marker[y0:y1, x0:x1] = False
    ctrl_img, ctrl = mk.make_ctrl(clean, mask, marker, seed + 1)
    assert ctrl_img is not None, "대조군 위치를 찾지 못함"
    assert (normal[~mask] == clean[~mask]).all() and (ctrl_img[~ctrl] == clean[~ctrl]).all()
    near = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    print(f"선 {core.sum()}px (마스크 {mask.sum()}px), 박스 ({cx},{cy}) {bw}x{bh}, "
          f"지운 자리 블랙햇 {mk.blackhat(clean)[near].max():.0f} -> {mk.blackhat(normal)[near].max():.0f}")

    Image.fromarray(normal).save(y / "images" / "val" / f"{ID}_ok.png")
    Image.fromarray(ctrl_img).save(y / "images" / "val_ctrl" / f"{ID}_ctrl.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(y / "eval" / "masks" / "ok" / f"{ID}.png")
    Image.fromarray(ctrl.astype(np.uint8) * 255).save(y / "eval" / "masks" / "ctrl" / f"{ID}.png")
    lab = f"0 {cx / w:.6f} {cy / h:.6f} {bw / w:.6f} {bh / h:.6f}\n".encode()
    (y / "labels" / "val" / f"{ID}.txt").write_bytes(lab)
    (y / "labels" / "val_ctrl" / f"{ID}_ctrl.txt").write_bytes(lab)
    n_gt = edit_csv(y / "eval" / "gt.csv", lambda p: ",".join(
        p[:2] + [f"{cx:.1f}", f"{cy:.1f}", f"{float(bw):.1f}", f"{float(bh):.1f}", "manual", p[7]])
        if p[0] in (ID, f"{ID}_ctrl") else ",".join(p))
    n_im = edit_csv(y / "eval" / "images.csv", lambda p: ",".join(
        p[:5] + ["product", "manual"] + p[7:]) if p[1] == ID else ",".join(p))
    print(f"라벨 2개, 영상 2장, 마스크 2장, gt.csv {n_gt}줄, images.csv {n_im}줄 수정")

    wk = a.work
    if wk.is_dir():   # 작업 폴더(work/ 또는 meta/)도 yolo와 같게 맞춘다. 없는 하위 폴더는 건너뜀
        done = []
        for sub, arr in (("normal_masks", mask.astype(np.uint8) * 255), ("ctrl_masks", ctrl.astype(np.uint8) * 255),
                         ("images_normal", normal), ("images_ctrl", ctrl_img)):
            if (wk / sub).is_dir():
                Image.fromarray(arr).save(wk / sub / f"{ID}.png")
                done.append(sub)
        if (wk / "labels" / "final").is_dir():
            (wk / "labels" / "final" / f"{ID}.txt").write_bytes(lab)
            done.append("labels/final")
        if (wk / "splits.csv").exists():   # id,uid,machine,split,hard,piece_type,label_src,n_boxes
            edit_csv(wk / "splits.csv", lambda p: ",".join(p[:5] + ["product", "manual"] + p[7:])
                     if p[0] == ID else ",".join(p))
            done.append("splits.csv")
        if (wk / "reports").is_dir():
            (wk / "reports" / "fix_line_object.txt").write_bytes((
                f"05b_fix_line_object.py: {ID} (val) 선 모양 이물 보정\n"
                f"라벨 {EQUIP} 10x10 (장비 박스, equip) -> 선 전체 중심 ({cx},{cy}) {bw}x{bh} (manual)\n"
                f"형태 one -> product (시험편이 아닌 실제 제품, 막대 없는 유일한 영상)\n"
                f"양품 마스크 {mask.sum()}px (선 {core.sum()}px + 테두리), 대조군 마스크 {ctrl.sum()}px\n"
                f"지운 자리 블랙햇 {mk.blackhat(clean)[near].max():.0f} -> {mk.blackhat(normal)[near].max():.0f}\n"
                f"normal_log.csv·normal_images.csv 의 이 영상 행은 03_make_normal 실행 당시(선 끝만 지움) 기록이다\n"
                ).encode("utf-8"))
            done.append("reports/fix_line_object.txt")
        print(f"작업 폴더 {wk}: {', '.join(done) or '해당 파일 없음'}")

    if a.check:
        r0, r1, c0, c1 = 95, 180, 225, 310
        tiles = [cv2.resize(t[r0:r1, c0:c1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
                 for t in (clean, normal, ctrl_img, (mask * 255).astype(np.uint8))]
        Image.fromarray(np.hstack(tiles)).save(a.check)


if __name__ == "__main__":
    main()
