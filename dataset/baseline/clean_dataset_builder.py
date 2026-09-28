# -*- coding: utf-8 -*-
"""
Clean Dataset Builder: Remove drawn bounding boxes from all 500 labeled X-ray images.
Restores the true raw grayscale X-ray images while preserving interior defect dots intact.
Generates quantitative verification stats and visual comparison patches.
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baseline.utils_io import cv2_imread_safe, cv2_imwrite_safe
from baseline.dataset_builder import DatasetBuilder

def remove_drawn_bounding_boxes(
    base_dir: str,
    output_dir: str,
    color_diff_thresh: int = 25,
    inpaint_radius: int = 3
) -> Dict[str, any]:
    """
    Scans all 500 labeled images, detects colored bounding box border lines,
    inpaints them with surrounding grayscale background, and saves pure grayscale images.
    """
    images_out_dir = os.path.join(output_dir, "images")
    labels_out_dir = os.path.join(output_dir, "labels")
    os.makedirs(images_out_dir, exist_ok=True)
    os.makedirs(labels_out_dir, exist_ok=True)

    db = DatasetBuilder(base_dir)
    df = db.load_dataset_metadata()
    pixel_boxes = db.get_pixel_boxes(df)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    stats = {
        'total_images': len(df),
        'processed_images': 0,
        'original_colored_pixels': 0,
        'remaining_colored_pixels': 0,
        'equipment_breakdown': {},
        'defect_dots_preserved': 0
    }

    sample_comparisons = []

    for idx, row in df.iterrows():
        img_id = row['image_id']
        raw_path = row['image_path']
        label_path = row['label_path']
        equip = row['equipment']

        if equip not in stats['equipment_breakdown']:
            stats['equipment_breakdown'][equip] = {'count': 0, 'orig_color_px': 0}

        im = cv2_imread_safe(raw_path)
        if im is None:
            continue

        b, g, r = cv2.split(im)
        color_diff = np.maximum(
            np.maximum(np.abs(r.astype(int) - g.astype(int)), 
                       np.abs(g.astype(int) - b.astype(int))),
            np.abs(b.astype(int) - r.astype(int))
        )
        box_mask = (color_diff > color_diff_thresh).astype(np.uint8) * 255
        orig_color_px = int(np.sum(box_mask > 0))

        stats['original_colored_pixels'] += orig_color_px
        stats['equipment_breakdown'][equip]['count'] += 1
        stats['equipment_breakdown'][equip]['orig_color_px'] += orig_color_px

        # Dilate mask by 1 pixel to cover anti-aliasing edges
        dilated_mask = cv2.dilate(box_mask, kernel, iterations=1)

        # Inpaint using Telea
        inpainted = cv2.inpaint(im, dilated_mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)

        # Convert to pure grayscale
        gray = cv2.cvtColor(inpainted, cv2.COLOR_BGR2GRAY)
        clean_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # Check remaining color pixels
        b_c, g_c, r_c = cv2.split(clean_img)
        rem_color_px = int(np.sum(np.abs(r_c.astype(int) - g_c.astype(int)) > 1))
        stats['remaining_colored_pixels'] += rem_color_px

        # Verify defect center pixel intensity (defect dot must remain dark!)
        boxes = pixel_boxes.get(img_id, [])
        all_dots_ok = True
        for x1, y1, x2, y2 in boxes:
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            cx = max(0, min(im.shape[1] - 1, cx))
            cy = max(0, min(im.shape[0] - 1, cy))
            # Defect center should be dark (< 180 usually in X-ray)
            if gray[cy, cx] > 240:
                all_dots_ok = False
        if all_dots_ok:
            stats['defect_dots_preserved'] += 1

        # Save clean image (as PNG to avoid JPEG compression artifacts)
        out_img_path = os.path.join(images_out_dir, f"{img_id}.png")
        cv2_imwrite_safe(out_img_path, clean_img)

        # Copy YOLO label txt directly
        out_lbl_path = os.path.join(labels_out_dir, f"{img_id}.txt")
        if os.path.exists(label_path):
            with open(label_path, 'r', encoding='utf-8') as f_in, open(out_lbl_path, 'w', encoding='utf-8') as f_out:
                f_out.write(f_in.read())

        stats['processed_images'] += 1

        # Pick 1 sample per equipment for visualization
        if equip not in [s['equipment'] for s in sample_comparisons] and len(boxes) > 0:
            sample_comparisons.append({
                'equipment': equip,
                'image_id': img_id,
                'orig': im,
                'mask': dilated_mask,
                'clean': clean_img,
                'box': boxes[0]
            })

    # Generate verification comparison image
    verification_grid = []
    for s in sample_comparisons:
        x1, y1, x2, y2 = s['box']
        pad = 20
        ix1 = max(0, int(x1) - pad)
        iy1 = max(0, int(y1) - pad)
        ix2 = min(s['orig'].shape[1], int(x2) + pad)
        iy2 = min(s['orig'].shape[0], int(y2) + pad)

        crop_orig = s['orig'][iy1:iy2, ix1:ix2]
        crop_mask = cv2.cvtColor(s['mask'][iy1:iy2, ix1:ix2], cv2.COLOR_GRAY2BGR)
        crop_clean = s['clean'][iy1:iy2, ix1:ix2]

        # Resize to fixed height for neat display
        target_h = 120
        scale = target_h / crop_orig.shape[0]
        target_w = int(crop_orig.shape[1] * scale)

        c_orig = cv2.resize(crop_orig, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        c_mask = cv2.resize(crop_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        c_clean = cv2.resize(crop_clean, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        # Add label headers
        header_h = 24
        header_orig = np.zeros((header_h, target_w, 3), dtype=np.uint8) + 240
        header_mask = np.zeros((header_h, target_w, 3), dtype=np.uint8) + 240
        header_clean = np.zeros((header_h, target_w, 3), dtype=np.uint8) + 240

        cv2.putText(header_orig, "Original", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 180), 1)
        cv2.putText(header_mask, "Box Mask", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)
        cv2.putText(header_clean, "Box Removed", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 0), 1)

        block_orig = np.vstack([header_orig, c_orig])
        block_mask = np.vstack([header_mask, c_mask])
        block_clean = np.vstack([header_clean, c_clean])

        row_strip = np.hstack([block_orig, block_mask, block_clean])
        verification_grid.append(row_strip)

    if verification_grid:
        # Match widths
        max_w = max(r.shape[1] for r in verification_grid)
        padded_rows = []
        for r in verification_grid:
            if r.shape[1] < max_w:
                pad_w = np.zeros((r.shape[0], max_w - r.shape[1], 3), dtype=np.uint8) + 255
                padded_rows.append(np.hstack([r, pad_w]))
            else:
                padded_rows.append(r)

        verif_img = np.vstack(padded_rows)
        verif_path = os.path.join(output_dir, "box_removal_verification.png")
        cv2_imwrite_safe(verif_path, verif_img)
        stats['verification_image_path'] = verif_path

    return stats

if __name__ == "__main__":
    base_dir = r"c:\Users\KimH\Downloads\4. X-ray 검사장비 AI 데이터셋\4. X-ray 검사장비 AI 데이터셋\dataset"
    out_dir = os.path.join(base_dir, "clean_images")
    res = remove_drawn_bounding_boxes(base_dir, out_dir)
    print("Execution Finished!")
    print(res)
