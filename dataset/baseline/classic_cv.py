import os
import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Union
from baseline.utils_io import cv2_imread_safe, cv2_imwrite_safe

class ClassicCVDetector:
    """
    베이스라인 1: 고전 CV 블랙햇 점 탐지기 (scan_dots)
    - 설계안 기반: 라벨 감사 및 규칙 기반 기준선
    - 원리: Black-hat Morphology + 막대 ROI 제약 + 국소 노이즈 적응형 임계값
    - 학습 불필요 (No Training Required)
    """
    def __init__(self,
                 kernel_size: int = 9,
                 noise_sigma_mult: float = 3.5,
                 min_dot_area: int = 1,
                 max_dot_area: int = 40,
                 box_padding: int = 5,
                 min_contrast: float = 8.0):
        self.kernel_size = kernel_size
        self.noise_sigma_mult = noise_sigma_mult
        self.min_dot_area = min_dot_area
        self.max_dot_area = max_dot_area
        self.box_padding = box_padding
        self.min_contrast = min_contrast

        # Morphological structuring element (elliptical kernel for dot-like features)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    def detect_bar_roi(self, gray: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        테스트피스 막대(Product/Bar) 영역 자동 검출.
        X-ray 투과 영상에서 제품 본체(막대)의 밝기 영역을 분리하여 외부 배경 노이즈 제거.
        Returns: (mask, (x1, y1, x2, y2))
        """
        h, w = gray.shape
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if np.mean(thresh) > 127:
            center_val = np.mean(gray[h//4:3*h//4, w//4:3*w//4])
            border_val = (np.mean(gray[:10, :]) + np.mean(gray[-10:, :])) / 2.0
            if center_val < border_val:
                thresh = cv2.bitwise_not(thresh)

        morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        bar_mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, morph_kernel)

        contours, _ = cv2.findContours(bar_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_c = max(contours, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(largest_c)
            pad = 10
            bx1, by1 = max(0, bx - pad), max(0, by - pad)
            bx2, by2 = min(w, bx + bw + pad), min(h, by + bh + pad)
            roi_mask = np.zeros_like(gray, dtype=np.uint8)
            roi_mask[by1:by2, bx1:bx2] = 255
            return roi_mask, (bx1, by1, bx2, by2)
        else:
            return np.ones_like(gray, dtype=np.uint8) * 255, (0, 0, w, h)

    def scan_dots(self, image_input: Union[str, np.ndarray]) -> List[Dict[str, Any]]:
        """
        단일 영상에서 블랙햇 점 탐지 수행.
        Returns: List of dict: [{'box': [x1, y1, x2, y2], 'confidence': float, 'area': int, 'center': (cx, cy)}]
        """
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                return []
            img = cv2_imread_safe(image_input, cv2.IMREAD_UNCHANGED)
            if img is None:
                return []
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gray = img
        else:
            if len(image_input.shape) == 3:
                gray = cv2.cvtColor(image_input, cv2.COLOR_BGR2GRAY)
            else:
                gray = image_input

        h, w = gray.shape

        # Step 1: Detect bar/product ROI
        bar_mask, (bx1, by1, bx2, by2) = self.detect_bar_roi(gray)

        # Step 2: Black-hat transform (Closing - Original)
        # Highlights small regions that are darker than their surroundings
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, self.kernel)

        # Mask only the ROI
        blackhat_roi = cv2.bitwise_and(blackhat, blackhat, mask=bar_mask)

        # Step 3: Local noise-adaptive thresholding
        # Calculate local noise level (sigma) inside the ROI
        roi_pixels = blackhat_roi[bar_mask > 0]
        if len(roi_pixels) == 0:
            return []

        # Robust noise estimation using median and MAD (Median Absolute Deviation)
        median_val = np.median(roi_pixels)
        mad = np.median(np.abs(roi_pixels - median_val))
        noise_sigma = 1.4826 * mad
        adaptive_thresh_val = max(self.min_contrast, median_val + self.noise_sigma_mult * noise_sigma)

        # Binary thresholding on blackhat response
        _, dot_bin = cv2.threshold(blackhat_roi, adaptive_thresh_val, 255, cv2.THRESH_BINARY)

        # Step 4: Connected components analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dot_bin, connectivity=8)

        detections = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            cw = stats[i, cv2.CC_STAT_WIDTH]
            ch = stats[i, cv2.CC_STAT_HEIGHT]
            cx, cy = centroids[i]

            # Area and size filtering (Tiny objects: 1~10px diameter, area ~ 1~40px)
            if self.min_dot_area <= area <= self.max_dot_area:
                # Aspect ratio filter: dots should not be long lines or wire artifacts
                aspect_ratio = max(cw, ch) / (min(cw, ch) + 1e-5)
                if aspect_ratio <= 3.0:
                    # Construct bounding box around center (standard ~12px box)
                    box_w = max(cw + self.box_padding * 2, 11)
                    box_h = max(ch + self.box_padding * 2, 11)

                    x1 = max(0, int(cx - box_w / 2.0))
                    y1 = max(0, int(cy - box_h / 2.0))
                    x2 = min(w, int(cx + box_w / 2.0))
                    y2 = min(h, int(cy + box_h / 2.0))

                    # Confidence estimation based on peak blackhat intensity relative to threshold
                    peak_intensity = float(np.max(blackhat[labels == i]))
                    conf = min(1.0, (peak_intensity - adaptive_thresh_val) / (adaptive_thresh_val + 10.0) + 0.5)

                    detections.append({
                        'box': [x1, y1, x2, y2],
                        'confidence': float(conf),
                        'area': int(area),
                        'center': (float(cx), float(cy)),
                        'peak': peak_intensity
                    })

        # Sort detections by confidence descending
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        return detections

    def predict_boxes_dict(self, image_paths: List[str], max_detections_per_image: int = 5) -> Dict[str, np.ndarray]:
        """
        데이터셋 배치 추론 인터페이스. CommonEvaluator 입력 형태 {image_id: [[x1, y1, x2, y2], ...]} 반환.
        """
        predictions = {}
        for p in image_paths:
            base_id = os.path.splitext(os.path.basename(p))[0]
            dets = self.scan_dots(p)
            if dets:
                top_dets = dets[:max_detections_per_image]
                predictions[base_id] = np.array([d['box'] for d in top_dets], dtype=float)
            else:
                predictions[base_id] = np.empty((0, 4), dtype=float)
        return predictions
