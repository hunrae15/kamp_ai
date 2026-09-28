import os
import cv2
import numpy as np

def cv2_imread_safe(path: str, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    """
    Windows 한글 및 특수문자 경로에서 안전하게 이미지를 로드하는 OpenCV 래퍼.
    cv2.imread는 Windows에서 Non-ASCII 경로 처리 시 실패하므로 np.fromfile / bytearray 기반으로 로드함.
    """
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as f:
            bytes_data = bytearray(f.read())
        numpy_array = np.asarray(bytes_data, dtype=np.uint8)
        return cv2.imdecode(numpy_array, flags)
    except Exception:
        return None

def cv2_imwrite_safe(path: str, img: np.ndarray) -> bool:
    """
    Windows 한글 및 특수문자 경로에서 안전하게 이미지를 저장하는 OpenCV 래퍼.
    """
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ext = os.path.splitext(path)[1]
        if not ext:
            ext = '.png'
        is_success, buffer = cv2.imencode(ext, img)
        if is_success:
            with open(path, 'wb') as f:
                f.write(buffer)
            return True
        return False
    except Exception:
        return False
