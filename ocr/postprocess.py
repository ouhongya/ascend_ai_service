import numpy as np
import cv2

def db_postprocess(prob_map,
                   thresh=0.3,
                   box_thresh=0.5,
                   min_area=10):
    """
    简化版 DB 后处理：
    - prob_map : (H,W) 概率图
    返回：List[np.ndarray]，每个为 (4,2) 的 box。
    """
    if prob_map is None:
        return []

    bitmap = (prob_map > thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)  # (4,2)
        box = np.array(box, dtype=np.float32)
        boxes.append(box)

    return boxes
