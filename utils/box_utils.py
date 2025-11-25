import numpy as np

def sort_boxes(boxes):
    """
    按从上到下、从左到右排序文本框。
    boxes: List[np.ndarray], each shape (4,2)
    """
    if not boxes:
        return []
    # 先按y排序，再按x排序
    boxes = sorted(boxes, key=lambda b: (float(np.mean(b[:, 1])), float(np.mean(b[:, 0]))))
    return boxes

def expand_and_clip(box, img_w, img_h, ratio=0.1):
    """
    简单扩展矩形并裁剪到图像边界。
    box: (4,2)
    """
    xs = box[:, 0]
    ys = box[:, 1]
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    w = x_max - x_min
    h = y_max - y_min
    x_min -= w * ratio
    x_max += w * ratio
    y_min -= h * ratio
    y_max += h * ratio

    x_min = max(0, int(np.floor(x_min)))
    y_min = max(0, int(np.floor(y_min)))
    x_max = min(img_w - 1, int(np.ceil(x_max)))
    y_max = min(img_h - 1, int(np.ceil(y_max)))

    new_box = np.array([
        [x_min, y_min],
        [x_max, y_min],
        [x_max, y_max],
        [x_min, y_max]
    ], dtype=np.float32)
    return new_box
