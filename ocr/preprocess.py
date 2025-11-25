import cv2
import numpy as np

def warp_box(img_bgr, box):
    """
    根据四点 box 做透视变换，将文本区域拉正为矩形。
    box: np.ndarray, shape (4,2), 顺序为 [lt, rt, rb, lb] 或任意顺时针。
    返回矫正后的子图(BGR)；若失败返回 None。
    """
    box = np.asarray(box, dtype=np.float32)
    if box.shape != (4, 2):
        return None

    # 重新排序为 tl, tr, br, bl
    s = box.sum(axis=1)
    diff = np.diff(box, axis=1).reshape(-1)

    tl = box[np.argmin(s)]
    br = box[np.argmax(s)]
    tr = box[np.argmin(diff)]
    bl = box[np.argmax(diff)]
    ordered = np.array([tl, tr, br, bl], dtype=np.float32)

    w1 = np.linalg.norm(ordered[1] - ordered[0])
    w2 = np.linalg.norm(ordered[2] - ordered[3])
    h1 = np.linalg.norm(ordered[3] - ordered[0])
    h2 = np.linalg.norm(ordered[2] - ordered[1])
    w = int(max(w1, w2))
    h = int(max(h1, h2))
    if w <= 0 or h <= 0:
        return None

    dst = np.array([[0, 0],
                    [w - 1, 0],
                    [w - 1, h - 1],
                    [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(img_bgr, M, (w, h))
    return warped

def resize_for_rec(img_bgr, rec_height=48, rec_width=320):
    """
    将裁剪后的文本图 resize 到识别模型输入大小。
    这里只是简单等比缩放 + padding，你可以根据 Ascend 模型要求微调。
    """
    h, w = img_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return None

    scale = rec_height / float(h)
    new_w = int(w * scale)
    if new_w > rec_width:
        new_w = rec_width
        scale = new_w / float(w)

    img = cv2.resize(img_bgr, (new_w, rec_height))

    if new_w < rec_width:
        pad_w = rec_width - new_w
        img = cv2.copyMakeBorder(img, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    return img
