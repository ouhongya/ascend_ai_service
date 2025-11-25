import os
import cv2
import yaml
import numpy as np

from utils.logger import init_logger
from ocr.det_module import AscendDet
from ocr.cls_module import AscendCls
from ocr.rec_module import AscendRec
from utils.box_utils import sort_boxes
from ocr.preprocess import warp_box

class AscendOCREngine:
    def __init__(self, config_path: str):
        self.logger = init_logger("AscendOCR")

        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"config file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.logger.info(f"Load config from {config_path}")

        self.enable_cls = bool(self.cfg.get("enable_cls", True))
        det_cfg = self.cfg.get("det", {})
        cls_cfg = self.cfg.get("cls", {})
        rec_cfg = self.cfg.get("rec", {})

        self.det = AscendDet(det_cfg)
        self.cls = AscendCls(cls_cfg) if self.enable_cls else None
        self.rec = AscendRec(rec_cfg)

        self.logger.info("AscendOCR Engine initialized.")

    def ocr(self, img_bgr: np.ndarray):
        """整图 OCR：返回 list[dict(text, score, box)]"""
        if img_bgr is None or img_bgr.size == 0:
            raise RuntimeError("empty image")

        h, w = img_bgr.shape[:2]
        self.logger.info(f"OCR start, img_shape={img_bgr.shape}")

        boxes = self.det.infer(img_bgr)
        if not boxes:
            self.logger.warning("DET no boxes, fallback to full image")
            boxes = [np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)]

        boxes = sort_boxes(boxes)
        results = []

        for idx, box in enumerate(boxes):
            self.logger.info(f"OCR box[{idx}] = {box.tolist()}")
            crop = warp_box(img_bgr, box)
            if crop is None or crop.size == 0:
                self.logger.warning(f"box[{idx}] warp failed, skip")
                continue

            if self.cls is not None:
                angle = self.cls.infer(crop)
                if angle == 180:
                    crop = cv2.rotate(crop, cv2.ROTATE_180)
                elif angle == 90:
                    crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
                elif angle == -90:
                    crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)

            text, score = self.rec.infer(crop)
            results.append({
                "text": text,
                "score": float(score),
                "box": box.tolist()
            })

        self.logger.info(f"OCR done, results={len(results)}")
        return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ascend OCR Engine Demo")
    parser.add_argument("--config", type=str, default="ocr/ocr_config.yaml")
    parser.add_argument("--image", type=str, required=True)
    args = parser.parse_args()

    engine = AscendOCREngine(args.config)

    img = cv2.imread(args.image)
    if img is None:
        raise RuntimeError(f"failed to read image: {args.image}")

    res = engine.ocr(img)
    print("OCR Results:")
    for r in res:
        print(r)
