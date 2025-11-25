import numpy as np
import cv2
from typing import List
from utils.logger import init_logger
from ocr.postprocess import db_postprocess

class AscendDet:
    """
    文本检测模块（DB）。
    当前版本使用 CPU 简化实现，预留 Ascend ACL 接口：
    - 你可以在 _infer_acl() 中接你的 .om 模型推理。
    - 也可以保留 CPU 版本作为 fallback。
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.logger = init_logger("DET")
        self.model_path = cfg.get("model_path", "")
        self.det_thresh = cfg.get("det_thresh", 0.3)
        self.det_box_thresh = cfg.get("det_box_thresh", 0.5)
        self.det_min_area = cfg.get("det_min_area", 10)

        self.logger.info(f"DET init, model_path={self.model_path}")

    # -------------------------
    # Ascend 推理接口（待你填充）
    # -------------------------
    def _infer_acl(self, img_nchw: np.ndarray) -> np.ndarray:
        """
        这里预留 Ascend ACL 推理接口。
        img_nchw: (1,3,H,W) float32
        返回：prob_map (H,W) float32
        """
        raise NotImplementedError("请在 AscendDet._infer_acl 中接入 Ascend ACL DET 推理")

    # -------------------------
    # CPU fallback 实现（可以丢弃）
    # -------------------------
    def _infer_cpu(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        超简文本检测：Canny 边缘 + 膨胀作为 demo。
        实际生产请用 Ascend 模型推理。
        """
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32) / 255.0
        prob = cv2.GaussianBlur(gray, (3, 3), 0)
        return prob

    # -------------------------
    # 对外接口
    # -------------------------
    def infer(self, img_bgr: np.ndarray) -> List[np.ndarray]:
        h, w = img_bgr.shape[:2]
        self.logger.info(f"DET infer start, img_shape={img_bgr.shape}")

        try:
            # 这里可以改成真正的预处理 + Ascend 推理
            prob_map = self._infer_cpu(img_bgr)
            self.logger.debug(f"DET prob_map shape={prob_map.shape}, "
                              f"min={float(prob_map.min()):.4f}, "
                              f"max={float(prob_map.max()):.4f}")

            boxes = db_postprocess(
                prob_map,
                thresh=self.det_thresh,
                box_thresh=self.det_box_thresh,
                min_area=self.det_min_area
            )
            self.logger.info(f"DET got {len(boxes)} raw boxes")
            return boxes
        except NotImplementedError:
            self.logger.error("Ascend DET 推理未实现（_infer_acl）")
            return []
        except Exception as e:
            self.logger.error(f"DET infer error: {e}")
            return []
