import numpy as np
from utils.logger import init_logger

class AscendCls:
    """
    文本方向分类模块（可选）。
    这里提供一个简单 heuristic 示例：根据宽高判断角度。
    你可以在 _infer_acl 中接入 Ascend 分类模型。
    """
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.logger = init_logger("CLS")
        self.model_path = cfg.get("model_path", "")
        self.logger.info(f"CLS init, model_path={self.model_path}")

    def _infer_acl(self, img: np.ndarray) -> int:
        """
        Ascend ACL 推理接口（待实现）。
        返回角度: 0 / 90 / -90 / 180
        """
        raise NotImplementedError("请在 AscendCls._infer_acl 中接入 ACL 分类模型")

    def infer(self, img_bgr: np.ndarray) -> int:
        h, w = img_bgr.shape[:2]
        self.logger.debug(f"CLS infer, img_shape={img_bgr.shape}")
        # demo: 宽>高 认为 0 度，否则 90 度
        if w >= h:
            angle = 0
        else:
            angle = 90
        self.logger.info(f"CLS angle={angle}")
        return angle
