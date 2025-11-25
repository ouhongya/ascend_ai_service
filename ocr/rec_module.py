import numpy as np
import cv2
from typing import Tuple
from utils.logger import init_logger
from ocr.preprocess import resize_for_rec

class AscendRec:
    """
    文本识别模块（PPOCRv4-REC）。
    当前实现为 Ascend ACL 推理预留 + CPU demo，你可以在 _infer_acl 中接入 .om 模型。
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.logger = init_logger("REC")
        self.model_path = cfg.get("model_path", "")
        self.char_dict_path = cfg.get("dict_path", "")
        self.rec_height = cfg.get("rec_height", 48)
        self.rec_width = cfg.get("rec_width", 320)

        self.logger.info(f"REC init, model_path={self.model_path}, dict={self.char_dict_path}")
        self._load_dict()

    def _load_dict(self):
        self.char_dict = {}
        if not self.char_dict_path:
            self.logger.warning("REC 没有配置字典路径 dict_path，识别将返回空字符串")
            return
        try:
            with open(self.char_dict_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    self.char_dict[i] = line.strip()
            self.logger.info(f"REC loaded {len(self.char_dict)} chars")
        except Exception as e:
            self.logger.error(f"REC load dict error: {e}")
            self.char_dict = {}

    # -------------------------
    # Ascend 推理接口（待你填充）
    # -------------------------
    def _infer_acl(self, img_nchw: np.ndarray) -> np.ndarray:
        """
        Ascend ACL 推理：
        img_nchw: (1,3,H,W) float32
        返回 logits: (T, C)
        """
        raise NotImplementedError("请在 AscendRec._infer_acl 中接入 Ascend ACL 识别模型")

    # -------------------------
    # CPU demo：返回空字符串（方便先打通 pipeline）
    # -------------------------
    def _infer_cpu(self, img_nchw: np.ndarray) -> np.ndarray:
        T = 10
        C = len(self.char_dict) + 1 if self.char_dict else 1
        logits = np.zeros((T, C), dtype=np.float32)
        logits[:, -1] = 1.0  # 全部 blank
        return logits

    def _ctc_decode(self, logits: np.ndarray) -> Tuple[str, float]:
        if logits.ndim != 2:
            self.logger.error(f"REC logits ndim != 2: {logits.shape}")
            return "", 0.0
        T, C = logits.shape
        blank_idx = C - 1

        probs = logits.max(axis=1)
        idxs = logits.argmax(axis=1)

        text = []
        last = -1
        valid_probs = []
        for t in range(T):
            idx = int(idxs[t])
            p = float(probs[t])
            if idx == blank_idx or idx == last:
                last = idx
                continue
            ch = self.char_dict.get(idx, "")
            if ch:
                text.append(ch)
                valid_probs.append(p)
            last = idx

        if not text:
            return "", 0.0
        avg_score = float(np.mean(valid_probs)) if valid_probs else 0.0
        return "".join(text), avg_score

    # -------------------------
    # 对外接口
    # -------------------------
    def infer(self, crop_bgr) -> Tuple[str, float]:
        if crop_bgr is None or crop_bgr.size == 0:
            return "", 0.0

        img = resize_for_rec(crop_bgr, self.rec_height, self.rec_width)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[None, ...]  # (1,3,H,W)

        self.logger.debug(f"REC infer img_nchw shape={img.shape}")

        try:
            logits = self._infer_cpu(img)
            text, score = self._ctc_decode(logits)
            self.logger.info(f"REC result text='{text}', score={score:.3f}")
            return text, score
        except NotImplementedError:
            self.logger.error("Ascend REC 推理未实现（_infer_acl）")
            return "", 0.0
        except Exception as e:
            self.logger.error(f"REC infer error: {e}")
            return "", 0.0
