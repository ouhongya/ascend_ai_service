# config.py
from pathlib import Path
from pydantic_settings import BaseSettings



class Settings(BaseSettings):
    BASE_DIR: Path = Path(__file__).resolve().parent

    ASCEND_DEVICE_ID: int = 0

    OCR_DET_MODEL: str = str(BASE_DIR / "models" /"ch_PP-OCRv4_det_infer"/ "ch_ppocrv4_det.om")
    OCR_REC_MODEL: str = str(BASE_DIR / "models" /"ch_PP-OCRv4_rec_infer"/"ch_ppocrv4_rec.om")
    OCR_CHAR_DICT: str = str(BASE_DIR / "resources" / "ppocr_keys_v1.txt")

    # 新增
    ENABLE_ASR: bool = True
    WHISPER_MODEL_NAME: str = "base"

    API_HOST: str = "0.0.0.0"
    API_PORT: int = 18410


settings = Settings()
