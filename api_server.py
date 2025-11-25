# api_server.py
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse

from config import settings
from ocr_ascend import AscendOCREngine
from asr_engine import ASREngine
from text_utils import text_similarity
from typing import Optional


app = FastAPI(title="Ascend AI Service", version="1.0.0")

# -------- OCR 引擎延迟加载 --------
ocr_engine: Optional[AscendOCREngine] = None

def get_ocr_engine():
    global ocr_engine
    if ocr_engine is None:
        ocr_engine = AscendOCREngine(
            det_model_path=settings.OCR_DET_MODEL,
            rec_model_path=settings.OCR_REC_MODEL,
            char_dict_path=settings.OCR_CHAR_DICT,
            device_id=settings.ASCEND_DEVICE_ID,
        )
    return ocr_engine


# -------- ASR 引擎 --------
asr_engine = ASREngine()


@app.get("/healthz")
def health_check():
    return {"status": "ok"}


@app.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    image_bytes = await file.read()
    engine = get_ocr_engine()

    try:
        results = engine.ocr(image_bytes)
        data = [{"text": t, "score": float(s)} for t, s in results]
        return JSONResponse({"code": 0, "msg": "ok", "data": data})
    except Exception as e:
        return JSONResponse({"code": 1, "msg": str(e)}, status_code=500)


@app.post("/asr")
async def asr_endpoint(file: UploadFile = File(...), language: str = Form("zh")):
    audio_bytes = await file.read()

    try:
        text = asr_engine.transcribe(audio_bytes, language=language)
        return {"code": 0, "msg": "ok", "data": {"text": text}}
    except Exception as e:
        return {"code": 1, "msg": str(e)}


@app.post("/similarity")
async def similarity_endpoint(a: str = Form(...), b: str = Form(...)):
    sim = text_similarity(a, b)
    return {"code": 0, "msg": "ok", "data": sim}


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT,
        workers=1,
        timeout_keep_alive=120,
    )
