# asr_engine.py
import io
import wave


class ASREngine:
    """
    Ascend AI Service —— ASR 占位引擎（稳定版）
    不依赖 Whisper，不依赖外部模型，确保接口可运行。
    """

    def __init__(self):
        print("[ASR] ASR Engine initialized (stub version).")

    def transcribe(self, audio_bytes: bytes, language: str = "zh") -> str:
        """
        占位式语音识别：
        - 尝试解析 WAV，提取时长
        - 如果失败，返回固定占位文本
        """
        try:
            audio_file = io.BytesIO(audio_bytes)
            with wave.open(audio_file, "rb") as wf:
                duration = wf.getnframes() / float(wf.getframerate())
            return f"[Stub-ASR-{language}] duration={duration:.2f}s"

        except Exception:
            # 音频无法解析，不崩
            return "[Stub-ASR] unable to decode audio"
