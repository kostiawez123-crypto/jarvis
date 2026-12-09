"""Зрение Джарвиса: снимок экрана или кадр с веб-камеры и его описание нейросетью.

Основная модель Джарвиса (gpt-oss) понимает только текст, поэтому картинку смотрит
отдельная модель Groq, понимающая изображения (config.VISION_MODEL_ID), и возвращает
текстовый ответ. Его основная модель и пересказывает пользователю.

Снимки не сохраняются на диск: кадр живёт в памяти, пока идёт запрос. Камера
включается только на время одного кадра и сразу отключается.
"""

from __future__ import annotations

import base64
import re
import time
from typing import Any

import numpy as np

import config
from logger import get_logger, redact_secrets

logger = get_logger(__name__)

SOURCES: dict[str, str] = {"screen": "экран", "camera": "камера"}
_SOURCE_ALIASES: dict[str, str] = {
    "screen": "screen", "экран": "screen", "display": "screen", "monitor": "screen", "desktop": "screen",
    "camera": "camera", "камера": "camera", "webcam": "camera", "вебкамера": "camera", "веб-камера": "camera",
}
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# Первые кадры камеры тёмные, пока она подбирает яркость (около 2 с): ждём, пока яркость
# перестанет меняться, но не меньше MIN и не больше MAX секунд
_CAMERA_WARMUP_MIN_SEC = 0.8
_CAMERA_WARMUP_MAX_SEC = 3.0
_CAMERA_STABLE_FRAMES = 6
_CAMERA_STABLE_DELTA = 1.5

VISION_SYSTEM_PROMPT: str = (
    "Ты — зрение голосового ассистента. Тебе показывают снимок экрана компьютера или кадр с веб-камеры. "
    "Отвечай по-русски, коротко (не больше 5 предложений) и только о том, что действительно видно: "
    "ничего не выдумывай. Если просят прочитать текст — приведи его дословно. Если на снимке что-то "
    "не разобрать, так и скажи."
)


class VisionError(RuntimeError):
    """Снимок не получилось сделать или распознать; текст понятен пользователю."""


# --- Снимок ----------------------------------------------------------------------

def capture_screen(monitor: int = 1) -> np.ndarray:
    """Снимок экрана (по умолчанию основного монитора) в формате BGR."""
    import mss

    with mss.mss() as sct:
        monitors = sct.monitors
        shot = sct.grab(monitors[monitor] if 0 <= monitor < len(monitors) else monitors[0])
        frame = np.asarray(shot)[:, :, :3]  # BGRA -> BGR
    return np.ascontiguousarray(frame)


def capture_camera(index: int | None = None) -> np.ndarray:
    """Один кадр с веб-камеры (BGR). Камера включается только на это время."""
    import cv2

    idx = config.VISION_CAMERA_INDEX if index is None else index
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            raise VisionError("камера не найдена или занята другой программой")
        frame = None
        brightness: list[float] = []
        started = time.monotonic()
        while time.monotonic() - started < _CAMERA_WARMUP_MAX_SEC:
            ok, img = cap.read()
            if not ok or img is None:
                continue
            frame = img
            brightness.append(float(img.mean()))
            recent = brightness[-_CAMERA_STABLE_FRAMES:]
            if (
                time.monotonic() - started >= _CAMERA_WARMUP_MIN_SEC
                and len(recent) == _CAMERA_STABLE_FRAMES
                and max(recent) - min(recent) < _CAMERA_STABLE_DELTA
            ):
                break
        if frame is None:
            raise VisionError("камера не отдала изображение; проверьте, разрешён ли доступ к камере в настройках Windows")
        return frame
    finally:
        cap.release()


def encode_jpeg(frame: np.ndarray, max_side: int | None = None, quality: int | None = None) -> bytes:
    """Уменьшает кадр до max_side по длинной стороне и сжимает в JPEG."""
    import cv2

    max_side = max_side or config.VISION_MAX_IMAGE_SIDE
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality or config.VISION_JPEG_QUALITY)])
    if not ok:
        raise VisionError("не удалось сжать снимок")
    return buf.tobytes()


# --- Описание снимка ---------------------------------------------------------------

def describe_image(jpeg: bytes, question: str, source: str, client: Any | None = None) -> str:
    """Отправляет снимок модели, понимающей картинки, и возвращает её ответ."""
    if client is None:
        from brain import get_ai_client  # здесь, а не наверху: brain сам импортирует инструменты

        client = get_ai_client()
    where = "снимок экрана компьютера" if source == "screen" else "кадр с веб-камеры ноутбука"
    prompt = f"Это {where}. {question.strip() or 'Опиши, что видно.'}"
    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    response = client.chat.completions.create(
        model=config.VISION_MODEL_ID,
        max_tokens=config.VISION_MAX_ANSWER_TOKENS,
        messages=[
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]},
        ],
    )
    answer = _THINK_RE.sub("", response.choices[0].message.content or "").strip()
    if not answer:
        raise VisionError("модель не ответила на снимок")
    return answer


def look(source: str = "screen", question: str = "") -> str:
    """Инструмент ИИ: посмотреть на экран или в камеру и ответить на вопрос о снимке."""
    key = _SOURCE_ALIASES.get(str(source or "screen").strip().lower())
    if key is None:
        return f"Неизвестный источник изображения '{source}'. Доступно: screen (экран) или camera (камера)."
    started = time.monotonic()
    try:
        frame = capture_screen() if key == "screen" else capture_camera()
        jpeg = encode_jpeg(frame)
        shot_ms = (time.monotonic() - started) * 1000
        answer = describe_image(jpeg, question, key)
    except VisionError as exc:
        logger.warning("Зрение (%s): %s", SOURCES[key], exc)
        return f"Не удалось посмотреть ({SOURCES[key]}): {exc}."
    except Exception as exc:
        safe_err = redact_secrets(str(exc))
        logger.warning("Зрение (%s) не сработало: %s: %s", SOURCES[key], type(exc).__name__, safe_err)
        return f"Не удалось посмотреть ({SOURCES[key]}): {type(exc).__name__}."
    logger.info(
        "Зрение (%s): снимок %d КБ за %d мс, ответ за %.1f с.",
        SOURCES[key], len(jpeg) // 1024, shot_ms, time.monotonic() - started - shot_ms / 1000,
    )
    label = "На экране" if key == "screen" else "С камеры"
    return f"{label}: {answer}"
