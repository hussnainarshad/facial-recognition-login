from typing import Optional
import io

import numpy as np
import cv2
from deepface import DeepFace
from .config import settings


def load_image_bytes_to_rgb_array(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid image bytes")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def resize_to_max(image_rgb: np.ndarray, max_side: int = 640) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    scale = max(h, w) / float(max_side)
    if scale <= 1.0:
        return image_rgb
    new_w = int(round(w / scale))
    new_h = int(round(h / scale))
    return cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def compute_sharpness_var(image_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def get_face_embedding(image_bytes: bytes) -> Optional[np.ndarray]:
    rgb = load_image_bytes_to_rgb_array(image_bytes)
    rgb = resize_to_max(rgb, 640)
    try:
        reps = DeepFace.represent(
            rgb,
            model_name=settings.MODEL_NAME,
            detector_backend=settings.DETECTOR_BACKEND,
            enforce_detection=True,
        )
    except Exception:
        return None
    if not reps:
        return None
    emb = np.asarray(reps[0]["embedding"], dtype=np.float32)
    return emb


def get_face_embedding_with_quality(image_bytes: bytes) -> tuple[Optional[np.ndarray], dict]:
    rgb = load_image_bytes_to_rgb_array(image_bytes)
    rgb = resize_to_max(rgb, 640)
    sharpness = compute_sharpness_var(rgb)
    try:
        reps = DeepFace.represent(
            rgb,
            model_name=settings.MODEL_NAME,
            detector_backend=settings.DETECTOR_BACKEND,
            enforce_detection=True,
            align=True,
        )
    except Exception:
        return None, {"sharpness_var": sharpness}
    if not reps:
        return None, {"sharpness_var": sharpness}
    rep = reps[0]
    emb = np.asarray(rep["embedding"], dtype=np.float32)
    facial_area = rep.get("facial_area") or {}
    h = rgb.shape[0]
    face_h = float(facial_area.get("h", 0))
    face_size_ratio = face_h / float(h) if h > 0 else 0.0
    return emb, {"sharpness_var": sharpness, "face_size_ratio": face_size_ratio}


def embedding_to_bytes(embedding: np.ndarray) -> bytes:
    return embedding.astype(np.float32).tobytes()


def bytes_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def face_distance(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    # Cosine distance = 1 - cosine_similarity
    a = embedding_a.astype(np.float32)
    b = embedding_b.astype(np.float32)
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    cosine_sim = float(np.dot(a_norm, b_norm))
    return 1.0 - cosine_sim


def distance_to_similarity(distance: float) -> float:
    # Convert cosine distance back to cosine similarity
    sim = 1.0 - distance
    return float(max(0.0, min(1.0, sim)))

