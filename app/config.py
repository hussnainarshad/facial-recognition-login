from datetime import timedelta


class Settings:
    # In production, load from env vars or a secrets manager
    SECRET_KEY: str = "change-this-secret-in-production"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    # DeepFace settings
    MODEL_NAME: str = "ArcFace"
    DETECTOR_BACKEND: str = "opencv"
    # Using cosine distance; lower is stricter. Start around 0.35 for ArcFace.
    FACE_DISTANCE_THRESHOLD: float = 0.35
    # Enrollment controls
    MAX_EMBEDDINGS_PER_USER: int = 5
    MIN_FACE_SIZE_RATIO: float = 0.15  # min face bbox height relative to image height
    MIN_SHARPNESS_VAR: float = 80.0    # Laplacian variance threshold

    # FAISS
    USE_FAISS: bool = True
    FAISS_TOPK: int = 5

    @property
    def access_token_expires(self) -> timedelta:
        return timedelta(minutes=self.ACCESS_TOKEN_EXPIRE_MINUTES)


settings = Settings()

