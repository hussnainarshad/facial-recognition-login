from typing import Optional, List, Dict

import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from .database import Base, engine, get_db, SessionLocal
from .models import User, UserEmbedding
from .schemas import RegisterResponse, TokenResponse
from .config import settings
from .face import (
    get_face_embedding,
    get_face_embedding_with_quality,
    embedding_to_bytes,
    bytes_to_embedding,
    face_distance,
    distance_to_similarity,
)
from .auth import create_access_token


app = FastAPI(title="Face Recognition Login")
_nonces: Dict[str, float] = {}
_faiss = {"index": None, "user_ids": None}  # holds faiss index and parallel user_id array


@app.on_event("startup")
def on_startup() -> None:
    Base.metadata.create_all(bind=engine)
    # Warmup DeepFace model
    try:
        from deepface.basemodels import ArcFace
        _ = ArcFace.loadModel()  # ensures model is downloaded/cached
    except Exception:
        pass
    # Build FAISS index if enabled
    try:
        if settings.USE_FAISS:
            db = SessionLocal()
            try:
                _build_faiss_index(db)
            finally:
                db.close()
    except Exception:
        # If FAISS not available, continue without it
        pass


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    return x / norms


def _build_faiss_index(db: Session) -> None:
    import numpy as np
    try:
        import faiss  # type: ignore
    except Exception:
        return

    rows: List[UserEmbedding] = db.query(UserEmbedding).all()
    if not rows:
        _faiss["index"] = None
        _faiss["user_ids"] = None
        return
    # Build matrix and user_id mapping
    mat = np.stack([bytes_to_embedding(r.embedding) for r in rows]).astype(np.float32)
    mat = _normalize_rows(mat)
    user_ids = np.array([r.user_id for r in rows], dtype=np.int64)

    d = mat.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(mat)
    _faiss["index"] = index
    _faiss["user_ids"] = user_ids


def _faiss_query_best(query_emb: np.ndarray, topk: int) -> Optional[tuple[int, float]]:
    try:
        import faiss  # noqa: F401
    except Exception:
        return None
    if _faiss["index"] is None or _faiss["user_ids"] is None:
        return None
    q = query_emb.astype(np.float32)[None, :]
    q = _normalize_rows(q)
    scores, ids = _faiss["index"].search(q, topk)
    # scores are cosine similarity because we normalized and use IP
    scores = scores[0]
    ids = ids[0]
    if ids.size == 0 or ids[0] == -1:
        return None
    # Aggregate by user_id: pick max similarity per user
    user_ids_arr = _faiss["user_ids"]
    best_user: Optional[int] = None
    best_dist: float = 10.0
    for score, idx in zip(scores, ids):
        if idx < 0:
            continue
        uid = int(user_ids_arr[idx])
        dist = 1.0 - float(score)
        if best_user is None or dist < best_dist:
            best_user = uid
            best_dist = dist
    if best_user is None:
        return None
    return best_user, best_dist


@app.post("/register", response_model=RegisterResponse)
async def register_user(
    username: str = Form(...),
    images: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.username == username).first()
    if not user:
        user = User(username=username)
        db.add(user)
        db.commit()
        db.refresh(user)

    saved = 0
    for img in images:
        image_bytes = await img.read()
        emb, quality = get_face_embedding_with_quality(image_bytes)
        if emb is None:
            continue
        # Quality checks
        face_ratio = float(quality.get("face_size_ratio", 0.0))
        sharpness_var = float(quality.get("sharpness_var", 0.0))
        if face_ratio < settings.MIN_FACE_SIZE_RATIO:
            continue
        if sharpness_var < settings.MIN_SHARPNESS_VAR:
            continue
        row = UserEmbedding(
            user_id=user.id,
            embedding=embedding_to_bytes(emb),
            face_size_ratio=face_ratio,
            sharpness_var=sharpness_var,
        )
        db.add(row)
        saved += 1
    db.commit()

    # Cap per-user embeddings to MAX_EMBEDDINGS_PER_USER by newest first
    q = (
        db.query(UserEmbedding)
        .filter(UserEmbedding.user_id == user.id)
        .order_by(UserEmbedding.created_at.desc())
    )
    rows: List[UserEmbedding] = q.all()
    if len(rows) > settings.MAX_EMBEDDINGS_PER_USER:
        for r in rows[settings.MAX_EMBEDDINGS_PER_USER :]:
            db.delete(r)
        db.commit()

    if saved == 0:
        raise HTTPException(status_code=400, detail="No high-quality face embeddings saved.")

    # rebuild faiss index
    if settings.USE_FAISS:
        try:
            _build_faiss_index(db)
        except Exception:
            pass

    return RegisterResponse(username=user.username, message=f"Saved {saved} embeddings")


@app.get("/auth/nonce")
def issue_nonce() -> JSONResponse:
    import secrets, time
    nonce = secrets.token_urlsafe(16)
    ttl = 300.0  # 5 minutes
    _nonces[nonce] = time.time() + ttl
    return JSONResponse({"nonce": nonce, "expires_in": int(ttl)})


@app.post("/login", response_model=TokenResponse)
async def login_face(
    image: UploadFile = File(...),
    nonce: str = Form(...),
    db: Session = Depends(get_db),
):
    # verify nonce
    import time
    exp = _nonces.get(nonce)
    now = time.time()
    if exp is None or exp < now:
        raise HTTPException(status_code=400, detail="Invalid or expired nonce")

    image_bytes = await image.read()
    query_embedding = get_face_embedding(image_bytes)
    if query_embedding is None:
        raise HTTPException(status_code=400, detail="No face detected. Provide a clear face image.")

    best_user_name: Optional[str] = None
    best_distance: float = 10.0

    if settings.USE_FAISS:
        res = _faiss_query_best(query_embedding, settings.FAISS_TOPK)
        if res is not None:
            best_user_id, best_distance = res
            u = db.query(User).filter(User.id == best_user_id).first()
            best_user_name = u.username if u else None

    if best_user_name is None:
        # fallback to brute force
        all_rows: List[UserEmbedding] = db.query(UserEmbedding).all()
        if not all_rows:
            raise HTTPException(status_code=404, detail="No enrolled embeddings")
        per_user_best: Dict[int, float] = {}
        for r in all_rows:
            emb = bytes_to_embedding(r.embedding)
            d = face_distance(query_embedding, emb)
            current = per_user_best.get(r.user_id)
            if current is None or d < current:
                per_user_best[r.user_id] = d
        for user_id, dist in per_user_best.items():
            if dist < best_distance:
                best_distance = dist
                u = db.query(User).filter(User.id == user_id).first()
                best_user_name = u.username if u else None

    if best_user_name is None:
        raise HTTPException(status_code=401, detail="Face not recognized")
    if best_distance > settings.FACE_DISTANCE_THRESHOLD:
        raise HTTPException(status_code=401, detail="Face not recognized (threshold)")

    # consume nonce only after successful auth
    _nonces.pop(nonce, None)
    similarity = distance_to_similarity(best_distance)
    token = create_access_token(best_user_name)
    return TokenResponse(access_token=token, username=best_user_name, similarity=similarity)


@app.get("/")
def health() -> JSONResponse:
    return JSONResponse({"status": "ok"})

 

