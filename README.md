# Face Recognition Login (FastAPI)

A minimal FastAPI API that registers a user's face and logs them in by matching a new photo against stored face embeddings. On successful match, a JWT is issued. This version uses DeepFace (Facenet512) for embeddings and OpenCV for detection (no TensorFlow required).

## Features
- Register a user with one face photo (stores face embedding in SQLite)
- Login with a face photo (cosine similarity against stored embedding)
- JWT token issuance on success

## Requirements
- Python 3.10+
- Linux recommended

Note: This example uses the `deepface` library. It downloads models on first run and may require extra time and disk space. This setup uses the OpenCV detector backend to avoid TensorFlow. If you want RetinaFace, install `tf-keras` and a compatible TensorFlow, then change the detector backend in `app/face.py`.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## API

### Register
- Endpoint: `POST /register`
- Form fields: `username` (str), `images` (one or more files)

```bash
curl -X POST \
  -F "username=alice" \
  -F "images=@/path/to/alice1.jpg" \
  -F "images=@/path/to/alice2.jpg" \
  http://localhost:8000/register
```

### Nonce
- Endpoint: `GET /auth/nonce`
- Response: `{ "nonce": "..." }` (valid for 5 minutes)

### Login (Face Match)
- Endpoint: `POST /login`
- Form fields: `nonce` (str), `image` (file)

```bash
NONCE=$(curl -s http://localhost:8000/auth/nonce | jq -r .nonce)
curl -X POST \
  -F "nonce=$NONCE" \
  -F "image=@/path/to/alice_login.jpg" \
  http://localhost:8000/login
```

Response on success:
```json
{"access_token":"<jwt>", "token_type":"bearer", "username":"alice", "similarity":0.82}
```

## Notes
- Provide clear, front-facing photos with one face in frame for best results.
- Threshold can be tuned in `app/config.py` (`FACE_DISTANCE_THRESHOLD`, cosine distance; default 0.3).
- For production, replace the in-file secret key and configure HTTPS, CORS, and robust user management.


